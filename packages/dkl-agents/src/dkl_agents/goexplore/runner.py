"""Play one run on the emulator and report the cells it reaches (spec Phase 5, Sections 6 and 7).

The runner drives the emulator directly instead of through DKLEnv: Go-Explore needs a save state
at the first frame in each new cell, and the Phase 3 stop conditions (S08 on any map change,
S06 on max X) do not apply here.
"""

from __future__ import annotations

import io
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

from dkl_core import paths
from dkl_core.emu import DKLEmulator
from dkl_core.env.actions import DEFAULT_ACTIONS

from .config import CellConfig, LevelConfig

Gene = tuple[int, int]  # (action ID, hold frames)

DYING, CARRYING, RIDING_RAMBI, FINISHING = 0x25, 0x24, 0x17, 0x1E
ALL_BUTTONS = ("a", "b", "down", "left", "right", "select", "start", "up")


@dataclass(frozen=True, order=True)
class CellKey:
    map_id: int
    column: int
    row: int
    bonus_mask: int
    carry: int
    rambi: int
    # KONG letters collected, bits 3 to 0 = K, O, N, G. In the key for the same reason as the
    # bonus mask: a slower route that took a letter must not lose its cell to a faster route
    # that skipped it. The default keeps archives pickled before the field existed loadable.
    letters: int = 0

    def as_list(self) -> list[int]:
        return [
            self.map_id, self.column, self.row, self.bonus_mask, self.carry, self.rambi,
            self.letters,
        ]  # fmt: skip


@dataclass
class Arrival:
    """The first frame of a run in a cell that it reached faster than the archive."""

    key: CellKey
    frames: int  # level frames at arrival
    genes: list[Gene]  # from the level start; the last gene is cut at the arrival frame
    state: bytes  # zlib-compressed save state


@dataclass
class RunResult:
    stop: str
    frames: int  # level frames at the end of the run
    bonus_mask: int
    arrivals: list[Arrival] = field(default_factory=list)
    cells_seen: list[CellKey] = field(default_factory=list)  # in order, each once
    finished: bool = False
    genes: list[Gene] = field(default_factory=list)  # full action list, kept for finished runs
    final_x: float = 0.0
    final_y: float = 0.0
    final_map: int = 0
    letters: int = 0  # KONG letters at the end of the run (bits 3 to 0 = K, O, N, G)


def compress(state: bytes) -> bytes:
    return zlib.compress(state, 1)


class Runner:
    """One emulator, reused for many runs (one per worker process)."""

    def __init__(self, level: LevelConfig, cell: CellConfig, no_new_cell_frames: int) -> None:
        self.level = level
        self.cell = cell
        self.no_new_cell_frames = no_new_cell_frames
        self.emulator = DKLEmulator(window="null")
        self.start_state = paths.state_path(level.save_state).read_bytes()
        self.pressed: set[str] = set()

    # --- emulator helpers ---------------------------------------------------------------

    def load(self, state: bytes) -> None:
        self.emulator.pyboy.load_state(io.BytesIO(state))
        # The save state keeps the buttons that were held when it was made, but `self.pressed`
        # describes the run before the load. Release every button, so the loaded state and
        # `self.pressed` agree (empty); the next hold then presses exactly its own buttons.
        # Measured: without this, a held A from the snapshot stays held after the load.
        for button in ALL_BUTTONS:
            self.emulator.pyboy.button_release(button)
        self.pressed = set()

    def save(self) -> bytes:
        buffer = io.BytesIO()
        self.emulator.pyboy.save_state(buffer)
        return buffer.getvalue()

    def hold(self, action: int) -> None:
        wanted = set(DEFAULT_ACTIONS[action])
        # Sorted: the order of presses in one frame changes the game (measured), and set order
        # changes with the Python hash seed, so an unsorted loop is not reproducible.
        for button in sorted(self.pressed - wanted):
            self.emulator.pyboy.button_release(button)
        for button in sorted(wanted - self.pressed):
            self.emulator.pyboy.button_press(button)
        self.pressed = wanted

    def read(self, name: str) -> int:
        return self.emulator.read(name)

    def position(self) -> tuple[float, float]:
        return self.read("player_x") / 256, self.read("player_y") / 256

    def letters(self) -> int:
        # V22 keeps the letters in bits 7 to 4; the low bits are something else.
        return self.read("kong_letters") >> 4

    def cell_key(self, bonus_mask: int) -> CellKey:
        x, y = self.position()
        state = self.read("player_state")
        return CellKey(
            map_id=self.read("location"),
            column=int(x) // self.cell.width,
            row=int(y) // self.cell.height,
            bonus_mask=bonus_mask,
            carry=int(state == CARRYING),
            rambi=int(state == RIDING_RAMBI),
            letters=self.letters(),
        )

    # --- one run --------------------------------------------------------------------------

    def run(
        self,
        start_state: bytes | None,
        start_genes: list[Gene],
        start_frames: int,
        start_mask: int,
        genes: list[Gene],
        best_frames: dict[CellKey, int],
        stop_at_budget: bool = True,
        on_frame: Callable[[int], None] | None = None,
        record_arrivals: bool = True,
    ) -> RunResult:
        """Play `genes` from an archive entry (or from the level start if start_state is None).

        `on_frame(frames)` is called after each frame (before the stop check); the replay
        recorder uses it. It must not change the emulator.

        `best_frames` is the archive's arrival frame per cell; the runner returns a save state
        only for cells it reaches faster, so the workers do not send thousands of states back.
        With `record_arrivals=False` it makes no save states at all (about 18 ms each), for
        replays that only need the outcome.
        """
        self.load(start_state if start_state is not None else self.start_state)
        allowed = {self.level.main_map, *self.level.bonus_maps}
        lives, kong = self.read("lives"), self.read("active_kong")
        partner = self.read("partner_present")
        mask = start_mask
        frames = start_frames
        played: list[Gene] = list(start_genes)
        seen: set[CellKey] = set()
        result = RunResult(stop="S11", frames=frames, bonus_mask=mask)
        last_new_cell = frames
        previous_map = self.read("location")
        previous_state = self.read("player_state")

        for action, hold in genes:
            self.hold(action)
            for step in range(hold):
                self.emulator.tick(1, render=False)
                frames += 1
                if on_frame is not None:
                    on_frame(frames)
                map_id, state = self.read("location"), self.read("player_state")

                stop = self._stop(
                    map_id, state, previous_map, previous_state, allowed, lives, kong, partner
                )
                if map_id == self.level.main_map and previous_map in self.level.bonus_maps:
                    mask |= 1 << self.level.bonus_maps[previous_map]
                previous_map, previous_state = map_id, state

                if stop == "S05":
                    played.append((action, step + 1))
                    result.finished, result.genes = True, played
                    return self._finish(result, "S05", frames, mask)
                if stop:
                    return self._finish(result, stop, frames, mask)

                key = self.cell_key(mask)
                if key not in seen:
                    seen.add(key)
                    result.cells_seen.append(key)
                    last_new_cell = frames
                    if record_arrivals and frames < best_frames.get(key, 1 << 30):
                        result.arrivals.append(
                            Arrival(
                                key, frames, [*played, (action, step + 1)], compress(self.save())
                            )
                        )
                elif frames - last_new_cell >= self.no_new_cell_frames:
                    return self._finish(result, "S06", frames, mask)
            played.append((action, hold))
        return self._finish(result, "S11" if stop_at_budget else "S07", frames, mask)

    def _stop(
        self,
        map_id: int,
        state: int,
        previous_map: int,
        previous_state: int,
        allowed: set[int],
        lives: int,
        kong: int,
        partner: int,
    ) -> str | None:
        if state == FINISHING:
            return "S05"
        if state == DYING:
            return "S03"
        if self.read("lives") < lives:
            return "S04"
        if self.read("active_kong") != kong:
            return "S01"
        if partner and not self.read("partner_present"):
            return "S02"
        if map_id not in allowed:
            return "S08"
        # Spec O04: a Rambi hit was not observed; until then, losing Rambi on the main map
        # counts as a hit. The wall entry changes the map on the same frame, so it is not hit.
        if (
            previous_state == RIDING_RAMBI
            and state != RIDING_RAMBI
            and map_id == previous_map == self.level.main_map
        ):
            return "S03"
        return None

    def _finish(self, result: RunResult, stop: str, frames: int, mask: int) -> RunResult:
        result.stop, result.frames, result.bonus_mask = stop, frames, mask
        result.final_x, result.final_y = self.position()
        result.final_map = self.read("location")
        result.letters = self.letters()
        return result

    def close(self) -> None:
        self.emulator.close()
