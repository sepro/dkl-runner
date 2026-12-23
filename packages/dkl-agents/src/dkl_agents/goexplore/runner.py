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

import numpy as np

from dkl_core import paths
from dkl_core.capture.render import (
    LEVEL_MAP,
    LEVEL_MAP_END,
    METATILE,
    ORIGIN_PX,
    WIDTH_TABLE,
    level_rows,
)
from dkl_core.emu import DKLEmulator
from dkl_core.env.actions import TAPPED_A, buttons_at
from dkl_core.tools.explore import list_objects

from .climb import NO_MEMORY, ClimbRules, Memory
from .config import CellConfig, LevelConfig, in_forbidden_area

Gene = tuple[int, int]  # (action ID, hold frames)

DYING, CARRYING, RIDING_RAMBI, FINISHING = 0x25, 0x24, 0x17, 0x1E
RIDING_EXPRESSO = 0x16
# Animal buddy -> value of the cell key's `rambi` field (the name is kept so older archives load).
ANIMALS = {RIDING_RAMBI: 1, RIDING_EXPRESSO: 2}
ALL_BUTTONS = ("a", "b", "down", "left", "right", "select", "start", "up")


@dataclass(frozen=True, order=True)
class CellKey:
    map_id: int
    column: int
    row: int
    bonus_mask: int
    carry: int
    rambi: int  # animal buddy ridden: 0 none, 1 Rambi, 2 Expresso (ANIMALS)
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
    climb: Memory = NO_MEMORY  # what the climb rules know at this frame (climb.ClimbRules)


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
        # The trainer replaces this with the archive's map list when the maps are discovered.
        self.bonus_maps: dict[int, int] = dict(level.bonus_maps)
        self.room_floors: dict[int, float] = {}  # map ID -> world y of the bottom of the room
        self.rom = np.frombuffer(self.emulator.rom.read_bytes(), np.uint8)
        self.climb = ClimbRules(
            level.no_bounce_on,
            level.max_descent,
            lambda: list_objects(self.emulator),
        )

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

    def hold(self, action: int, step: int = 0) -> None:
        wanted = set(buttons_at(action, step))  # IDs 0 to 7 = DEFAULT_ACTIONS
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

    def room_floor(self, map_id: int) -> float:
        """World y of the bottom edge of the loaded map (cached; read while inside the map)."""
        if map_id not in self.room_floors:
            width = int(self.rom[WIDTH_TABLE + map_id])
            memory = self.emulator.pyboy.memory
            level = np.array(memory[LEVEL_MAP:LEVEL_MAP_END], np.uint8)
            rows = level_rows(level, width)
            if rows > 32:  # not loaded yet (a half-loaded map has hundreds of rows)
                return float("inf")
            self.room_floors[map_id] = ORIGIN_PX + rows * METATILE
        return self.room_floors[map_id]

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
            # Without the animal in the key, a cell reached riding and the same cell reached on
            # foot are one cell, and the faster (usually on foot) arrival replaces the ridden one.
            # Found with Rambi on Jungle Jaunt and with Expresso on level 4 (room 0x23).
            rambi=ANIMALS.get(state, 0),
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
        start_climb: Memory = NO_MEMORY,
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
        allowed = {self.level.main_map, *self.bonus_maps}
        self.climb.reset(start_climb)
        letters_seen = self.letters()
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
        # Last y in the current bonus room. Set from the loaded state too: a saved room state can
        # be the room's last frame, so the first tick is already back on the main map. (Found on
        # level 4: runs from such states kept the bit after a fall; the replay check refused them.)
        room_y = 0.0
        if previous_map != self.level.main_map:
            room_y = self.position()[1]
            if self.level.fall_fails_room and previous_map not in self.room_floors:
                self.room_floor(previous_map)

        for action, hold in genes:
            self.hold(action)
            for step in range(hold):
                if step and action in TAPPED_A:
                    self.hold(action, step)  # press or release A for this frame
                self.emulator.tick(1, render=False)
                frames += 1
                if on_frame is not None:
                    on_frame(frames)
                map_id, state = self.read("location"), self.read("player_state")
                if self.level.room_needs_letters:
                    # OR: the byte reads 0 for some frames at a room transition.
                    letters_seen |= self.letters()

                stop = self._stop(
                    map_id, state, previous_map, previous_state, allowed, lives, kong, partner,
                    mask,
                )  # fmt: skip
                if self.climb.active and not stop:
                    stop = self.climb.check(state, *self.position(), map_id == self.level.main_map)
                if map_id != self.level.main_map:
                    room_y = self.position()[1]
                    # Read the room's size on every room frame until it is known: a run can start
                    # from a saved state deep inside the room. The map is decompressed during the
                    # fade-in (complete after about 40 frames, measured on 5 rooms); a half-loaded
                    # map has hundreds of rows and is rejected by room_floor.
                    if self.level.fall_fails_room and map_id not in self.room_floors:
                        self.room_floor(map_id)
                if map_id == self.level.main_map and previous_map != map_id:
                    fell = (
                        self.level.fall_fails_room
                        and previous_map in self.room_floors
                        and room_y >= self.room_floors[previous_map]
                    )
                    if previous_map in self.bonus_maps:
                        if not fell:
                            mask |= 1 << self.bonus_maps[previous_map]
                            needed = self.level.room_needs_letters.get(previous_map, 0)
                            if needed & ~letters_seen and not stop:
                                stop = "S17"  # a letter of this room or below it is missing
                        elif self.level.room_fall_ends_run and not stop:
                            stop = "S13"  # fell out of a bonus room
                    elif not stop:
                        # A return from a map without a bit yet: the trainer registers the map
                        # from this run's cells, and later runs from the room get the bit.
                        stop = "S12"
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
                                key,
                                frames,
                                [*played, (action, step + 1)],
                                compress(self.save()),
                                self.climb.memory(),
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
        mask: int = 0,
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
        if map_id not in allowed and not self.level.discover_bonus_maps:
            return "S08"
        if map_id == self.level.main_map and self.level.forbidden_areas:
            x, y = self.position()
            if in_forbidden_area(self.level.forbidden_areas, x, y, mask):
                return "S14"  # a forbidden area (LevelConfig.forbidden_areas)
        # Spec O04: a Rambi hit was not observed; until then, losing Rambi on the main map
        # counts as a hit. The wall entry changes the map on the same frame, so it is not hit.
        if (
            previous_state == RIDING_RAMBI
            and state != RIDING_RAMBI
            and map_id == previous_map == self.level.main_map
        ):
            return "S03"
        # No such rule for Expresso: losing an animal buddy is not a death (the Kong carries on),
        # and on level 4 the Kong must leave Expresso after room 0x23. A rule that counted it as
        # a hit stopped all 60 test runs from the only cells with both rooms and KONG.
        return None

    def _finish(self, result: RunResult, stop: str, frames: int, mask: int) -> RunResult:
        result.stop, result.frames, result.bonus_mask = stop, frames, mask
        result.final_x, result.final_y = self.position()
        result.final_map = self.read("location")
        result.letters = self.letters()
        return result

    def close(self) -> None:
        self.emulator.close()
