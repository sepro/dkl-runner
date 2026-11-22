"""Phase 5 research results (R01 to R05) as regression tests.

These use hand-made save states and hand-written inputs. They check game facts that the
Phase 5 system depends on; they are not agent inputs (the agent must find the routes itself).
"""

import pytest

from dkl_core import paths
from dkl_core.emu import DKLEmulator
from dkl_core.tools.explore import list_objects

pytestmark = [pytest.mark.rom, pytest.mark.slow]

MAIN_MAP, BONUS_ROPE, BONUS_RAMBI = 0x01, 0x28, 0x33
HIDDEN_ROPE, RIDING_RAMBI, CLIMBING_ROPE = 0x513F, 0x17, 0x23


class Pad:
    """Holds a set of buttons across frames, like the env does."""

    def __init__(self, emulator: DKLEmulator) -> None:
        self.emulator = emulator
        self.pressed: set[str] = set()

    def hold(self, *buttons: str, frames: int = 1) -> None:
        wanted = set(buttons)
        for button in self.pressed - wanted:
            self.emulator.pyboy.button_release(button)
        for button in wanted - self.pressed:
            self.emulator.pyboy.button_press(button)
        self.pressed = wanted
        self.emulator.tick(frames)

    def x(self) -> float:
        return self.emulator.read("player_x") / 256

    def map(self) -> int:
        return self.emulator.read("location")

    def state(self) -> int:
        return self.emulator.read("player_state")


def open_state(name: str) -> DKLEmulator:
    state_path = paths.state_path(name)
    if not state_path.exists():
        pytest.skip(f"missing save state {state_path}")
    emulator = DKLEmulator(window="null")
    emulator.load_state(state_path)
    return emulator


def drive_right(pad: Pad, until, max_frames: int = 3000) -> bool:
    """Hold right; jump when the Kong does not move. Enough for the two bonus rooms."""
    last_x, stuck = pad.x(), 0
    for _ in range(max_frames):
        pad.hold("right", "a") if 6 < stuck < 30 else pad.hold("right")
        if pad.x() > last_x + 0.5:
            stuck, last_x = 0, pad.x()
        else:
            stuck = 0 if stuck > 40 else stuck + 1
        if until():
            return True
    return False


def has_rope(emulator: DKLEmulator) -> bool:
    return any(o.update_function == HIDDEN_ROPE for o in list_objects(emulator))


def test_high_landing_spawns_hidden_rope(rom):  # R03
    with open_state("jj_rope_stump") as emulator:
        pad = Pad(emulator)
        while pad.x() > 2085:
            pad.hold("left")
        assert not has_rope(emulator)
        # Jump left off the stump: the long fall into x 2022..2052 makes the rope appear.
        for frame in range(60):
            pad.hold(*(("left", "a") if frame < 15 else ("left",) if frame < 30 else ()))
            if has_rope(emulator):
                return
        pytest.fail("the hidden rope did not appear")


def test_normal_jump_does_not_spawn_rope(rom):  # R03: a jump from the ground is too low
    with open_state("jj_before_rope") as emulator:
        pad = Pad(emulator)
        while pad.x() < 2030:
            pad.hold("right")
        for frame in range(120):
            pad.hold(*(("a",) if frame < 20 else ()))
        assert not has_rope(emulator)


def test_rope_takes_kong_into_bonus_room_1(rom):  # R03
    with open_state("jj_rope_spawned") as emulator:
        pad = Pad(emulator)
        while abs(pad.x() - 2036) > 1.5:
            pad.hold("right" if pad.x() < 2036 else "left")
        pad.hold(frames=6)
        states = set()
        for frame in range(400):
            pad.hold(*(("a",) if frame < 20 else ()))
            states.add(pad.state())
            if pad.map() == BONUS_ROPE:
                break
        assert pad.map() == BONUS_ROPE
        assert CLIMBING_ROPE in states


def test_bonus_room_1_exit_returns_to_main_map(rom):  # R05
    with open_state("jj_bonus1_inside") as emulator:
        pad = Pad(emulator)
        assert drive_right(pad, lambda: pad.map() == MAIN_MAP)
        pad.hold(frames=120)
        assert pad.map() == MAIN_MAP
        assert abs(pad.x() - 2104) < 4


def test_bonus_rooms_have_no_timer(rom):  # R05
    for name, map_id in (("jj_bonus1_inside", BONUS_ROPE), ("jj_bonus2_inside_rambi", BONUS_RAMBI)):
        with open_state(name) as emulator:
            Pad(emulator).hold(frames=2000)
            assert emulator.read("location") == map_id


def test_rambi_wall_leads_to_bonus_room_2(rom):  # R04
    with open_state("jj_rambi_near_wall") as emulator:
        pad = Pad(emulator)
        assert pad.state() == RIDING_RAMBI
        for _ in range(60):
            pad.hold("right")
            if pad.map() == BONUS_RAMBI:
                return
        pytest.fail("the wall did not open")


def test_bonus_room_2_exit_returns_without_rambi(rom):  # R05
    with open_state("jj_bonus2_inside_rambi") as emulator:
        pad = Pad(emulator)
        assert drive_right(pad, lambda: pad.map() == MAIN_MAP)
        pad.hold(frames=120)
        assert pad.map() == MAIN_MAP
        assert abs(pad.x() - 3520) < 8
        assert pad.state() != RIDING_RAMBI


def test_frame_counter_counts_frames(rom):  # R01
    with open_state("jj_start_dk") as emulator:
        start = emulator.read("frame_counter")
        emulator.tick(300)
        assert (emulator.read("frame_counter") - start) % 0x10000 == 300
