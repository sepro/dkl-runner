"""Procedure P4 (Phase 1 spec, Section 8.4): each event save state gives its stop condition."""

import pytest

from dkl_core import paths
from dkl_core.emu import DKLEmulator
from dkl_core.env.state import GameState
from dkl_core.env.stop import detect_stop

pytestmark = [pytest.mark.rom, pytest.mark.slow]


def run_until_stop(
    state: str, buttons: list[str], frames: int, ignore: tuple[str, ...] = ()
) -> tuple[str | None, int]:
    state_path = paths.state_path(state)
    if not state_path.exists():
        pytest.skip(f"missing save state {state_path}")
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(state_path)
        start = GameState.read(emulator.memory_map, emulator.pyboy.memory, 0)
        for button in buttons:
            emulator.pyboy.button_press(button)
        for frame in range(frames):
            emulator.tick(1, render=False)
            current = GameState.read(emulator.memory_map, emulator.pyboy.memory, frame)
            stop = detect_stop(start, current)
            if stop and stop not in ignore:
                return stop, frame
    return None, frames


def test_start_state_is_donkey_kong_on_jungle_jaunt(rom):
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(paths.state_path("jj_start_dk"))
        assert emulator.read("location") == 0x01
        assert emulator.read("active_kong") == 0x00


def test_enemy_hit_without_partner_stops_with_s03(rom):
    stop, frame = run_until_stop("jj_before_enemy_solo", ["right"], 120)
    assert stop == "S03"
    assert frame < 30


def test_pit_fall_stops_with_s04(rom):
    stop, _ = run_until_stop("jj_before_pit", ["right"], 200)
    assert stop == "S04"


def test_level_exit_stops_with_s05(rom):
    stop, frame = run_until_stop("jj_before_end", ["right", "a"], 120)
    assert stop == "S05"
    assert frame < 30


def test_no_input_does_not_stop(rom):
    stop, _ = run_until_stop("jj_start_dk", [], 600)
    assert stop is None


def test_enemy_hit_with_partner_stops_with_s03_first(rom):
    stop, frame = run_until_stop("jj_before_enemy_partner", ["right"], 120)
    assert stop == "S03"
    assert frame < 30


def test_enemy_hit_with_partner_switches_to_diddy(rom):
    # Ignore the early hit signal to see what follows: the partner takes over, no life is lost.
    stop, _ = run_until_stop("jj_before_enemy_partner", ["right"], 400, ignore=("S03",))
    assert stop == "S01"


def test_partner_flag_controls_the_switch(rom):
    stop, _ = run_until_stop("jj_start_dk_partner", ["right"], 400, ignore=("S03",))
    assert stop == "S01"


def test_diddy_start_state(rom):
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(paths.state_path("jj_start_diddy"))
        assert emulator.read("active_kong") == 0x01
