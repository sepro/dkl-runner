"""Regression tests for the addresses verified in Phase 1."""

import pytest

from dkl_core import paths
from dkl_core.emu import DKLEmulator

pytestmark = [pytest.mark.rom, pytest.mark.slow]


@pytest.fixture
def emulator(rom):
    state = paths.state_path("jj_start_dk")
    if not state.exists():
        pytest.skip("missing jj_start_dk save state")
    with DKLEmulator(window="null") as emu:
        emu.load_state(state)
        yield emu


def test_walking_right_increases_player_x(emulator):
    start_x = emulator.read("player_x")
    emulator.pyboy.button_press("right")
    emulator.tick(60, render=False)
    assert emulator.read("player_x") > start_x + 20 * 256


def test_camera_matches_hardware_scroll(emulator):
    emulator.pyboy.button_press("right")
    for _ in range(300):
        emulator.tick(1, render=False)
        assert emulator.read("camera_x") % 256 == emulator.read("scx")
        assert emulator.read("camera_y") % 256 == emulator.read("scy")


def test_player_stays_on_screen(emulator):
    # 120 frames: walking further runs into the first enemy (hit at frame ~150).
    emulator.pyboy.button_press("right")
    for _ in range(120):
        emulator.tick(1, render=False)
        screen_x = emulator.read("player_x") / 256 - emulator.read("camera_x")
        screen_y = emulator.read("player_y") / 256 - emulator.read("camera_y")
        assert 0 <= screen_x <= 160
        assert 0 <= screen_y <= 144


def test_jump_sets_jump_state(emulator):
    emulator.pyboy.button_press("a")
    emulator.tick(5, render=False)
    assert emulator.read("player_state") == 0x29
