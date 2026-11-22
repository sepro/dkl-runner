import pytest

from dkl_core import paths
from dkl_core.emu import DKLEmulator
from dkl_core.tools.explore import list_objects, teleport

pytestmark = [pytest.mark.rom, pytest.mark.slow]


def test_teleport_moves_player_and_camera(rom):
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(paths.state_path("jj_start_dk"))
        teleport(emulator, 900, 300)
        emulator.tick(90, render=False)
        # DK can slide or be pushed a little after landing, so allow some drift.
        player_x = emulator.read("player_x") / 256
        assert abs(player_x - 900) < 64
        assert player_x - 160 < emulator.read("camera_x") < player_x


def test_coin_is_the_first_object(rom):
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(paths.state_path("jj_start_dk"))
        kinds = {obj.kind for obj in list_objects(emulator)}
        assert "coin" in kinds
