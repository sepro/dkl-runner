"""KONG letters (V22, 0xC77B): one bit per letter, set when the letter is collected."""

import io

import pytest

from dkl_core import paths
from dkl_core.emu import DKLEmulator
from dkl_core.tools.explore import cancel_enemy_hit, list_objects, teleport

pytestmark = [pytest.mark.rom, pytest.mark.slow]

# Letter -> (position, bit, save state to start from). A long teleport trip leaves old objects
# in the object table (measured: a DK barrel from x = 2096 still there at x = 3642), and then
# G does not spawn; so G starts from a save state near it.
LETTERS = {
    "K": ((1536, 352), 0x80, "jj_start_dk"),
    "O": ((2216, 368), 0x40, "jj_start_dk"),
    "N": ((3192, 280), 0x20, "jj_start_dk"),
    "G": ((3712, 368), 0x10, "jj_after_bonus2"),
}
KONG_LETTER = 0x55B7


@pytest.fixture
def emulator():
    if not paths.rom_path().exists():
        pytest.skip("ROM missing")
    emulator = DKLEmulator(window="null")
    yield emulator
    emulator.close()


def step(emulator: DKLEmulator, x: float, y: float) -> None:
    teleport(emulator, x, y)
    emulator.tick(1, render=False)
    cancel_enemy_hit(emulator)


@pytest.mark.parametrize("letter", list(LETTERS))
def test_each_letter_sets_its_own_bit(emulator, letter):
    (x, y), bit, state = LETTERS[letter]
    emulator.pyboy.load_state(io.BytesIO(paths.state_path(state).read_bytes()))
    # Approach in steps (objects spawn as the camera passes). The trip can pick up an earlier
    # letter, so check only the target bit: clear before the touch, set after it.
    for travel_x in range(int(emulator.read("player_x") / 256), x - 70, 24):
        step(emulator, travel_x, y - 30)
    for _ in range(30):
        step(emulator, x - 70, y - 30)
    assert any(o.update_function == KONG_LETTER for o in list_objects(emulator))
    assert not emulator.read("kong_letters") & bit
    for _ in range(3):
        step(emulator, x, y)
    for _ in range(40):  # the bit comes at the end of the pickup animation (32 frames)
        step(emulator, x - 70, y - 30)
    assert emulator.read("kong_letters") & bit


def test_level_start_has_no_letters(emulator):
    emulator.pyboy.load_state(io.BytesIO(paths.state_path("jj_start_dk").read_bytes()))
    assert emulator.read("kong_letters") & 0xF0 == 0
