import pytest

from dkl_core.emu import DKLEmulator, rom_sha1
from dkl_core.memory import MemoryMap


@pytest.mark.rom
def test_rom_sha1_matches_memory_map(rom):
    expected = MemoryMap.load().rom.sha1
    if expected is None:
        pytest.skip(f"memory_map.yaml has no rom.sha1 yet. This ROM is {rom_sha1(rom)}")
    assert rom_sha1(rom) == expected


@pytest.mark.rom
def test_rom_boots_headless(rom):
    with DKLEmulator(rom=rom, window="null") as emulator:
        assert emulator.tick(120, render=False)
        assert 0 <= emulator.read("lives") <= 255
