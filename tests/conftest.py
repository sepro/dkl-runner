from pathlib import Path

import pytest

from dkl_core import paths


@pytest.fixture
def rom() -> Path:
    # ROM tests skip instead of fail: the ROM is never in git, and CI may not have it.
    rom_path = paths.rom_path()
    if not rom_path.exists():
        pytest.skip(f"no ROM at {rom_path}")
    return rom_path
