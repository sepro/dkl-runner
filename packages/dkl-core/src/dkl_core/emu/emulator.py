"""Thin PyBoy wrapper: ROM check, save states and named memory reads.

This is the Phase 1 starting point. Phase 2 extends it into the DKLEmulator
component of the agent play framework (spec Phase 2, Section 14.2).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pyboy import PyBoy

from dkl_core import paths
from dkl_core.memory import MemoryMap

Window = Literal["SDL2", "null"]


class RomMismatchError(RuntimeError):
    pass


def rom_sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


class DKLEmulator:
    def __init__(
        self,
        rom: Path | None = None,
        window: Window = "null",
        memory_map: MemoryMap | None = None,
        sound: bool = False,
    ) -> None:
        self.rom = rom or paths.rom_path()
        if not self.rom.exists():
            raise FileNotFoundError(f"ROM not found at {self.rom}. Put your dump there as dkl.gb.")
        self.memory_map = memory_map or MemoryMap.load()
        self._check_rom()
        self.pyboy = PyBoy(str(self.rom), window=window, sound_emulated=sound)
        if window == "null":
            # Headless runs are for training and tests: no reason to wait for real time.
            self.pyboy.set_emulation_speed(0)

    def _check_rom(self) -> None:
        expected = self.memory_map.rom.sha1
        if expected and rom_sha1(self.rom) != expected:
            raise RomMismatchError(
                f"{self.rom} does not match the SHA-1 in memory_map.yaml. "
                "All addresses are only valid for that exact ROM."
            )

    def tick(self, frames: int = 1, render: bool = True) -> bool:
        """Advance the emulator. Returns False when the user closed the window."""
        return self.pyboy.tick(frames, render)

    def read(self, name: str) -> int:
        return self.memory_map.read(self.pyboy.memory, name)

    def save_state(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            self.pyboy.save_state(file)

    def load_state(self, path: Path) -> None:
        with path.open("rb") as file:
            self.pyboy.load_state(file)

    def close(self) -> None:
        self.pyboy.stop(save=False)

    def __enter__(self) -> DKLEmulator:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
