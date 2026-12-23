"""Exploration helpers found useful in Phase 1. Phase 2 (teleport sweep) builds on these.

All of them write RAM, so never use them inside a training run: they break determinism
relative to button inputs alone and can put the game in states it would never reach.
"""

from __future__ import annotations

from dataclasses import dataclass

from dkl_core.emu import DKLEmulator

DYING = 0x25
WALKING = 0x28

# Update function pointers seen on Jungle Jaunt (object_table field update_function).
KNOWN_OBJECT_TYPES = {
    0x616E: "coin",
    0xE16E: "coin (collected)",
    0x3904: "level exit spiral",
    0x65BE: "DK barrel",
    0x4D07: "Kritter",
    0x5480: "Slippa (snake)",
    0x4CC4: "beaver (walks on a platform)",  # level 4, seen 23 Dec 2026
    0x4424: "bird on a ledge",  # level 4
    0x4C42: "tire",  # level 4
    0x4A66: "Rambi crate",
    0x4478: "Rambi",
    0x513F: "hidden rope",
    0x0D25: "bonus wall",
    0x55B7: "KONG letter",
    0x37F5: "Rambi token",
    0x4547: "Expresso",  # level 4 room 0x23 (seen ridden in a recording)
}


def _write(emulator: DKLEmulator, address: int, value: int, size: int) -> None:
    for i, byte in enumerate(value.to_bytes(size, "little")):
        emulator.pyboy.memory[address + i] = byte


def teleport(emulator: DKLEmulator, x: float, y: float) -> None:
    """Move the player to world pixel (x, y). The camera follows on the next frames.

    Objects spawn as the camera passes them, so a long jump can skip spawns.
    Move in steps of about 40 px when the objects matter (for example the level exit).
    """
    memory_map = emulator.memory_map
    x_address = memory_map.variables["player_x"].address
    y_address = memory_map.variables["player_y"].address
    assert x_address is not None and y_address is not None
    _write(emulator, x_address, int(x * 256), 3)
    _write(emulator, y_address, int(y * 256), 3)


def cancel_enemy_hit(emulator: DKLEmulator) -> bool:
    """Call after each frame: undoes an enemy hit by resetting the dying state.

    Works for enemies only. Pit falls do not use the dying state and still cost a life.
    Returns True when a hit was cancelled.
    """
    if emulator.read("player_state") == DYING:
        address = emulator.memory_map.variables["player_state"].address
        assert address is not None
        emulator.pyboy.memory[address] = WALKING
        return True
    return False


@dataclass(frozen=True)
class GameObject:
    slot: int
    x: float
    y: float
    update_function: int

    @property
    def kind(self) -> str:
        return KNOWN_OBJECT_TYPES.get(self.update_function, f"unknown 0x{self.update_function:04X}")


def list_objects(emulator: DKLEmulator) -> list[GameObject]:
    """Active enemies and items from the object table (the player is not in it)."""
    table = emulator.memory_map.object_table
    memory = emulator.pyboy.memory
    objects = []
    for slot in range(table.slots):

        def read(field: str, slot: int = slot) -> int:
            start = table.address(slot, field)
            size = table.fields[field].size
            return int.from_bytes(bytes(memory[start + i] for i in range(size)), "little")

        x, y = read("x") / 256, read("y") / 256
        if x or y:
            objects.append(GameObject(slot, x, y, read("update_function")))
    return objects
