"""Typed access to memory_map.yaml.

Every RAM read in the project goes through this module, so a corrected address
is a one-line change in the YAML file and never a search through the code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

DEFAULT_MAP_PATH = Path(__file__).with_name("memory_map.yaml")

Status = Literal["known", "candidate", "unknown", "verified"]
ByteOrder = Literal["little", "big", "unverified"]


class ReadableMemory(Protocol):
    """Anything indexable by address: `pyboy.memory`, a dict, a bytes snapshot."""

    def __getitem__(self, address: int, /) -> int: ...


class Variable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    address: int | None
    size: int = 1
    status: Status
    required: bool = False
    byte_order: ByteOrder = "little"
    scale: int = 1
    values: dict[int, str] = {}
    source: str | None = None
    notes: str | None = None
    verified_by: str | None = None

    @field_validator("size")
    @classmethod
    def size_is_sane(cls, size: int) -> int:
        if not 1 <= size <= 4:
            raise ValueError("size must be 1 to 4 bytes")
        return size

    @property
    def is_readable(self) -> bool:
        return self.address is not None


class ObjectField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offset: int
    size: int = 1
    scale: int = 1


class ObjectTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base: int
    slot_size: int
    slots: int
    fields: dict[str, ObjectField]

    def address(self, slot: int, field: str) -> int:
        if not 0 <= slot < self.slots:
            raise IndexError(f"object slot {slot} out of range 0..{self.slots - 1}")
        return self.base + slot * self.slot_size + self.fields[field].offset


class RomInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    sha1: str | None = None


class MemoryMap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rom: RomInfo
    variables: dict[str, Variable]
    object_table: ObjectTable
    player: dict[str, int] = {}
    regions: dict[str, dict[str, int | str]] = {}

    @classmethod
    def load(cls, path: Path = DEFAULT_MAP_PATH) -> MemoryMap:
        with path.open() as file:
            return cls.model_validate(yaml.safe_load(file))

    def read(self, memory: ReadableMemory, name: str, byte_order: ByteOrder | None = None) -> int:
        """Read a variable as an unsigned integer.

        `memory` is anything indexable by address, such as `pyboy.memory`.
        `byte_order` overrides the YAML value; tools use this to show both orders
        while the real order is still unverified.
        """
        variable = self.variables[name]
        if variable.address is None:
            raise LookupError(
                f"{name} ({variable.id}) has no address yet (status: {variable.status})"
            )
        raw = bytes(memory[variable.address + i] for i in range(variable.size))
        order = byte_order or variable.byte_order
        # Until a test proves the order, assume little endian: the Game Boy CPU stores
        # 16-bit values that way, so it is the more likely guess.
        return int.from_bytes(raw, "big" if order == "big" else "little")

    def read_scaled(self, memory: ReadableMemory, name: str) -> float:
        return self.read(memory, name) / self.variables[name].scale

    def readable(self) -> dict[str, Variable]:
        return {name: var for name, var in self.variables.items() if var.is_readable}

    def missing_required(self) -> list[str]:
        """Required variables that are not verified yet. Phase 1 is done when this is empty."""
        return [
            name
            for name, var in self.variables.items()
            if var.required and var.status != "verified"
        ]
