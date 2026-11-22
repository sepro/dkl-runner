"""GameState: an immutable snapshot of the memory map variables after a frame."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from dkl_core.memory import MemoryMap, ReadableMemory


@dataclass(frozen=True)
class GameState:
    frame: int
    map_id: int
    kong: int
    partner: int
    lives: int
    player_state: int
    x_raw: int  # 1/256 pixel
    y_raw: int
    camera_x: int
    camera_y: int

    @property
    def x(self) -> float:
        return self.x_raw / 256

    @property
    def y(self) -> float:
        return self.y_raw / 256

    @classmethod
    def read(cls, memory_map: MemoryMap, memory: ReadableMemory, frame: int) -> GameState:
        def read(name: str) -> int:
            return memory_map.read(memory, name)

        return cls(
            frame=frame,
            map_id=read("location"),
            kong=read("active_kong"),
            partner=read("partner_present"),
            lives=read("lives"),
            player_state=read("player_state"),
            x_raw=read("player_x"),
            y_raw=read("player_y"),
            camera_x=read("camera_x"),
            camera_y=read("camera_y"),
        )

    def as_dict(self) -> dict[str, int]:
        return asdict(self)
