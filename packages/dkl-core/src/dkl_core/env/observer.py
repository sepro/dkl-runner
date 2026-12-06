"""Observer interface and episode records (spec Phase 2, Sections 14.5 and 14.6).

Observers watch the game and write data; they never change the emulator state
(rule A03). They get a read-only `EmulatorView` instead of the PyBoy object.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from pyboy import PyBoy

from dkl_core.env.state import GameState
from dkl_core.memory import MemoryMap


@dataclass(frozen=True)
class EpisodeContext:
    experiment_id: str
    episode_id: int
    worker_id: int = 0
    generation: int | None = None
    individual_id: int | None = None
    checkpoint: int | None = None
    save_state: str = ""
    seed: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EpisodeResult:
    stop: str | None
    steps: int
    frames: int
    max_x: float
    max_x_frame: int  # frame at which max_x was reached
    final_x: float
    final_y: float
    total_reward: float

    @property
    def success(self) -> bool:
        return self.stop == "S05"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"success": self.success}


class EmulatorView:
    """Read-only access to the emulator for observers."""

    def __init__(self, pyboy: PyBoy, memory_map: MemoryMap) -> None:
        self._pyboy = pyboy
        self.memory_map = memory_map

    def read(self, name: str) -> int:
        return self.memory_map.read(self._pyboy.memory, name)

    def byte(self, address: int) -> int:
        return self._pyboy.memory[address]

    def block(self, start: int, end: int) -> bytes:
        """Bytes from start (inclusive) to end (exclusive)."""
        return bytes(self._pyboy.memory[start:end])

    def screen_image(self) -> Any:
        return self._pyboy.screen.image

    def screen_array(self) -> Any:
        """The screen as a (144, 160, 4) uint8 array, without a copy (do not change it)."""
        return self._pyboy.screen.ndarray


class Observer:
    """Base class. Override only the hooks you need."""

    needs_screen: bool = False

    def on_episode_start(self, context: EpisodeContext, state: GameState) -> None:
        pass

    def on_frame(self, context: EpisodeContext, state: GameState, view: EmulatorView) -> None:
        """Called after every emulator frame. Keep it cheap."""

    def on_step(self, context: EpisodeContext, state: GameState, view: EmulatorView) -> None:
        """Called after every environment step (one action held for frame_skip frames)."""

    def on_episode_end(self, context: EpisodeContext, result: EpisodeResult) -> None:
        pass

    def snapshot(self) -> Any:
        """State of the current episode, for the prefix cache (spec Phase 3, Section 7.5)."""
        return None

    def restore(self, snapshot: Any, context: EpisodeContext) -> None:
        """Continue the current episode from `snapshot`, relabelled with `context`."""

    def close(self) -> Any:
        """Finish and return this worker's part for `merge` (or None)."""
        return None

    @classmethod
    def merge(cls, parts: list[Any]) -> None:
        """Combine the parts of all workers. Called once by the worker pool."""
