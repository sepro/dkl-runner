"""Plug-in points for Phase 3: what the agent sees and how it is scored.

Phase 2 ships simple defaults so the environment is complete and testable.
Phase 3 adds tile-grid and pixel observations and the final reward functions
without changing the framework (spec Phase 2, rule A08).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym
import numpy as np

from dkl_core.env.state import GameState


class ObservationBuilder(ABC):
    needs_screen: bool = False

    @abstractmethod
    def space(self) -> gym.Space[Any]: ...

    @abstractmethod
    def build(self, state: GameState, view: Any) -> Any: ...


class RewardFunction(ABC):
    def reset(self, state: GameState) -> None:  # noqa: B027 - optional hook
        pass

    @abstractmethod
    def __call__(self, previous: GameState, current: GameState, stop: str | None) -> float: ...


class RamScalars(ObservationBuilder):
    """Eight numbers from RAM. Enough for tests and random agents, not for learning."""

    def space(self) -> gym.spaces.Box:
        return gym.spaces.Box(low=0.0, high=1e6, shape=(8,), dtype=np.float32)

    def build(self, state: GameState, view: Any) -> np.ndarray:
        return np.array(
            [
                state.x,
                state.y,
                state.camera_x,
                state.camera_y,
                state.player_state,
                state.kong,
                state.partner,
                state.lives,
            ],
            dtype=np.float32,
        )


class MaxXProgress(RewardFunction):
    """Reward new maximum X only, so moving back and forth earns nothing."""

    def __init__(self, scale: float = 16.0, step_penalty: float = 0.01) -> None:
        self.scale = scale
        self.step_penalty = step_penalty
        self.max_x = 0.0

    def reset(self, state: GameState) -> None:
        self.max_x = state.x

    def __call__(self, previous: GameState, current: GameState, stop: str | None) -> float:
        gain = max(0.0, current.x - self.max_x)
        self.max_x = max(self.max_x, current.x)
        reward = gain / self.scale - self.step_penalty
        if stop == "S05":
            reward += 50.0
        elif stop in ("S01", "S02", "S03", "S04"):
            reward -= 10.0
        return reward
