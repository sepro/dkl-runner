"""PPO observations (spec Phase 3, Section 8.1).

O2 StackedPixels: the level area of the screen (HUD removed), grayscale, 84 x 84, the last
4 frames stacked. The stack lives in the builder, so training (SubprocVecEnv) and the
evaluation batches (plain DKLEnv) see exactly the same input.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from PIL import Image

from dkl_core.env.interfaces import ObservationBuilder
from dkl_core.env.state import GameState

LEVEL_ROWS = 127  # the HUD (window layer) starts at scanline 127 on Jungle Jaunt


class StackedPixels(ObservationBuilder):
    needs_screen = True

    def __init__(self, size: int = 84, stack: int = 4) -> None:
        self.size = size
        self.stack = stack
        self.frames: deque[np.ndarray] = deque(maxlen=stack)

    def space(self) -> gym.spaces.Box:
        return gym.spaces.Box(0, 255, shape=(self.size, self.size, self.stack), dtype=np.uint8)

    def build(self, state: GameState, view: Any) -> np.ndarray:
        image = view.screen_image().convert("L").crop((0, 0, 160, LEVEL_ROWS))
        pixels = np.asarray(image.resize((self.size, self.size), Image.Resampling.BILINEAR))
        if state.frame == 0 or not self.frames:  # new episode: fill the stack
            self.frames.clear()
            self.frames.extend([pixels] * self.stack)
        else:
            self.frames.append(pixels)
        return np.stack(self.frames, axis=-1)
