"""Buffer of the agent's own 100% finishes (cloning data and self-imitation learning).

The workers send whole episodes (RouteEnv.pop_successes) with packed screens (screen_pack). The
buffer keeps the newest `max_samples` steps (oldest episodes dropped first) and unpacks only the
samples of a batch. zlib screens took 15% of the trainer process on ppo_multi_002 (about 0.24 ms
per screen, about 2000 screens per rollout for the teacher, SIL and pace cloning).
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from .screen_pack import unpack_screens


class OwnRunBuffer:
    def __init__(self, max_samples: int, screen_shape: tuple[int, ...]) -> None:
        self.max_samples = max_samples
        self.screen_shape = screen_shape
        self.episodes: deque[dict[str, Any]] = deque()
        self.samples = 0
        self.added_episodes = 0
        self._index: tuple[np.ndarray, np.ndarray] | None = None  # (episode, step) per sample

    def add(self, episode: dict[str, Any]) -> None:
        self.episodes.append(episode)
        self.samples += len(episode["actions"])
        self.added_episodes += 1
        while self.samples > self.max_samples and len(self.episodes) > 1:
            self.samples -= len(self.episodes.popleft()["actions"])
        self._index = None

    def __len__(self) -> int:
        return self.samples

    def index(self) -> tuple[np.ndarray, np.ndarray]:
        if self._index is None:
            sizes = [len(e["actions"]) for e in self.episodes]
            self._index = (
                np.repeat(np.arange(len(sizes)), sizes),
                np.concatenate([np.arange(n) for n in sizes]) if sizes else np.zeros(0, int),
            )
        return self._index

    def column(self, name: str) -> np.ndarray:
        """One per-step array (waypoints, actions, returns) over all samples, in index order."""
        if not self.episodes:
            return np.zeros(0)
        return np.concatenate([e[name] for e in self.episodes])

    def batch(self, rows: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """(observations, actions, returns) of the given sample rows."""
        episode_of, step_of = self.index()
        episodes = list(self.episodes)
        packed, vectors, actions, returns = [], [], [], []
        for row in rows:
            episode = episodes[episode_of[row]]
            step = step_of[row]
            packed.append(episode["screens"][step])
            vectors.append(episode["vectors"][step])
            actions.append(episode["actions"][step])
            returns.append(episode["returns"][step])
        screens = unpack_screens(packed, self.screen_shape)
        vector = np.stack(vectors) if vectors else np.zeros((0,), np.float32)
        observations = {"screen": screens, "vector": vector}
        return observations, np.asarray(actions, np.int64), np.asarray(returns, np.float32)
