"""Buffer of the agent's own 100% finishes (cloning data and self-imitation learning).

The workers send whole episodes (RouteEnv.pop_successes) with packed screens (screen_pack). The
buffer keeps at most `max_samples` steps and unpacks only the samples of a batch. When it is full,
keep="newest" drops the oldest episode; keep="fastest" drops the slowest one (by `pace_of`: lower
is faster), so the cloning and SIL examples are the fastest finishes so far (user, 11 Dec 2026).
keep="mixed" splits the buffer in two halves (user, 12 Dec 2026, level 3 specialist): the
recent half holds the newest finishes at any speed (what the policy does when it succeeds, also
the slower and safer moves at the hard spots), and the fast half the fastest finishes. A new
finish enters the recent half; the oldest finish that leaves it moves to the fast half, where the
slowest one goes. Batches pick samples, so both halves are equally used.
zlib screens took 15% of the trainer process on ppo_multi_002 (about 0.24 ms
per screen, about 2000 screens per rollout for the teacher, SIL and pace cloning).
"""

from __future__ import annotations

import gzip
import pickle
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .screen_pack import unpack_screens


def save_runs(path: Path, data: Any) -> None:
    """Pickle the runs; compressed if the name ends in .gz.

    40,000 steps are about 1 GB of screens. Compression halves that but takes 30 s, too long for
    the stores that the trainer saves at every checkpoint.
    """
    temporary = path.with_name(path.name + ".tmp")
    if path.suffix == ".gz":
        with gzip.open(temporary, "wb", compresslevel=1) as file:
            pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with temporary.open("wb") as file:
            pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def load_runs(path: Path) -> Any:
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as file:
        return pickle.load(file)


class OwnRunBuffer:
    def __init__(
        self,
        max_samples: int,
        screen_shape: tuple[int, ...],
        keep: Literal["newest", "fastest", "mixed"] = "newest",
        pace_of: Callable[[dict[str, Any]], float] | None = None,
    ) -> None:
        if keep in ("fastest", "mixed") and pace_of is None:
            raise ValueError(f'keep="{keep}" needs pace_of')
        self.max_samples = max_samples
        self.screen_shape = screen_shape
        self.keep = keep
        self.pace_of = pace_of
        self.episodes: deque[dict[str, Any]] = deque()
        self.samples = 0
        self.added_episodes = 0
        self._index: tuple[np.ndarray, np.ndarray] | None = None  # (episode, step) per sample

    def add(self, episode: dict[str, Any]) -> None:
        if self.pace_of is not None:
            episode["pace"] = float(self.pace_of(episode))
        self.episodes.append(episode)
        self.samples += len(episode["actions"])
        self.added_episodes += 1
        if self.keep == "mixed":
            self._add_mixed(episode)
            self._index = None
            return
        while self.samples > self.max_samples and len(self.episodes) > 1:
            if self.keep == "fastest":
                # The slowest goes; on a tie the oldest (max returns the first).
                slowest = max(range(len(self.episodes)), key=lambda i: self.episodes[i]["pace"])
                removed = self.episodes[slowest]
                del self.episodes[slowest]
            else:
                removed = self.episodes.popleft()
            self.samples -= len(removed["actions"])
        self._index = None

    def restore(self, episodes: list[dict[str, Any]]) -> None:
        """Episodes saved from another store, with their pace and half."""
        self.episodes = deque(episodes)
        self.samples = sum(len(e["actions"]) for e in episodes)
        self._index = None

    def _add_mixed(self, episode: dict[str, Any]) -> None:
        episode["half"] = "recent"
        half = self.max_samples // 2

        def size(name: str) -> int:
            return sum(len(e["actions"]) for e in self.episodes if e["half"] == name)

        # The oldest recent finishes move to the fast half (the newest one always stays).
        while size("recent") > half and sum(e["half"] == "recent" for e in self.episodes) > 1:
            next(e for e in self.episodes if e["half"] == "recent")["half"] = "fast"
        # The fast half keeps its fastest finishes.
        while size("fast") > half:
            fast = [i for i, e in enumerate(self.episodes) if e["half"] == "fast"]
            slowest = max(fast, key=lambda i: self.episodes[i]["pace"])
            self.samples -= len(self.episodes[slowest]["actions"])
            del self.episodes[slowest]

    def half_sizes(self) -> dict[str, int]:
        """Samples per half (keep="mixed"; empty otherwise)."""
        sizes: dict[str, int] = {}
        for e in self.episodes:
            if "half" in e:
                sizes[e["half"]] = sizes.get(e["half"], 0) + len(e["actions"])
        return sizes

    def paces(self) -> np.ndarray:
        """Pace of every kept episode (empty without pace_of)."""
        return np.array([e["pace"] for e in self.episodes if "pace" in e], np.float64)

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
