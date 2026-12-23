"""The Go-Explore archive: the best known way into each cell (spec Phase 5, Sections 7.2 to 7.6)."""

from __future__ import annotations

import math
import pickle
import random
from dataclasses import dataclass, field
from pathlib import Path

from dkl_core import paths

from .climb import NO_MEMORY, Memory
from .config import GoExploreConfig, SelectionConfig
from .runner import Arrival, CellKey, Gene


@dataclass
class Entry:
    key: CellKey
    genes: list[Gene]
    state: bytes  # zlib-compressed save state
    frames: int
    found_iteration: int
    parent: CellKey | None = None
    times_chosen: int = 0
    times_seen: int = 0
    last_new_cell_iteration: int = -1  # last iteration in which a run from here found a new cell
    climb: Memory = NO_MEMORY  # what the climb rules know at the state (climb.ClimbRules)


@dataclass
class Finish:
    bonus_mask: int
    frames: int
    genes: list[Gene]
    iteration: int
    letters: int = 0  # default: archives pickled before the letters existed


def category(bonus_mask: int, letters: int) -> int:
    """One id per (bonus mask, KONG letters) pair: the key of `Archive.finishes`.

    Bits 1 to 0: bonus bits 1 to 0. Bits 5 to 2: the letters. Bits 6 and up: bonus bits 2 and up
    (levels with more than two bonus rooms). Routes without letters on a level with two rooms
    keep the ids 0 to 3, so the finishes of older runs and the tools that read them (videos,
    replays, movie presets) keep their meaning.
    """
    return (bonus_mask & 0b11) | letters << 2 | (bonus_mask >> 2) << 6


def split_category(category_id: int) -> tuple[int, int]:
    """(bonus mask, letters): the inverse of `category`."""
    return (category_id & 0b11) | (category_id >> 6) << 2, (category_id >> 2) & 0b1111


def describe(category_id: int) -> str:
    """Short label, e.g. "both bonus, K-N-" for bonus mask 3 with the letters K and N."""
    mask, letters = split_category(category_id)
    if mask < 4:
        bonus = {0: "no bonus", 1: "bonus 1", 2: "bonus 2", 3: "both bonus"}[mask]
    else:
        bonus = "bonus " + "+".join(str(b + 1) for b in range(mask.bit_length()) if mask >> b & 1)
    if not letters:
        return bonus
    return bonus + ", " + "".join(c if letters & (8 >> i) else "-" for i, c in enumerate("KONG"))


def rank_key(
    finished: bool, bonus_mask: int, frames: int, letters: int = 0
) -> tuple[int, int, int, int]:
    """Section 7.6, extended: complete, bonus rooms, KONG letters, then the lowest frames.

    Sort descending. Bonus rooms rank above letters: a room is a long detour, a letter a
    short one, and a route with more of either always beats a faster route with fewer.
    """
    return (int(finished), bin(bonus_mask).count("1"), bin(letters).count("1"), -frames)


def chart_score(finished: bool, bonus_mask: int, frames: int, letters: int = 0) -> int:
    return (
        100_000 * int(finished)
        + 10_000 * bin(bonus_mask).count("1")
        + 2_500 * bin(letters).count("1")
        - frames
    )


# Route pool (user, 18 Dec 2026): up to POOL_SIZE complete routes per category with different
# paths. Path = the set of coarse squares (map, x // POOL_SQUARE, y // POOL_SQUARE) a route passes.
POOL_SIZE = 8
POOL_SQUARE = 64
POOL_DISTANCE = 0.2  # Jaccard distance: at least 20% of the squares differ


def path_distance(a: frozenset, b: frozenset) -> float:
    union = len(a | b)
    return 1.0 - len(a & b) / union if union else 0.0


@dataclass
class PooledFinish:
    finish: Finish
    path: frozenset


@dataclass
class Archive:
    entries: dict[CellKey, Entry] = field(default_factory=dict)
    # Best finish per category (bonus mask and letters, see `category`).
    finishes: dict[int, Finish] = field(default_factory=dict)
    # Bonus map ID -> bit, found during the run (LevelConfig.discover_bonus_maps). Kept in the
    # archive because the bits in every saved cell key depend on it.
    bonus_maps: dict[int, int] = field(default_factory=dict)
    # Different complete routes per category (see add_to_pool).
    finish_pool: dict[int, list[PooledFinish]] = field(default_factory=dict)

    def best_frames(self) -> dict[CellKey, int]:
        return {key: entry.frames for key, entry in self.entries.items()}

    def add(self, arrival: Arrival, iteration: int, parent: CellKey | None) -> str | None:
        """Add or replace an entry. Returns "new", "faster" or None (no change)."""
        current = self.entries.get(arrival.key)
        if current is not None and arrival.frames >= current.frames:
            return None
        entry = Entry(
            key=arrival.key,
            genes=arrival.genes,
            state=arrival.state,
            frames=arrival.frames,
            found_iteration=iteration if current is None else current.found_iteration,
            parent=parent,
            # A faster entry gets new exploration: its later cells may now be reachable sooner.
            times_chosen=0,
            times_seen=current.times_seen if current else 0,
            climb=arrival.climb,
        )
        self.entries[arrival.key] = entry
        return "new" if current is None else "faster"

    def is_new_finish(self, mask: int, frames: int, letters: int = 0) -> bool:
        current = self.finishes.get(category(mask, letters))
        return current is None or frames < current.frames

    def add_finish(
        self, mask: int, frames: int, genes: list[Gene], iteration: int, letters: int = 0
    ) -> bool:
        if not self.is_new_finish(mask, frames, letters):
            return False
        self.finishes[category(mask, letters)] = Finish(
            mask, frames, list(genes), iteration, letters
        )
        return True

    def pool(self, category_id: int) -> list[PooledFinish]:
        """The pool of different complete routes of one category (fastest first)."""
        # Archives pickled before 18 Dec 2026 have no pool.
        if not hasattr(self, "finish_pool"):
            self.finish_pool = {}
        return self.finish_pool.setdefault(category_id, [])

    def pool_wants(self, category_id: int, frames: int) -> bool:
        """Cheap pre-check before a replay: could a route this fast enter the pool?"""
        pool = self.pool(category_id)
        return len(pool) < POOL_SIZE or frames < pool[-1].finish.frames

    def add_to_pool(self, category_id: int, finish: Finish, path: frozenset) -> str | None:
        """Keep up to POOL_SIZE routes that take clearly different paths (user, 18 Dec 2026).

        A route that is near an existing one (path distance below POOL_DISTANCE) replaces it
        only when it is faster; otherwise a new route takes a free place or the slowest one's.
        PPO can then fall back to another route when one has a section it cannot learn.
        """
        pool = self.pool(category_id)
        for index, other in enumerate(pool):
            if path_distance(path, other.path) < POOL_DISTANCE:
                if finish.frames >= other.finish.frames:
                    return None
                pool[index] = PooledFinish(finish, path)
                pool.sort(key=lambda p: p.finish.frames)
                return "faster"
        if len(pool) >= POOL_SIZE and finish.frames >= pool[-1].finish.frames:
            return None
        pool.append(PooledFinish(finish, path))
        pool.sort(key=lambda p: p.finish.frames)
        del pool[POOL_SIZE:]
        return "new"

    def best_finish(self) -> Finish | None:
        if not self.finishes:
            return None
        return max(
            self.finishes.values(),
            key=lambda f: rank_key(True, f.bonus_mask, f.frames, f.letters),
        )

    def select(
        self,
        rng: random.Random,
        count: int,
        iteration: int,
        config: SelectionConfig,
        main_map: int | None = None,
    ) -> list[Entry]:
        entries = sorted(self.entries.values(), key=lambda e: e.key)  # fixed order: reproducible
        weights = []
        for entry in entries:
            weight = 1.0 / math.sqrt(entry.times_chosen + 1)
            # Classic Go-Explore count bonus: cells that runs rarely pass through are at the edge
            # of what is known. 0.0 = off (the Phase 5 behaviour).
            weight *= (entry.times_seen + 1) ** -config.seen_power
            if iteration - entry.last_new_cell_iteration <= config.front_window:
                weight *= config.front_bonus
            weight *= config.bonus_bit_weight ** bin(entry.key.bonus_mask).count("1")
            # Inside a bonus room the room's bit is not set yet (it is set on the way out), so
            # without this the few room cells get no more runs than any of thousands of plain
            # cells. Measured on Freezing Fun: 3 room cells, no new one in 20 iterations.
            if main_map is not None and entry.key.map_id != main_map:
                weight *= config.room_weight
            weight *= config.letter_weight ** bin(entry.key.letters).count("1")
            if entry.key.rambi:  # riding an animal buddy (Rambi or Expresso)
                weight *= config.animal_weight
            weights.append(weight)
        if main_map is None or (config.room_share <= 0 and not config.room_share_done):
            return rng.choices(entries, weights=weights, k=count)
        return self._select_with_room_share(rng, count, config, main_map, entries, weights)

    def _select_with_room_share(
        self,
        rng: random.Random,
        count: int,
        config: SelectionConfig,
        main_map: int,
        entries: list[Entry],
        weights: list[float],
    ) -> list[Entry]:
        """A fixed share of the runs starts in bonus rooms, first in rooms nobody completed.

        Weights alone did not keep runs in a hard room: every run in a room passes the same few
        cells, so the count bonus (seen_power) cut their weight by about 8 and cancelled most of
        room_weight (level 4: room 0x23 got 10.6% of the runs). A fixed share cannot be cancelled.
        """
        completed = 0
        for entry in entries:
            completed |= entry.key.bonus_mask
        bit = self.bonus_maps
        open_rooms = {m for m, b in bit.items() if not completed >> b & 1}
        rooms = open_rooms or set(bit)
        in_room = [i for i, e in enumerate(entries) if e.key.map_id in rooms]
        other = [i for i in range(len(entries)) if entries[i].key.map_id not in rooms]
        share = config.room_share
        if not open_rooms and config.room_share_done is not None:
            share = config.room_share_done
        room_count = round(count * share) if in_room else 0
        if not other:
            room_count = count
        chosen = []
        if room_count:
            picks = rng.choices(in_room, weights=[weights[i] for i in in_room], k=room_count)
            chosen += [entries[i] for i in picks]
        if count - room_count:
            picks = rng.choices(other, weights=[weights[i] for i in other], k=count - room_count)
            chosen += [entries[i] for i in picks]
        return chosen

    def save(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)  # never leave a half-written archive behind

    @staticmethod
    def load(path: Path) -> Archive:
        with path.open("rb") as file:
            return pickle.load(file)


def with_archive_maps(config: GoExploreConfig) -> GoExploreConfig:
    """The config with the bonus maps the run discovered (LevelConfig.discover_bonus_maps).

    Every tool that replays routes (polish, replays, videos) builds its own Runner from the
    config. In discover mode the config lists no bonus maps, so a return from a room would
    stop the replay (S12). Found on Freezing Fun: every replay through the room stopped there.
    """
    archive_path = paths.run_dir(config.experiment_id) / "archive.pkl"
    if not config.level.discover_bonus_maps or not archive_path.exists():
        return config
    maps = dict(getattr(Archive.load(archive_path), "bonus_maps", {}) or {})
    level = config.level.model_copy(update={"bonus_maps": maps})
    return config.model_copy(update={"level": level})
