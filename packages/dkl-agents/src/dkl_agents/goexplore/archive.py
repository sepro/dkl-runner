"""The Go-Explore archive: the best known way into each cell (spec Phase 5, Sections 7.2 to 7.6)."""

from __future__ import annotations

import math
import pickle
import random
from dataclasses import dataclass, field
from pathlib import Path

from .config import SelectionConfig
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


@dataclass
class Finish:
    bonus_mask: int
    frames: int
    genes: list[Gene]
    iteration: int
    letters: int = 0  # default: archives pickled before the letters existed


def category(bonus_mask: int, letters: int) -> int:
    """One id per (bonus mask, KONG letters) pair: the key of `Archive.finishes`.

    Routes without letters keep the ids 0 to 3, the bonus mask alone, so the finishes of older
    runs and the tools that read them (videos, replays, movie presets) keep their meaning.
    """
    return bonus_mask | letters << 2


def describe(category_id: int) -> str:
    """Short label, e.g. "both bonus, K-N-" for bonus mask 3 with the letters K and N."""
    bonus = {0: "no bonus", 1: "bonus 1", 2: "bonus 2", 3: "both bonus"}[category_id & 0b11]
    letters = category_id >> 2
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


@dataclass
class Archive:
    entries: dict[CellKey, Entry] = field(default_factory=dict)
    # Best finish per category (bonus mask and letters, see `category`).
    finishes: dict[int, Finish] = field(default_factory=dict)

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

    def best_finish(self) -> Finish | None:
        if not self.finishes:
            return None
        return max(
            self.finishes.values(),
            key=lambda f: rank_key(True, f.bonus_mask, f.frames, f.letters),
        )

    def select(
        self, rng: random.Random, count: int, iteration: int, config: SelectionConfig
    ) -> list[Entry]:
        entries = sorted(self.entries.values(), key=lambda e: e.key)  # fixed order: reproducible
        weights = []
        for entry in entries:
            weight = 1.0 / math.sqrt(entry.times_chosen + 1)
            if iteration - entry.last_new_cell_iteration <= config.front_window:
                weight *= config.front_bonus
            weight *= config.bonus_bit_weight ** bin(entry.key.bonus_mask).count("1")
            weight *= config.letter_weight ** bin(entry.key.letters).count("1")
            weights.append(weight)
        return rng.choices(entries, weights=weights, k=count)

    def save(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)  # never leave a half-written archive behind

    @staticmethod
    def load(path: Path) -> Archive:
        with path.open("rb") as file:
            return pickle.load(file)
