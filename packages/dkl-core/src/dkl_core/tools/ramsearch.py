"""RAM search primitives shared by tool T2 (scan) and tool T3 (diff).

The functions work on plain `bytes` snapshots of WRAM, so they are easy to test
and work the same in scripts, notebooks and the interactive CLIs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from dkl_core.memory import ReadableMemory

WRAM_START = 0xC000
WRAM_END = 0xDFFF  # inclusive


def snapshot(memory: ReadableMemory, start: int = WRAM_START, end: int = WRAM_END) -> bytes:
    return bytes(memory[address] for address in range(start, end + 1))


# --- Tool T2: narrowing scan ---------------------------------------------------------------

Comparison = Callable[[int, int], bool]

COMPARISONS: dict[str, Comparison] = {
    "increased": lambda old, new: new > old,
    "decreased": lambda old, new: new < old,
    "unchanged": lambda old, new: new == old,
    "changed": lambda old, new: new != old,
}


@dataclass
class Scan:
    """A Cheat Engine style search over single bytes of WRAM.

    Start with every address as a candidate, then remove candidates after each
    action with a filter. Single bytes are enough to find the low byte of any
    multi-byte value; the neighbours are then checked by hand.
    """

    start: int = WRAM_START
    previous: bytes = b""
    candidates: set[int] = field(default_factory=set)
    history: list[str] = field(default_factory=list)

    def begin(self, current: bytes) -> int:
        self.previous = current
        self.candidates = set(range(self.start, self.start + len(current)))
        self.history = ["begin"]
        return len(self.candidates)

    def _value(self, data: bytes, address: int) -> int:
        return data[address - self.start]

    def filter(self, current: bytes, rule: str) -> int:
        """Keep candidates that match `rule`: a COMPARISONS key or "eq <value>"."""
        if rule.startswith("eq "):
            target = int(rule.split()[1], 0)
            keep = {a for a in self.candidates if self._value(current, a) == target}
        else:
            compare = COMPARISONS[rule]
            keep = {
                a
                for a in self.candidates
                if compare(self._value(self.previous, a), self._value(current, a))
            }
        self.candidates = keep
        self.previous = current
        self.history.append(rule)
        return len(keep)

    def listing(self, current: bytes, limit: int = 40) -> list[tuple[int, int]]:
        return [(a, self._value(current, a)) for a in sorted(self.candidates)[:limit]]


# --- Tool T3: snapshot diff ----------------------------------------------------------------


@dataclass(frozen=True)
class Change:
    address: int
    old: int
    new: int


def diff(before: bytes, after: bytes, start: int = WRAM_START) -> list[Change]:
    return [
        Change(start + i, old, new)
        for i, (old, new) in enumerate(zip(before, after, strict=True))
        if old != new
    ]


def consistent_changes(diffs: Iterable[list[Change]]) -> dict[int, tuple[int, int]]:
    """Addresses that changed in every diff, with the same old and new value each time.

    An event repeated three times from the same save state should change its
    flag the same way each time; noise (timers, RNG, animation) does not.
    """
    common: dict[int, tuple[int, int]] | None = None
    for changes in diffs:
        current = {c.address: (c.old, c.new) for c in changes}
        if common is None:
            common = current
        else:
            common = {a: v for a, v in common.items() if current.get(a) == v}
    return common or {}


def changed_in_all(diffs: Iterable[list[Change]]) -> set[int]:
    """Addresses that changed in every diff, whatever the values. Looser than above."""
    sets = [{c.address for c in changes} for changes in diffs]
    return set.intersection(*sets) if sets else set()
