"""Discrete action sets (spec Phase 2, Section 14.4)."""

from __future__ import annotations

from dataclasses import dataclass

FORBIDDEN_BUTTONS = {"select", "start"}  # Phase 1 rules R03 and R04

DEFAULT_ACTIONS: tuple[tuple[str, ...], ...] = (
    (),
    ("right",),
    ("right", "b"),
    ("right", "a"),
    ("right", "b", "a"),
    ("left",),
    ("a",),
    ("down",),
)


@dataclass(frozen=True)
class ActionSet:
    actions: tuple[tuple[str, ...], ...] = DEFAULT_ACTIONS

    def __post_init__(self) -> None:
        for buttons in self.actions:
            if FORBIDDEN_BUTTONS & set(buttons):
                raise ValueError(f"action {buttons} uses a forbidden button (select/start)")

    def __len__(self) -> int:
        return len(self.actions)

    def buttons(self, action: int) -> tuple[str, ...]:
        return self.actions[action]
