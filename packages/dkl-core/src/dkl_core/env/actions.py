"""Discrete action sets (spec Phase 2, Section 14.4)."""

from __future__ import annotations

from dataclasses import dataclass

FORBIDDEN_BUTTONS = {"select", "start"}  # Phase 1 rules R03 and R04
# Every button: a save state keeps the buttons held when it was made, so a load must release all.
ALL_BUTTONS = ("a", "b", "down", "left", "right", "select", "start", "up")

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

# DEFAULT_ACTIONS plus moves it cannot make: a jump or roll to the left, up (ropes, barrels),
# a roll in place, and a jump while holding down. IDs 0 to 7 are the same as DEFAULT_ACTIONS,
# so every recorded route keeps its meaning. Added for Freezing Fun: with the default set,
# Go-Explore found no bonus room in 261 iterations (Jungle Jaunt: the first room at 35).
EXTENDED_ACTIONS: tuple[tuple[str, ...], ...] = DEFAULT_ACTIONS + (
    ("left", "a"),
    ("left", "b"),
    ("up",),
    ("b",),
    ("down", "a"),
    # IDs 13 to 17, added for level 4 (masts, nets and ropes): diagonal climbing and a jump
    # while holding up. G was never touched in 2600 iterations with IDs 0 to 12.
    ("up", "right"),
    ("up", "left"),
    ("up", "a"),
    ("down", "right"),
    ("down", "left"),
    # IDs 18 to 20: A is tapped (TAPPED_A), not held. Expresso flaps once per press and swimming
    # also needs repeated presses; a gene holds one button set, so a flap series needed many
    # alternating genes, which random play rarely makes.
    ("right", "a"),
    ("a",),
    ("left", "a"),
)

TAPPED_A = frozenset({18, 19, 20})
TAP_PERIOD = 8  # frames: A pressed for the first half of each period, released for the second


def buttons_at(action: int, step: int) -> tuple[str, ...]:
    """Buttons of an EXTENDED_ACTIONS action on frame `step` of its hold (tapped A included)."""
    buttons = EXTENDED_ACTIONS[action]
    if action in TAPPED_A and step % TAP_PERIOD >= TAP_PERIOD // 2:
        return tuple(b for b in buttons if b != "a")
    return buttons


@dataclass(frozen=True)
class ActionSet:
    actions: tuple[tuple[str, ...], ...] = DEFAULT_ACTIONS
    # Action IDs whose A button is tapped (TAP_PERIOD), not held. Empty for DEFAULT_ACTIONS.
    tapped: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        for buttons in self.actions:
            if FORBIDDEN_BUTTONS & set(buttons):
                raise ValueError(f"action {buttons} uses a forbidden button (select/start)")

    def __len__(self) -> int:
        return len(self.actions)

    def buttons(self, action: int) -> tuple[str, ...]:
        return self.actions[action]

    def buttons_at(self, action: int, phase: int) -> tuple[str, ...]:
        """Buttons on frame `phase` of a hold of `action` (the same rule as `buttons_at`)."""
        buttons = self.actions[action]
        if action in self.tapped and phase % TAP_PERIOD >= TAP_PERIOD // 2:
            return tuple(b for b in buttons if b != "a")
        return buttons


# The Go-Explore action set with tapped A, for agents that act on the same IDs as the routes.
EXTENDED_ACTION_SET = ActionSet(EXTENDED_ACTIONS, tapped=TAPPED_A)
