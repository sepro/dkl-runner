"""Stop conditions (spec Phase 1, Section 6; Phase 3, Section 5).

Verified in Phase 1:

- Any enemy hit sets player_state to 0x25 (dying) on the hit frame, with or
  without a partner. With DK alone, the life is removed ~130 frames later.
  With a partner, active_kong changes and partner_present goes to 0 ~123 frames later.
- A fall into a pit never sets 0x25. Lives drop at once and the location byte
  reads 0x00 on the next frame. Only S04 (or S08) catches it.
- Touching the level exit sets player_state to 0x1E within a few frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from dkl_core.env.state import GameState

DYING = 0x25
FINISHING_LEVEL = 0x1E

TERMINATING = {"S01", "S02", "S03", "S04", "S05", "S08"}
TRUNCATING = {"S06", "S07"}


class StopTracker(Protocol):
    """What DKLEnv needs from its stop conditions. A trainer can plug in its own rules."""

    max_x: float
    max_x_frame: int

    def reset(self, start: GameState) -> None: ...

    def check(self, state: GameState, step: int) -> str | None: ...


def detect_stop(start: GameState, current: GameState) -> str | None:
    """First game-event stop condition that is true, or None.

    Compares against the start of the run (not only the previous frame), so a
    missed frame can never hide a stop.
    """
    if current.player_state == FINISHING_LEVEL:
        return "S05"
    if current.kong != start.kong:
        return "S01"
    if current.partner < start.partner:
        return "S02"
    if current.player_state == DYING:
        return "S03"
    if current.lives < start.lives:
        return "S04"
    if current.map_id != start.map_id:
        return "S08"
    return None


@dataclass
class StopConditions:
    """Game events plus the two time limits.

    S06: no new maximum X for `no_progress_frames` frames (default 300 = 5 seconds).
    S07: the run is longer than `max_steps` steps.
    """

    no_progress_frames: int = 300
    max_steps: int = 5000
    enabled: frozenset[str] = field(default_factory=lambda: frozenset(TERMINATING | TRUNCATING))

    def reset(self, start: GameState) -> None:
        self.start = start
        self.max_x = start.x
        self.max_x_frame = 0

    def check(self, state: GameState, step: int) -> str | None:
        event = detect_stop(self.start, state)
        if event and event in self.enabled:
            return event
        if state.x > self.max_x + 1:
            self.max_x = state.x
            self.max_x_frame = state.frame
        if "S06" in self.enabled and state.frame - self.max_x_frame >= self.no_progress_frames:
            return "S06"
        if "S07" in self.enabled and step >= self.max_steps:
            return "S07"
        return None
