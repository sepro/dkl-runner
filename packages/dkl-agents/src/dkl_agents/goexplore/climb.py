"""Rules that keep a route logical on a level that goes up (user, 23 Dec 2026, level 4).

- S15: a bounce on an object type that the config names. The level 4 route jumped from a rope
  ladder onto a leaping Kritter to cross a gap. Go-Explore finds such a bounce by trying; PPO
  has to time it from what it sees.
  A stomp on an enemy that walks on a platform, or a bounce on a tire, stays allowed.
- S16: the Kong stands (or holds on) more than `max_descent` px below the highest place where it
  stood so far. Going back down is rarely needed on the way up.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

JUMPING = 0x29
# Standing, rolling, crouching, on a rope, on a rope ladder: the Kong is somewhere, not in the air.
HOLDING_ON = frozenset({0x28, 0x27, 0x26, 0x23, 0x19})
BOUNCE_REACH_X, BOUNCE_REACH_Y = 24, 48  # px: the object under a bounce
SETTLE_FRAMES = 30  # after a load or a map change the position is not reliable yet
NO_TOP = float("inf")
# What the rules know at a frame: top, settled, previous y, previous dy, previous state. It is saved
# with every archive state. Without it a run from a state in the middle of a fall did not see the
# fall, and a banned bounce in its first frames passed (level 4, 23 Dec 2026: 466 routes that the
# replay from the start refused).
Memory = tuple[float, int, float | None, float, int]
NO_MEMORY: Memory = (NO_TOP, 0, None, 0.0, 0)


class ClimbRules:
    def __init__(
        self,
        no_bounce_on: list[int],
        max_descent: int | None,
        objects: Callable[[], list[Any]],
    ) -> None:
        self.no_bounce_on = frozenset(no_bounce_on)
        self.max_descent = max_descent
        self.objects = objects
        self.reset()

    @property
    def active(self) -> bool:
        return bool(self.no_bounce_on) or self.max_descent is not None

    def reset(self, memory: Memory = NO_MEMORY) -> None:
        # top: smallest y (highest place) where the Kong stood
        self.top, self.settled, self.previous_y, self.previous_dy, self.previous_state = memory

    def memory(self) -> Memory:
        return self.top, self.settled, self.previous_y, self.previous_dy, self.previous_state

    def check(self, state: int, x: float, y: float, on_main_map: bool) -> str | None:
        """Call on every frame."""
        if not on_main_map:
            self.settled, self.previous_y, self.previous_dy = 0, None, 0.0
            return None
        self.settled += 1
        dy = 0.0 if self.previous_y is None else y - self.previous_y
        if abs(dy) >= 32:  # a map change moves the Kong far in one frame
            self.settled, dy = 0, 0.0
        bounce = (
            state == JUMPING and self.previous_state == JUMPING and self.previous_dy > 0 and dy < 0
        )
        self.previous_y, self.previous_dy, self.previous_state = y, dy, state
        if bounce and self.no_bounce_on and self._banned_below(x, y):
            return "S15"
        if state in HOLDING_ON and self.settled > SETTLE_FRAMES:
            self.top = min(self.top, y)
            if self.max_descent is not None and y > self.top + self.max_descent:
                return "S16"
        return None

    def _banned_below(self, x: float, y: float) -> bool:
        return any(
            o.update_function in self.no_bounce_on
            and abs(o.x - x) <= BOUNCE_REACH_X
            and -8 <= o.y - y <= BOUNCE_REACH_Y
            for o in self.objects()
        )
