"""Hard spots on the route, measured from the training episodes (no hand-written positions).

For each waypoint the map keeps (with exponential decay, so it follows the current policy):

- visits: episodes that reached the waypoint,
- failures: episodes that ended there by a hit, a death or a stall (S06).

The failure rate failures / visits is low on most waypoints and high where the policy is stuck
(Jungle Jaunt: the hidden rope into room 0x28, waypoints 105 to 111). Demo samples a few
waypoints before such a waypoint get a cloning weight; all other samples get none. So the same
training method works on every level: cloning appears where the policy fails and fades once
the spot is learned.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

FAILURE_STOPS = frozenset({"S01", "S02", "S03", "S04", "S06", "S08", "S13", "S14", "S16"})


def stalled(rates: list[float], window: int, patience: int, min_gain: float) -> bool:
    """True when the rolling mean of the eval rates had no new best for `patience` evals.

    A new best must beat the best before it by min_gain: one lucky test does not reset the wait.
    """
    if len(rates) < window + patience:
        return False
    rolling = np.convolve(np.asarray(rates, float), np.ones(window) / window, mode="valid")
    before, recent = rolling[:-patience], rolling[-patience:]
    return len(before) > 0 and float(recent.max()) < float(before.max()) + min_gain


class HazardMap:
    def __init__(
        self,
        waypoints: int,
        decay: float = 0.9995,
        threshold: float = 0.3,
        min_visits: float = 30.0,
        lead: int = 3,
        span: int = 1,
    ) -> None:
        self.visits = np.zeros(waypoints)
        self.failures = np.zeros(waypoints)
        self.decay = decay
        self.threshold = threshold
        self.min_visits = min_visits
        self.lead = lead
        # Failures counted over waypoints w .. w + span - 1, per visit of w: the share of the runs
        # that reach w and are lost soon after. With span 1 a stretch where runs fail over several
        # waypoints stays below the threshold: level 2 of ppo_multi_002 lost about a third of its
        # level-start runs at two Kritters (waypoints 41 to 56), but no single waypoint passed 0.2.
        self.span = span
        # Hysteresis: a hard spot stays hard until its rate falls below release x threshold.
        # Without it a spot near the threshold switched on and off every few rollouts.
        self.release = 2 / 3
        self.marked = np.zeros(waypoints, bool)
        # Spots before this waypoint get no cloning and no practice starts. The trainer sets it to
        # the curriculum frontier: on level 2, 15 spots over the whole level shared the practice,
        # and the gap that held the frontier back got a fifth of it (ppo_multi_002).
        self.first = 0

    def add(self, summary: dict[str, Any]) -> None:
        """One finished episode (RouteTracker.summary)."""
        self.visits *= self.decay
        self.failures *= self.decay
        first = max(summary["start_waypoint"], 0)
        last = summary["waypoint"]
        if last < first:
            return  # ended before reaching the first waypoint of its start
        self.visits[first : last + 1] += 1
        if summary["stop"] in FAILURE_STOPS:
            self.failures[last] += 1

    def rates(self) -> np.ndarray:
        failures = self.failures
        if self.span > 1:
            ahead = np.concatenate([np.cumsum(failures[::-1])[::-1], [0.0]])
            end = np.minimum(np.arange(len(failures)) + self.span, len(failures))
            failures = ahead[: len(failures)] - ahead[end]
        rates = np.divide(
            failures, self.visits, out=np.zeros_like(self.failures), where=self.visits > 0
        )
        rates[self.visits < self.min_visits] = 0.0  # too few episodes to judge
        return rates

    def hard(self) -> np.ndarray:
        """Hard spot indices: rate above the threshold, kept until below release x threshold."""
        rates = self.rates()
        self.marked = (rates > self.threshold) | (
            self.marked & (rates > self.threshold * self.release)
        )
        return np.flatnonzero(self.marked)

    def sample_weights(self, sample_waypoints: np.ndarray) -> np.ndarray:
        """Cloning weight per demo sample: from the hardest waypoint 0 to `lead` ahead of it.

        Only marked spots count; the weight rises from 0 at the release rate to 1 at a failure
        rate of 1. A sample at
        waypoint w covers the hard spots at w .. w + lead: the moves into a hard spot come
        before the waypoint where the episodes end.
        """
        floor = self.threshold * self.release
        excess = np.clip((self.rates() - floor) / (1 - floor), 0.0, 1.0)
        excess[~self.marked] = 0.0
        excess[: self.first] = 0.0
        n = len(excess)
        weights = np.zeros(len(sample_waypoints))
        for i, w in enumerate(sample_waypoints):
            lo = max(int(w), 0)
            hi = min(int(w) + self.lead, n - 1)
            if lo <= hi:
                weights[i] = excess[lo : hi + 1].max()
        return weights

    def spot_weights(self) -> list[tuple[int, float]]:
        """(waypoint, weight) of each marked hard spot, for the hard-spot starts."""
        floor = self.threshold * self.release
        rates = self.rates()
        return [
            (int(w), float(np.clip((rates[w] - floor) / (1 - floor), 0.0, 1.0)))
            for w in np.flatnonzero(self.marked)
            if w >= self.first
        ]

    def save(self, path: Path) -> None:
        rates = self.rates()
        path.write_text(
            json.dumps(
                {
                    "visits": self.visits.round(3).tolist(),
                    "failures": self.failures.round(3).tolist(),
                    "hard": [
                        {"waypoint": int(w), "failure_rate": round(float(rates[w]), 3)}
                        for w in self.hard()
                    ],
                }
            )
        )

    def load(self, path: Path) -> None:
        data = json.loads(path.read_text())
        if len(data["visits"]) == len(self.visits):  # same route
            self.visits = np.asarray(data["visits"], float)
            self.failures = np.asarray(data["failures"], float)
