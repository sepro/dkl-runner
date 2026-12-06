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

FAILURE_STOPS = frozenset({"S01", "S02", "S03", "S04", "S06", "S08", "S13"})


class HazardMap:
    def __init__(
        self,
        waypoints: int,
        decay: float = 0.9995,
        threshold: float = 0.3,
        min_visits: float = 30.0,
        lead: int = 3,
    ) -> None:
        self.visits = np.zeros(waypoints)
        self.failures = np.zeros(waypoints)
        self.decay = decay
        self.threshold = threshold
        self.min_visits = min_visits
        self.lead = lead
        # Hysteresis: a hard spot stays hard until its rate falls below release x threshold.
        # Without it a spot near the threshold switched on and off every few rollouts.
        self.release = 2 / 3
        self.marked = np.zeros(waypoints, bool)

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
        rates = np.divide(
            self.failures, self.visits, out=np.zeros_like(self.failures), where=self.visits > 0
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
