"""Where the agent's 100% runs lose time against the reference route, and who was fast there.

Measured on ppo_route_jj_002 at 39.75 M: the lost time sits in a few segments where the agent hops
(1.34 px per frame) and the route runs (2.25). Running needs B held through a 35-frame roll, and
94% of the agent's rolls ended in a jump after 16 frames. The fastest tenth of the agent's own
passes, added up per segment, was already faster than the route.

The pace map therefore weights cloning samples by time, as the hazard map weights them by failure:

- route samples, where the agent's median pass is slower than the route;
- own samples, from passes in the fastest quantile at that place.

A pass is the time over `window` waypoints around a waypoint. Only 100% finishes are measured, so
a fast pass that cost a letter, a room or the run is never a model to copy.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np


def arrival_frames(waypoints: np.ndarray, count: int, frame_skip: int) -> np.ndarray:
    """Frames from the episode start to each waypoint; index `count` is the finish.

    NaN for waypoints at or before the episode start. A waypoint that a shortcut skipped gets
    the arrival of the next one reached.
    """
    arrival = np.searchsorted(waypoints, np.arange(count + 1)).astype(float) * frame_skip
    arrival[: int(waypoints[0]) + 1] = np.nan
    return arrival


class PaceMap:
    def __init__(
        self,
        reference: np.ndarray,  # route frames at each waypoint, then at the finish
        frame_skip: int,
        window: int = 8,
        min_excess: float = 8.0,
        quantile: float = 0.25,
        min_passes: int = 20,
    ) -> None:
        self.frame_skip = frame_skip
        self.min_excess = min_excess
        self.quantile = quantile
        self.min_passes = min_passes
        self.count = len(reference) - 1
        centre = np.arange(self.count)
        self.first = np.maximum(centre - window // 2, 0)
        self.last = np.minimum(centre + window // 2, self.count)
        self.reference = (reference[self.last] - reference[self.first]).astype(float)
        self.excess = np.zeros(self.count)  # median frames lost per window against the route
        self.own_gain = np.zeros((0, self.count))  # per episode: frames faster than the median

    def update(self, episodes: Sequence[np.ndarray]) -> None:
        """Measure from the waypoint column of each own 100% finish."""
        if not episodes:
            return
        arrival = np.stack([arrival_frames(w, self.count, self.frame_skip) for w in episodes])
        passes = arrival[:, self.last] - arrival[:, self.first]
        enough = (~np.isnan(passes)).sum(axis=0) >= self.min_passes
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # waypoints without any pass
            median = np.nanmedian(passes, axis=0)
            fast = np.nanquantile(passes, self.quantile, axis=0)
        self.excess = np.where(enough, np.nan_to_num(median - self.reference), 0.0)
        # One env step is the resolution: a pass must beat the median by at least that.
        chosen = enough & (passes <= fast) & (median - passes >= self.frame_skip)
        self.own_gain = np.where(chosen, np.nan_to_num(median - passes), 0.0)

    def slow(self) -> np.ndarray:
        return np.flatnonzero(self.excess >= self.min_excess)

    def demo_weights(self, waypoints: np.ndarray) -> np.ndarray:
        """Weight per route sample: frames lost around its waypoint, 0 where the pace is fine."""
        weights = np.where(self.excess >= self.min_excess, self.excess, 0.0)
        return np.where(waypoints >= 0, weights[np.maximum(waypoints, 0)], weights[0])

    def own_weights(self, episodes: Sequence[np.ndarray]) -> np.ndarray:
        """Weight per own sample (episodes in the order of `update`): frames its pass gained."""
        if not episodes:
            return np.zeros(0)
        return np.concatenate(
            [gain[np.maximum(w, 0)] for gain, w in zip(self.own_gain, episodes, strict=True)]
        )
