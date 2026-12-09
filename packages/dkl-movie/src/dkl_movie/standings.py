"""Live race standings: who leads, and by how many seconds.

The level is not a straight line (bonus rooms, a rope, steps back), so X does not give the order.
The path of the fastest run is the track: the progress of a run is the track point that
it has reached, and its gap is the time since the leader was at that point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dkl_movie.data import Run


@dataclass(frozen=True)
class Standing:
    key: int
    gap: float  # seconds behind the leader
    finished: float | None  # finish time in seconds


def track_progress(track: Run, run: Run) -> np.ndarray:
    """Per replay row of `run`: the row of `track` at the same place (never goes back).

    Dynamic time warping over the whole run. A search for the nearest track point failed at the
    hidden rope: the track leaves the bonus room next to the place where it went in, so runs
    that waited for the rope counted as already out of the room.
    """
    cost = np.hypot(run.x[:, None] - track.x[None, :], run.y[:, None] - track.y[None, :])
    total = np.empty(cost.shape)
    total[0] = np.cumsum(cost[0])
    for i in range(1, len(cost)):
        above = total[i - 1]
        best = np.minimum(above, np.concatenate([[np.inf], above[:-1]]))
        left = np.inf
        row = []
        for b, c in zip(best.tolist(), cost[i].tolist(), strict=True):
            left = c + (b if b < left else left)
            row.append(left)
        total[i] = row
    progress = np.zeros(len(run.frames), np.int64)
    i = len(cost) - 1
    j = len(track.frames) - 1 if run.success else int(total[-1].argmin())
    progress[i] = j
    while i > 0:
        options = [(total[i - 1, j], i - 1, j)]
        if j > 0:
            options += [(total[i - 1, j - 1], i - 1, j - 1), (total[i, j - 1], i, j - 1)]
        _, row_before, j = min(options)
        if row_before < i:  # entered this row of the run: keep its furthest track row
            i = row_before
            progress[i] = j
    return progress


class Standings:
    def __init__(self, runs: list[Run]) -> None:
        finished = [r for r in runs if r.success] or runs
        self.track = min(finished, key=lambda r: r.last_frame)
        self.runs = runs
        self.progress = {r.key: track_progress(self.track, r) for r in runs}
        # Per track row: the first frame at which any run was there.
        self.first = np.full(len(self.track.frames), np.inf)
        for run in runs:
            reached = np.searchsorted(self.progress[run.key], np.arange(len(self.first)))
            valid = reached < len(run.frames)
            self.first[valid] = np.minimum(self.first[valid], run.frames[reached[valid]])

    def at(self, frame: float) -> list[Standing]:
        finished, running = [], []
        for run in self.runs:
            if run.success and frame >= run.last_frame:
                finished.append(run)
                continue
            i = max(int(np.searchsorted(run.frames, frame, side="right")) - 1, 0)
            at = int(self.progress[run.key][i])
            running.append((-at, run.key, max(0.0, float(frame - self.first[at]) / 60)))
        finished.sort(key=lambda r: r.last_frame)
        running.sort()
        # 0, or (before the first finish) the time since the leader passed its last track point.
        leader_gap = running[0][2] if running and not finished else 0.0
        winner = finished[0].last_frame if finished else 0
        # Finished runs come first: near the exit a running agent can be at the same track point.
        return [
            Standing(run.key, (run.last_frame - winner) / 60, run.last_frame / 60)
            for run in finished
        ] + [Standing(key, max(0.0, gap - leader_gap), None) for _, key, gap in running]
