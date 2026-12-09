"""Speed records and race standings (no ROM, no replay files)."""

import numpy as np

from dkl_movie.data import Run
from dkl_movie.records import Candidate, find_records
from dkl_movie.standings import Standings


def run(key: int, x: np.ndarray, stop: str = "S05") -> Run:
    n = len(x)
    zeros = np.zeros(n, np.int64)
    return Run(key, 0, key, np.arange(n) * 4, x.astype(np.float32), zeros.astype(np.float32),
               zeros, zeros, zeros, stop)  # fmt: skip


def test_records_follow_the_time_not_the_steps():
    def candidate(steps: int, frames: int, time: float) -> Candidate:
        return Candidate("run", steps, frames, time, "*")

    records = find_records(
        [candidate(100, 3000, 5.0), candidate(50, 3100, 1.0), candidate(80, 3050, 9.0),
         candidate(70, 2990, 8.0)]
    )  # fmt: skip
    assert [r.frames for r in records] == [3100, 3000, 2990]


def test_standings_on_a_track_that_turns_back():
    # Right to 400, back to 100, right to 600: X alone does not give the order.
    track = np.concatenate(
        [np.arange(0, 400, 10), np.arange(400, 100, -10), np.arange(100, 601, 10)]
    )
    slow = np.repeat(track, 2)
    standings = Standings([run(1, slow), run(2, track)])
    middle = standings.at(55 * 4)  # the fast run goes back (x 250), the slow one is at x 270
    assert [s.key for s in middle] == [2, 1]
    assert abs(middle[1].gap - 27 * 4 / 60) < 0.2  # the fast run was there 27 rows ago
    end = standings.at(10_000)
    assert [s.key for s in end] == [2, 1]
    assert end[0].finished == (len(track) - 1) * 4 / 60
    assert all(s.finished is not None for s in end)


def test_unfinished_run_stays_behind():
    track = np.arange(0, 600, 10)
    standings = Standings([run(1, track), run(2, track[:30], stop="S03")])
    last = standings.at(10_000)[-1]
    assert last.key == 2 and last.finished is None


def test_finished_runs_stay_ahead_of_a_run_at_the_exit():
    track = np.arange(0, 600, 10)
    waits = np.concatenate([track, np.full(30, track[-1])])  # stands at the exit before it finishes
    standings = Standings([run(1, waits), run(2, track)])
    rows = standings.at((len(track) + 10) * 4)
    assert [s.key for s in rows] == [2, 1]
    assert rows[0].finished is not None and rows[1].finished is None
