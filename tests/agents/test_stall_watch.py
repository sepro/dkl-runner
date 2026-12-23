"""Stall watchdog of the route trainer (eval.stall_stop_steps, 18 Dec 2026)."""

from dkl_agents.ppo.route_train import steps_since_improvement


def row(step: int, progress: float, target: float = 0.0, frontier: int | None = 644) -> dict:
    return {"step": step, "progress_mean": progress, "target_rate": target, "frontier": frontier}


def test_flat_tests_count_from_the_first():
    rows = [row(s, 0.0153) for s in range(326_500_000, 333_000_001, 500_000)]
    assert steps_since_improvement(rows, 0.02) == 6_500_000


def test_progress_frontier_and_target_reset_the_count():
    rows = [row(1_000_000, 0.10), row(2_000_000, 0.13), row(3_000_000, 0.13)]
    assert steps_since_improvement(rows, 0.02) == 1_000_000
    rows.append(row(4_000_000, 0.13, frontier=600))
    assert steps_since_improvement(rows, 0.02) == 0
    rows += [row(5_000_000, 0.13, frontier=600), row(6_000_000, 0.13, target=0.05, frontier=600)]
    assert steps_since_improvement(rows, 0.02) == 0


def test_small_gains_do_not_count():
    rows = [row(1_000_000, 0.10), row(2_000_000, 0.11), row(3_000_000, 0.115)]
    assert steps_since_improvement(rows, 0.02) == 2_000_000
    assert steps_since_improvement([], 0.02) == 0


def test_a_steady_climb_in_small_steps_is_not_a_stall():
    # Level 7, 19 Dec: each test under 0.02 above the one before, 0.05 in all over 3 M steps.
    values = [0.0395, 0.0464, 0.0579, 0.0685, 0.0736, 0.0773, 0.0831]
    rows = [
        {"step": 352_000_000 + i * 500_000, "progress_mean": v, "target_rate": 0.0, "frontier": 0}
        for i, v in enumerate(values)
    ]
    assert steps_since_improvement(rows, 0.02) < 3_000_000
