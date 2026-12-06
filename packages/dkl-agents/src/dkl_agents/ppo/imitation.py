"""Behaviour cloning data: the reference route replayed through the route env.

The route's holds do not line up with the frame skip. The replay therefore plays the route
frame-exact (`DKLEnv.step_segments`) and cuts it into frame-skip windows; the label of a window
is the action held for most of its frames. The observations are the ones PPO will see.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .route_env import RouteEnv


def demo_dataset(env: RouteEnv) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict]:
    """(observations, actions, waypoint per sample, end summary) of the reference route."""
    observation, _ = env.reset(options={"level_start": True, "start_delay": 0})
    # Per frame: (gene index, action, tap phase within the gene).
    timeline = [
        (g, action, phase)
        for g, (action, hold) in enumerate(env.route.genes)
        for phase in range(hold)
    ]
    skip = env.config.frame_skip
    screens, vectors, actions, waypoints = [], [], [], []
    info: dict = {}
    for start in range(0, len(timeline), skip):
        window = timeline[start : start + skip]
        segments: list[tuple[int, int, int, int]] = []  # action, frames, phase, gene
        for g, action, phase in window:
            if segments and segments[-1][3] == g:
                a, frames, first, _ = segments[-1]
                segments[-1] = (a, frames + 1, first, g)
            else:
                segments.append((action, 1, phase, g))
        label = Counter(a for _, a, _ in window).most_common(1)[0][0]
        screens.append(observation["screen"])
        vectors.append(observation["vector"])
        actions.append(label)
        waypoints.append(env.tracker.waypoint)  # last waypoint reached at this observation
        observation, _, terminated, truncated, info = env.step_segments(
            [(a, frames, first) for a, frames, first, _ in segments]
        )
        if terminated or truncated:
            break
    data = {"screen": np.stack(screens), "vector": np.stack(vectors)}
    return data, np.asarray(actions, np.int64), np.asarray(waypoints), info.get("route", {})
