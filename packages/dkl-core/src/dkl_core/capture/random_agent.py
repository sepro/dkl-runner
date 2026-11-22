"""Mode A test: a random agent through the public framework interface only.

Usage: uv run dkl-random-agent configs/capture/random_agent.yaml [--episodes 28]

Checks that the worker pool, the observers (background capture, replay recorder,
episode log) and the run folder work together (Phase 2 completion criterion 5).
"""

from __future__ import annotations

import argparse
import random
from functools import partial
from pathlib import Path

from dkl_core.env import DKLEnv, EpisodeContext, Job, RunConfig, WorkerPool
from dkl_core.observers import BackgroundCapture, EpisodeLog, ReplayRecorder
from dkl_core.runs import finish_run, start_run


def make_env(worker_id: int, config: RunConfig, run_folder: Path) -> DKLEnv:
    observers = [
        EpisodeLog(run_folder),
        ReplayRecorder(run_folder, record_every=config.recorder.record_every, worker_id=worker_id),
    ]
    if config.capture.enabled:
        observers.append(
            BackgroundCapture(
                capture_every=config.capture.capture_every,
                mode="A",
                run_id=f"{config.experiment_id}-w{worker_id}",
            )
        )
    return DKLEnv(
        config.env, observers=observers, experiment_id=config.experiment_id, worker_id=worker_id
    )


def random_genes(rng: random.Random, length: int) -> list[tuple[int, int]]:
    # Biased to the right so random runs actually travel through the level.
    actions = [1, 1, 2, 3, 3, 4, 0, 5, 6]
    return [(rng.choice(actions), rng.randint(2, 16)) for _ in range(length)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--episodes", type=int, default=28)
    parser.add_argument(
        "--set", action="append", default=[], help="override, e.g. parallel.workers=4"
    )
    args = parser.parse_args()

    config = RunConfig.load(args.config, args.set)
    run_folder = start_run(config)
    rng = random.Random(0)
    jobs = [
        Job(
            EpisodeContext(experiment_id=config.experiment_id, episode_id=i, individual_id=i),
            genes=random_genes(rng, 400),
        )
        for i in range(args.episodes)
    ]
    with WorkerPool(
        partial(make_env, config=config, run_folder=run_folder), config.parallel.workers
    ) as pool:
        results = pool.run(jobs)
    finish_run(run_folder)
    stops: dict[str | None, int] = {}
    for result in results:
        stops[result.stop] = stops.get(result.stop, 0) + 1
    best = max(r.max_x for r in results)
    print(f"{len(results)} episodes, best max_x {best:.0f}, stops {stops} -> {run_folder}")


if __name__ == "__main__":
    main()
