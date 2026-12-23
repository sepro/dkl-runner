"""Full runs of a race as examples for the own-run store of a level.

Usage: uv run dkl-ppo-examples configs/ppo/l6_specialist_002.yaml --level l6 --race <race id>
writes data/runs/<race id>/examples.pkl.gz. A level names it with `examples: <race id>`.

Why (21 Dec 2026): level 6 joined the generalist without one full run of its own. Half of each
teacher batch then came from 31 finishes of about 44 steps that started near the exit, and the
cloning only had the Go-Explore route. The specialist's full runs cover the whole route.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import polars as pl

from dkl_core import paths

from .own_runs import save_runs
from .route import Route, load_or_build, route_path
from .route_config import RoutePPOConfig
from .route_env import RouteEnv


def examples_file(race: str) -> Path:
    return paths.run_dir(race) / "examples.pkl.gz"


def replay_full_runs(config: RoutePPOConfig, race: str, limit: int) -> list[dict[str, Any]]:
    """The race's fastest full runs, played again from their seeds and actions."""
    table = pl.read_parquet(paths.run_dir(race) / "actions" / "gen_0000.parquet")
    rows = table.filter(pl.col("target")).sort("frames").head(limit).to_dicts()
    env = RouteEnv(config.without_input_delay(), Route.load(route_path(config)), 95, True)
    env._record_runs = True  # an eval env (level starts, fixed seeds) that keeps its finishes
    episodes: list[dict[str, Any]] = []
    try:
        for row in rows:
            spec = {"episode_id": row["individual_id"], "individual_id": row["individual_id"]}
            env._plan = [spec | {"seed": row["seed"]}]
            env.reset()
            for action in row["actions"]:
                _, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
            episodes += env.pop_successes()
    finally:
        env.close()
    if len(episodes) != len(rows):
        raise RuntimeError(f"{race}: only {len(episodes)} of {len(rows)} full runs replayed")
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="the config whose rewards the runs get")
    parser.add_argument("--level", required=True)
    parser.add_argument("--race", required=True)
    parser.add_argument("--limit", type=int, default=45, help="the store holds about 42 runs")
    args = parser.parse_args()
    config = RoutePPOConfig.load(args.config)
    config = config.for_level(next(task for task in config.levels if task.name == args.level))
    load_or_build(config)
    episodes = replay_full_runs(config, args.race, args.limit)
    save_runs(examples_file(args.race), episodes)
    steps = sum(len(episode["actions"]) for episode in episodes)
    print(f"{len(episodes)} full runs, {steps} steps -> {examples_file(args.race)}")
