"""Unseen-level monitor: how far the policy gets on a level it never trains on, without hints.

Usage:
  uv run dkl-ppo-monitor configs/ppo/multi.yaml --watch          # test each new 1 M checkpoint
  uv run dkl-ppo-monitor configs/ppo/multi.yaml --checkpoint ckpt_249000012.zip

The level (level 5, Rope Ravine, map 0x0A, snow, runs right) is held out (SPEC.md 9.1, user,
13 Dec 2026).
Nothing in training reads the results: the monitor only writes to its own run folder,
data/runs/<experiment>_<name>_monitor/monitor.jsonl (one row per tested checkpoint).

The policy plays from the level start with the 14 hint inputs set to zero (SPEC.md 9.2: position,
level time, route points, progress, frames ahead), so it sees what it would see on an unseen
level. The level has no route; a one-waypoint dummy route only lets the environment start. The
waypoint stall stop needs a route, so a run here ends when its furthest x on the main map has not
grown for `stall_seconds`, when a life is lost, at the exit, or at the time limit. Hits, a switch
to Diddy (and back), bonus rooms, falls out of them and missed letters are allowed (user, 13 Dec
2026): the level only has to be finished. These rules are for unseen levels only; training,
its tests and races on the training levels keep the strict rules (RouteTracker).
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from dkl_core import paths

from .route import Route, Waypoint
from .route_config import LevelConfig, LevelTask, RoutePPOConfig, RouteSource
from .route_env import FINISHING, RouteEnv, RouteTracker
from .route_train import EVAL_WORKER_BASE

# Vector inputs that are hints (RouteObservation._vector): x, y, level time, 3 route points
# (dx, dy, same map), progress, frames ahead. The final agent plays without them (SPEC.md 9.2).
HINT_INDICES = np.array([0, 1, 18, *range(19, 28), 28, 29])

LEVEL_5 = {
    "name": "l5",
    "save_state": "l5_start_dk_partner",  # made 13 Dec 2026: level 4 route, then right on the map
    "main_map": 0x0A,
    "start_x": 79.0,  # px, world x at the level start
    "start_y": 272.0,
    "end_x": 32.0 + 5792.0,  # px: origin + width of map 0x0A (data/backgrounds/map_0a)
}
LEVEL_6 = {
    "name": "l6",
    "save_state": "l6_start_dk_partner",  # made 13 Dec 2026: level 4 route, then down on the map
    "main_map": 0x0D,
    "start_x": 119.0,
    "start_y": 300.0,
    "end_x": 32.0 + 4544.0,  # px: origin + width of map 0x0D (data/backgrounds/map_0d)
}
LEVEL_8 = {
    "name": "l8",
    "save_state": "l8_start_dk_partner",  # made 21 Dec 2026: level 7 route, then B on the map
    "main_map": 0x02,
    "start_x": 71.5,
    "start_y": 376.0,
    "end_x": 32.0 + 4864.0,  # px: origin + width of map 0x02 (data/backgrounds/map_02)
}
# Held-out levels (SPEC.md 9.1): never trained on, only monitored. Levels 5 and 6 became training
# levels in December 2026; level 8 (Congo Carnage) is the test level (user, 21 Dec 2026).
LEVELS = {level["name"]: level for level in (LEVEL_5, LEVEL_6, LEVEL_8)}


class LenientTracker(RouteTracker):
    """Only a lost life or the exit stops a run (the time limit and stall stops stay).

    Training stops at the first hit, Kong switch or room fall; on the monitor level the agent
    only has to reach the exit. A Kong switch or a lost partner becomes the new reference, so the
    same switch is not seen again on every frame.
    """

    def _stop(self, state: Any) -> str | None:
        if state.player_state == FINISHING:
            return "S05"
        if state.lives < self.lives:
            return "S04"
        self.kong, self.partner = state.kong, state.partner
        return None


class HintFreeEnv(RouteEnv):
    """RouteEnv for a level without a route: hints off, its own stall stop, furthest x."""

    def __init__(self, *args: Any, main_map: int, stall_steps: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The observation, reward and stop check all hold this tracker: swap its class in place
        # (same state, only the stop rule differs) rather than rebuilding RouteEnv.
        self.tracker.__class__ = LenientTracker
        self.main_map = main_map
        self.stall_steps = stall_steps
        self.best_x = 0.0
        self.since_best = 0

    def set_plan(self, plan: list[dict[str, Any]]) -> None:
        """Seeds per run (as in races), without recording replays."""
        self._plan = list(plan)

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        observation, info = super().reset(**kwargs)
        self.best_x = float(self.state.x) if self.state.map_id == self.main_map else 0.0
        self.since_best = 0
        return observation, info

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = super().step(action)
        if self.state.map_id == self.main_map and self.state.x > self.best_x + 1:
            self.best_x, self.since_best = float(self.state.x), 0
        else:
            self.since_best += 1
        if not (terminated or truncated) and self.since_best >= self.stall_steps:
            truncated = True
            self.tracker.stop = "X01"  # no new furthest x for stall_seconds
            info["route"] = self.tracker.summary(self.state)
            info["recorded"] = self._recording
        if terminated or truncated:
            info["best_x"] = self.best_x
        return observation, reward, terminated, truncated, info

    def _observation(self) -> Any:
        observation = super()._observation()
        observation["vector"] = blank_hints(observation["vector"])
        return observation


def blank_hints(vector: np.ndarray) -> np.ndarray:
    vector = vector.copy()
    vector[HINT_INDICES] = 0.0
    return vector


def level_config(base: RoutePPOConfig, level: dict[str, Any], max_seconds: int) -> RoutePPOConfig:
    task = LevelTask(
        name=level["name"],
        envs=1,
        speed=False,
        level=LevelConfig(
            save_state=level["save_state"],
            main_map=level["main_map"],
            bonus_maps={},
            fall_fails_room=False,
            room_fall_ends_run=False,
        ),
        route=RouteSource(archive_run="none", max_archive_starts=0),
    )
    config = base.for_level(task).without_input_delay()
    steps = max_seconds * 60 // config.env.frame_skip
    env = config.env.model_copy(update={"no_progress_frames": 1 << 30, "max_steps": steps})
    return config.model_copy(update={"env": env})


def dummy_route(level: dict[str, Any], start_y: float) -> Route:
    """One waypoint at the start: the environment needs a route, the policy never sees it."""
    waypoint = Waypoint(
        map_id=level["main_map"],
        column=int(level["start_x"]) // 32,
        row=int(start_y) // 32,
        bonus_mask=0,
        letters=0,
        climbing=0,
        frames=0,
        state=b"",
    )
    return Route(
        source_run="none",
        category=0,
        frames=0,
        genes=[],
        bonus_maps={},
        target_mask=0,
        target_letters=0,
        cell_width=32,
        cell_height=32,
        waypoints=[waypoint],
    )


def make_env(rank: int, config: RoutePPOConfig, route_file: str, main_map: int, stall_steps: int):
    env = HintFreeEnv(
        config,
        Route.load(Path(route_file)),
        worker_id=rank,
        eval_mode=True,
        main_map=main_map,
        stall_steps=stall_steps,
    )
    env.reset(seed=config.ppo.seed + rank + 1000)
    return env


def test_checkpoint(
    checkpoint: Path,
    level: dict[str, Any],
    config: RoutePPOConfig,
    route_file: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    import torch
    from stable_baselines3 import PPO

    from .sharp import sharp_actions
    from .vec_env import LightSubprocVecEnv

    steps = int(checkpoint.stem.split("_")[-1])
    stall_steps = args.stall_seconds * 60 // config.env.frame_skip
    envs = min(args.envs, args.runs)
    venv = LightSubprocVecEnv(
        [
            partial(
                make_env,
                EVAL_WORKER_BASE + 50 + i,
                config,
                str(route_file),
                level["main_map"],
                stall_steps,
            )  # fmt: skip
            for i in range(envs)
        ],
        start_method="spawn",
    )
    try:
        model = PPO.load(checkpoint, device="cpu")
        torch.manual_seed(steps)
        seeds = np.random.SeedSequence([config.ppo.seed, steps, 5]).generate_state(args.runs)
        plans: list[list[dict[str, Any]]] = [[] for _ in range(envs)]
        for i in range(args.runs):
            plans[i % envs].append({"episode_id": i, "individual_id": i, "seed": int(seeds[i])})
        for i, plan in enumerate(plans):
            venv.env_method("set_plan", plan, indices=[i])
        remaining = [len(p) for p in plans]
        runs: list[dict[str, Any]] = []
        observation = venv.reset()  # the first reset of each worker pops its first planned seed
        while any(remaining):
            actions = sharp_actions(model, observation, args.temperature)
            observation, _, dones, infos = venv.step(actions)
            for i, done in enumerate(dones):
                if done and remaining[i] > 0 and infos[i].get("recorded"):
                    summary = infos[i]["route"]
                    runs.append(
                        {
                            "best_x": float(infos[i]["best_x"]),
                            "stop": summary["stop"],
                            "finished": bool(summary["finished"]),
                            "seconds": summary["level_frames"] / 60,
                        }
                    )
                    remaining[i] -= 1
    finally:
        venv.close()

    span = level["end_x"] - level["start_x"]
    distance = np.array([max(r["best_x"] - level["start_x"], 0.0) for r in runs])
    stops: dict[str, int] = {}
    for r in runs:
        stops[r["stop"]] = stops.get(r["stop"], 0) + 1
    return {
        "step": steps,
        "level": level["name"],
        "temperature": args.temperature,
        "runs": len(runs),
        "mean_px": round(float(distance.mean()), 1),
        "max_px": round(float(distance.max()), 1),
        "mean_pct": round(100 * float(distance.mean()) / span, 2),
        "max_pct": round(100 * float(distance.max()) / span, 2),
        "finished": sum(r["finished"] for r in runs),
        "mean_seconds": round(float(np.mean([r["seconds"] for r in runs])), 1),
        "stops": stops,
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path, help="the training config (its checkpoints)")
    parser.add_argument("--checkpoint", help="test one file in checkpoints/ and stop")
    parser.add_argument("--watch", action="store_true", help="test each new checkpoint")
    parser.add_argument("--every", type=int, default=1_000_000, help="steps between tests")
    parser.add_argument("--since", type=int, default=0, help="first step to test in --watch")
    parser.add_argument("--runs", type=int, default=32)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0, help="as in dkl-ppo-race")
    parser.add_argument("--max-seconds", type=int, default=180, help="time limit per run")
    parser.add_argument("--stall-seconds", type=int, default=15, help="no new furthest x")
    parser.add_argument(
        "--level",
        default="l5",
        help="held-out level(s), comma-separated. --watch tests one level per checkpoint, in turn "
        "(l5,l6: l5 at even millions, l6 at odd ones), so each is tested every len x --every",
    )
    args = parser.parse_args()

    import torch

    torch.set_num_threads(1)
    base = RoutePPOConfig.load(args.config)
    folder = paths.run_dir(base.experiment_id)
    names = args.level.split(",")
    unknown = [n for n in names if n not in LEVELS]
    if unknown:
        raise SystemExit(f"unknown level {unknown}: {', '.join(LEVELS)}")

    def out_dir(name: str) -> Path:
        out = paths.run_dir(f"{base.experiment_id}_{name}_monitor")
        out.mkdir(parents=True, exist_ok=True)
        route_file = out / "route_dummy.pkl"
        if not route_file.exists():
            dummy_route(LEVELS[name], start_y=LEVELS[name]["start_y"]).save(route_file)
        return out

    def tested(name: str) -> set[int]:
        results_file = out_dir(name) / "monitor.jsonl"
        if not results_file.exists():
            return set()
        return {json.loads(line)["step"] for line in results_file.read_text().splitlines() if line}

    def record(checkpoint: Path, name: str) -> None:
        level = LEVELS[name]
        out = out_dir(name)
        config = level_config(base, level, args.max_seconds)
        row = test_checkpoint(checkpoint, level, config, out / "route_dummy.pkl", args)
        with (out / "monitor.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"{name} {row['step']:,}: {row['runs']} runs, distance mean {row['mean_pct']}% "
            f"max {row['max_pct']}%, finished {row['finished']}, stops {row['stops']}",
            flush=True,
        )

    if args.checkpoint:
        for name in names:
            record(folder / "checkpoints" / args.checkpoint, name)
        return
    if not args.watch:
        raise SystemExit("give --checkpoint or --watch")
    while True:
        due: list[tuple[Path, str]] = []
        for checkpoint in sorted((folder / "checkpoints").glob("ckpt_*.zip")):
            step = int(checkpoint.stem.split("_")[-1])
            # Checkpoints are 500 k apart with a small offset (e.g. 249000012): test the ones
            # just after each multiple of `every`, one level per multiple, in turn.
            if step < args.since or step % args.every >= 1000:
                continue
            name = names[(step // args.every) % len(names)]
            if step not in tested(name):
                due.append((checkpoint, name))
        for checkpoint, name in due[-1:]:  # only the newest: the monitor never falls behind
            record(checkpoint, name)
        time.sleep(60)


if __name__ == "__main__":
    main()
