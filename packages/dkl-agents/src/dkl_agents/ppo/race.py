"""Race of a PPO checkpoint: many runs from the level start, recorded for the movie tool.

Usage:
  uv run dkl-ppo-race configs/ppo/jj_route.yaml [--checkpoint ckpt_030000000.zip] [--runs 256]
  uv run dkl-ppo-race-movie <race experiment>      # the movie (dkl_movie.presets_ppo)

Every run starts at the level start with a random start delay (0 to start_delay_max frames,
seeds from the checkpoint step, so a race is reproducible) and a stochastic policy, as in the
eval. Writes data/runs/<experiment>_race_<steps>M/:
  replays/gen_0000_wNN.parquet   positions and sprites (movie tool, one group "generation 0")
  actions/gen_0000.parquet       per run: level frames (finishers only), bonus mask, letters, stop,
                                 target (100%: both rooms and KONG) -> colours and the camera
                                 target; seed and actions -> exact replays (dkl-ppo-race-scene)
  race.json                      summary
  scene/                         objects around the fastest run (skip: --no-scene)
"""

from __future__ import annotations

import argparse
import json
import shutil
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from dkl_core import paths

from .route import load_or_build, route_path
from .route_config import RoutePPOConfig
from .route_train import EVAL_WORKER_BASE, latest_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--checkpoint", help="file name in checkpoints/ (default: latest)")
    parser.add_argument("--runs", type=int, default=256)
    parser.add_argument("--envs", type=int, default=14)
    parser.add_argument("--record-every", type=int, default=2, help="frames between replay rows")
    parser.add_argument("--out", help="experiment id of the race (default: <id>_race_<steps>M)")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--level", help="level of a multi-level config, e.g. ff (default: first)")
    parser.add_argument(
        "--temperature", type=float, default=1.0, help="1: as the policy; 0.5: sharper (sharp.py)"
    )
    parser.add_argument(
        "--input-delay", action="store_true", help="keep the config's random late inputs"
    )
    parser.add_argument(
        "--no-scene",
        action="store_true",
        help="do not record the objects around the fastest run (the movie then has no enemies)",
    )
    args = parser.parse_args()

    import torch
    from stable_baselines3 import PPO

    from .route_env import make_route_env
    from .sharp import sharp_actions
    from .vec_env import LightSubprocVecEnv

    config = RoutePPOConfig.load(args.config, args.set)
    if args.level:
        tasks = {task.name: task for task in config.levels}
        if args.level not in tasks:
            raise SystemExit(f"no level {args.level} in {args.config}: {', '.join(tasks)}")
        config = config.for_level(tasks[args.level])
    if not args.input_delay:
        config = config.without_input_delay()
    folder = paths.run_dir(config.experiment_id)
    checkpoint = (
        folder / "checkpoints" / args.checkpoint if args.checkpoint else latest_checkpoint(folder)
    )
    if checkpoint is None or not checkpoint.exists():
        raise SystemExit(f"no checkpoint {checkpoint}")
    steps = int(checkpoint.stem.split("_")[-1])
    level_part = f"_{args.level}" if args.level else ""
    race_id = args.out or f"{config.experiment_id}{level_part}_race_{steps // 1_000_000}M"
    out = paths.run_dir(race_id)
    if (out / "replays").exists() and any((out / "replays").glob("*.parquet")):
        raise SystemExit(f"{out} already has replays; pick another --out")
    out.mkdir(parents=True, exist_ok=True)
    # The movie tool needs the main map and the bonus-room panels of other levels than level 1.
    level_file = paths.run_dir(config.route.archive_run) / "level.json"
    if level_file.exists():
        shutil.copy(level_file, out / "level.json")
    torch.set_num_threads(1)
    load_or_build(config)  # a run folder with only a checkpoint (transfer test) has no route yet

    route_file = str(route_path(config))
    envs = min(args.envs, args.runs)
    venv = LightSubprocVecEnv(
        [
            partial(make_route_env, EVAL_WORKER_BASE + i, config, route_file, True)
            for i in range(envs)
        ],
        start_method="spawn",
    )
    model = PPO.load(checkpoint, device=config.ppo.device)
    torch.manual_seed(steps)  # the policy samples its actions: the same checkpoint, the same race
    print(f"race: {args.runs} runs of {checkpoint.name} on {envs} workers -> {out}")

    seeds = np.random.SeedSequence([config.ppo.seed, steps, 7]).generate_state(args.runs).tolist()
    plans: list[list[dict]] = [[] for _ in range(envs)]
    for i in range(args.runs):
        plans[i % envs].append(
            {"episode_id": i, "generation": 0, "individual_id": i, "seed": int(seeds[i])}
        )
    for i, plan in enumerate(plans):
        venv.env_method("begin_eval", str(out), plan, args.record_every, indices=[i])
    remaining = [len(p) for p in plans]
    results: dict[int, dict] = {}
    # The actions of every recorded run: a run replays exactly from its seed and its actions
    # (dkl-ppo-race-scene records the objects around the fastest run for the movie).
    taken: list[list[int]] = [[] for _ in range(envs)]
    actions_of: dict[int, list[int]] = {}
    seed_of: dict[int, int] = {}
    printed = 0
    observation = venv.reset()
    while any(remaining):
        actions = sharp_actions(model, observation, args.temperature)
        observation, _, dones, infos = venv.step(actions)
        for i, done in enumerate(dones):
            taken[i].append(int(actions[i]))
            if done and infos[i].get("recorded") and remaining[i] > 0:
                context = infos[i]["episode_context"]
                results[context.individual_id] = infos[i]["route"]
                actions_of[context.individual_id] = taken[i]
                seed_of[context.individual_id] = int(context.seed)
                remaining[i] -= 1
            if done:
                taken[i] = []
        if len(results) // 32 > printed:
            printed = len(results) // 32
            print(f"  {len(results)}/{args.runs} runs done", flush=True)
    venv.env_method("end_eval")
    venv.close()

    rows = [
        {
            "generation": 0,
            "individual_id": i,
            "stop": r["stop"],
            # Level frames only for finishers: the movie colours by finish time, and a run that
            # stopped earlier has none (shown grey).
            "frames": r["level_frames"] if r["finished"] else None,
            "bonus_mask": r["bonus_mask"],
            "letters": r["letters"],
            "target": bool(r["target"]),
            "progress": r["progress"],
            "seed": seed_of[i],
            "actions": actions_of[i],
        }
        for i, r in sorted(results.items())
    ]
    (out / "actions").mkdir(exist_ok=True)
    pl.DataFrame(rows).write_parquet(out / "actions" / "gen_0000.parquet")
    target = [r for r in rows if r["target"]]
    complete = [r for r in results.values() if r["target"]]
    summary = {
        "config": str(args.config),
        "level": args.level,
        "record_every": args.record_every,
        "checkpoint": checkpoint.name,
        "temperature": args.temperature,
        "runs": len(rows),
        "finished": sum(r["stop"] == "S05" for r in rows),
        "target": len(target),
        "best_target_frames": min((r["frames"] for r in target), default=None),
        "mean_target_frames": float(np.mean([r["frames"] for r in target])) if target else None,
        "run_share": float(np.mean([r["run_share"] for r in complete])) if complete else None,
        "jump_share": float(np.mean([r["jump_share"] for r in complete])) if complete else None,
        "mean_progress": float(np.mean([r["progress"] for r in rows])),
    }
    (out / "race.json").write_text(json.dumps(summary, indent=1))
    print(f"\n{summary}")

    # The race movie shows the enemies, barrels and platforms around the fastest run.
    if not args.no_scene:
        from .race_scene import record_scene

        print(f"scene: {record_scene(race_id)}")


if __name__ == "__main__":
    main()
