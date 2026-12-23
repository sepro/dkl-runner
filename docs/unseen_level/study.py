# ruff: noqa: E501, SIM115
"""Blog: does training on more levels help on a level the agent never saw? (user, 23 Dec 2026)
Old checkpoints of every stage of the generalist and simple baselines on level 8 (and level 7), same rules as dkl-ppo-monitor
(no hints, hits allowed), temperature 0.5, 64 runs each. Rows -> docs/unseen_level/study_2026-12-23.jsonl (resumes)."""

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np

from dkl_agents.ppo import monitor as M
from dkl_agents.ppo.route_config import RoutePPOConfig

OUT = Path("docs/unseen_level/study_2026-12-23.jsonl")
G = Path("data/runs/ppo_multi_002/checkpoints")
S11 = Path("data/runs/ppo_route_jj_s11/checkpoints")
have = sorted(G.glob("ckpt_*.zip"), key=lambda p: int(p.stem[5:]))


def near(m):
    return min(have, key=lambda p: abs(int(p.stem[5:]) - m * 1e6))


# Level 1 only until 51.5 M; then the generalist: levels 1-3, level 4 from 228 M, level 5 instead of 4 from 287.5 M, level 6 from 345 M.
GRID = list(
    dict.fromkeys(
        near(m)
        for m in [*range(60, 290, 10), 285, *range(290, 345, 10), 343, *range(350, 383, 5), 382]
    )
)
STAGES = {
    "level 1 only": [
        S11 / f"ckpt_{s}.zip" for s in ("050500002", "051000012", "051250010", "051500008")
    ],
    "generalist": GRID,
}
L7 = {
    "name": "l7",
    "save_state": "l7_start_dk_partner",
    "main_map": 0x05,
    "start_x": 87.0,
    "start_y": 392.0,
    "end_x": 32.0 + float(sys.argv[1]),
}
LEVELS = {"l8": M.LEVELS["l8"], "l7": L7}


def main():
    import torch
    from stable_baselines3 import PPO

    from dkl_agents.ppo.vec_env import LightSubprocVecEnv

    torch.set_num_threads(2)
    base = RoutePPOConfig.load(Path("configs/ppo/multi.yaml"))
    done = (
        {(r["level"], r["who"], r["part"]) for r in map(json.loads, OUT.read_text().splitlines())}
        if OUT.exists()
        else set()
    )
    for name, level in LEVELS.items():
        cfg = M.level_config(base, level, 180)
        rf = Path(f"data/runs/unseen_dummy_{name}.pkl")
        M.dummy_route(level, level["start_y"]).save(rf)
        venv = LightSubprocVecEnv(
            [partial(M.make_env, 960 + i, cfg, str(rf), level["main_map"], 225) for i in range(4)],
            start_method="spawn",
        )
        jobs = [
            (who, i, p)
            for who, ps in STAGES.items()
            for i, p in enumerate(ps)
            if name == "l8" or i % 4 == 0
        ] + [
            (b, i, None)
            for b in ("only run right", "run right and jump", "random buttons")
            for i in range(2)
        ]
        for who, part, path in jobs:
            if (name, who, part) in done:
                continue
            policy = PPO.load(path, device="cpu").policy if path else None
            if policy:
                policy.set_training_mode(False)
                size = policy.observation_space["vector"].shape[0]
            torch.manual_seed(part)
            rng = np.random.default_rng(part)
            n = venv.action_space.n
            seeds = np.random.SeedSequence([8, part]).generate_state(64)
            for i in range(4):
                venv.env_method(
                    "set_plan",
                    [
                        {"episode_id": int(k), "individual_id": int(k), "seed": int(seeds[k])}
                        for k in range(i, 64, 4)
                    ],
                    indices=[i],
                )
            obs = venv.reset()
            left = [16] * 4
            runs = []
            t = np.zeros(4, int)
            held = np.zeros(4, int)
            while any(left):
                if policy:
                    with torch.no_grad():
                        o, _ = policy.obs_to_tensor(
                            {k: (v[:, :size] if k == "vector" else v) for k, v in obs.items()}
                        )
                        a = (
                            torch.distributions.Categorical(
                                logits=policy.get_distribution(o).distribution.logits / 0.5
                            )
                            .sample()
                            .numpy()
                        )
                elif who == "only run right":
                    a = np.full(4, 2)
                elif who == "run right and jump":
                    a = np.where((t % 16) < 10, 4, 2)  # B held; a jump about every second
                else:
                    held = np.where(t % 4 == 0, rng.integers(0, n, 4), held)
                    a = held
                obs, _, dones, infos = venv.step(a)
                t += 1
                for i, d in enumerate(dones):
                    if d:
                        if left[i] > 0 and infos[i].get("recorded"):
                            left[i] -= 1
                            runs.append(
                                (
                                    max(float(infos[i]["best_x"]) - level["start_x"], 0)
                                    / (level["end_x"] - level["start_x"]),
                                    bool(infos[i]["route"]["finished"]),
                                )
                            )
                        t[i] = 0
            row = dict(
                level=name,
                who=who,
                part=part,
                checkpoint=path.name if path else None,
                dist=[round(r[0], 4) for r in runs],
                finished=sum(r[1] for r in runs),
            )
            with OUT.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                name,
                who,
                part,
                "mean",
                round(100 * np.mean([r[0] for r in runs]), 1),
                "max",
                round(100 * max(r[0] for r in runs), 1),
                "finished",
                row["finished"],
                flush=True,
            )
        venv.close()


if __name__ == "__main__":
    main()
