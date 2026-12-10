"""Train and evaluate PPO (spec Phase 3, Sections 8.3 and 8.4).

Usage:
  uv run dkl-train-ppo configs/ppo/jungle_jaunt.yaml [--set ppo.total_steps=200000]

Writes to data/runs/<experiment_id>/:
  checkpoints/ckpt_XXXXXXXXX.zip   every checkpoint_interval steps
  tensorboard/                     SB3 training curves (uv run tensorboard --logdir data/runs)
  replays/ckpt_XXXXXXXXX_w99.parquet, episodes.parquet  evaluation batches (with sprites)
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import yaml
from pydantic import Field

from dkl_core.config import StrictModel
from dkl_core.env import DKLEnv, EnvConfig, EpisodeContext, MaxXProgress
from dkl_core.observers import EpisodeLog, ReplayRecorder
from dkl_core.runs import finish_run, start_run

EVAL_WORKER_ID = 99


class PPOSettings(StrictModel):
    n_envs: int = Field(default=12, ge=1)  # Ryzen CPU default; 14 with the GPU policy
    total_steps: int = 20_000_000
    checkpoint_interval: int = 250_000
    eval_stochastic: int = 32
    eval_deterministic: int = 1
    learning_rate: float = 2.5e-4
    n_steps: int = 128
    batch_size: int = 256
    n_epochs: int = 4
    gamma: float = 0.99
    ent_coef: float = 0.01
    clip_range: float = 0.1
    # Brake (SB3 target_kl): an update round stops early when the policy has moved more than
    # 1.5 x target_kl (approx KL) from the policy that played the rollout. None: no brake.
    target_kl: float | None = Field(default=None, gt=0)
    device: str = "auto"
    seed: int = 0


class PPOConfig(StrictModel):
    experiment_id: str
    env: EnvConfig = EnvConfig(start_delay_max=30)
    ppo: PPOSettings = PPOSettings()

    @classmethod
    def load(cls, path: Path, overrides: list[str] | None = None) -> PPOConfig:
        data = yaml.safe_load(path.read_text()) or {}
        for override in overrides or []:
            key, _, raw = override.partition("=")
            target = data
            *parents, leaf = key.split(".")
            for part in parents:
                target = target.setdefault(part, {})
            target[leaf] = yaml.safe_load(raw)
        return cls.model_validate(data)


def make_train_env(rank: int, config: PPOConfig):
    from dkl_agents.ppo.observations import StackedPixels

    env = DKLEnv(
        config.env,
        observation=StackedPixels(),
        reward=MaxXProgress(),
        experiment_id=config.experiment_id,
        worker_id=rank,
    )
    env.reset(seed=config.ppo.seed + rank)
    return env


def evaluate(model, config: PPOConfig, folder: Path, checkpoint: int) -> list:
    """Evaluation batch: stochastic runs plus one deterministic run, all recorded."""
    from dkl_agents.ppo.observations import StackedPixels

    recorder = ReplayRecorder(
        folder, record_every=4, capture_sprites=True, worker_id=EVAL_WORKER_ID
    )
    log = EpisodeLog(folder)
    env = DKLEnv(
        config.env,
        observation=StackedPixels(),
        observers=[recorder, log],
        experiment_id=config.experiment_id,
        worker_id=EVAL_WORKER_ID,
    )
    results = []
    total = config.ppo.eval_stochastic + config.ppo.eval_deterministic
    for i in range(total):
        deterministic = i >= config.ppo.eval_stochastic
        context = EpisodeContext(
            config.experiment_id,
            episode_id=checkpoint * 100 + i,
            checkpoint=checkpoint,
            individual_id=int(deterministic),
        )
        observation, _ = env.reset(seed=10_000 + i, options={"context": context})
        while True:
            action, _ = model.predict(observation, deterministic=deterministic)
            observation, _, terminated, truncated, info = env.step(int(action))
            if terminated or truncated:
                results.append(env.result(info["stop"]))
                break
    env.close_observers()
    EpisodeLog.merge([log.close()])
    env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv

    config = PPOConfig.load(args.config, args.set)
    folder = start_run(config)
    torch.set_num_threads(1)  # one thread per worker (setup.md, Section 3.0)
    settings = config.ppo
    venv = SubprocVecEnv(
        [partial(make_train_env, rank, config) for rank in range(settings.n_envs)],
        start_method="spawn",
    )
    model = PPO(
        "CnnPolicy",
        venv,
        learning_rate=settings.learning_rate,
        n_steps=settings.n_steps,
        batch_size=settings.batch_size,
        n_epochs=settings.n_epochs,
        gamma=settings.gamma,
        ent_coef=settings.ent_coef,
        clip_range=settings.clip_range,
        device=settings.device,
        seed=settings.seed,
        tensorboard_log=str(folder / "tensorboard"),
        verbose=0,
    )

    class Checkpoints(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.next_checkpoint = settings.checkpoint_interval

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_checkpoint:
                step = self.num_timesteps
                model.save(folder / "checkpoints" / f"ckpt_{step:09d}.zip")
                results = evaluate(model, config, folder, step)
                finished = sum(r.success for r in results)
                best = max(r.max_x for r in results)
                print(
                    f"step {step:>10,}  eval: best max_x {best:6.0f}  finished {finished}/"
                    f"{len(results)}",
                    flush=True,
                )
                self.logger.record("eval/best_max_x", best)
                self.logger.record("eval/success_rate", finished / len(results))
                self.next_checkpoint += settings.checkpoint_interval
            return True

    model.learn(total_timesteps=settings.total_steps, callback=Checkpoints())
    venv.close()
    finish_run(folder)


if __name__ == "__main__":
    main()
