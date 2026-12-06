"""Train PPO on a reference route (Phase 5, Track B, as chosen in the PPO plan).

Usage:
  uv run dkl-train-ppo-route configs/ppo/jj_route.yaml [--set ppo.total_steps=1000000]
  uv run tensorboard --logdir data/runs --port 6006 --bind_all     # live charts

The run resumes from its latest checkpoint (curriculum frontier included); --fresh starts over.

Steps:
  1. Reference route from the Go-Explore archive -> route.pkl (waypoints, start states).
  2. Behaviour cloning warm start on the route (first start only).
  3. PPO with starts from the level start, the reverse curriculum and archive states.
     The frontier moves back when frontier starts reach the target often enough.
  4. Every eval.interval steps: checkpoint, then runs from the level start (recorded).

Writes to data/runs/<experiment_id>/:
  route.pkl, checkpoints/ckpt_XXXXXXXXX.zip, train_state.json, eval.jsonl
  tensorboard/ (all charts), progress.csv
  replays/ckpt_XXXXXXXXX_wNN.parquet, episodes.parquet   evaluation runs for the movie tool
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from dkl_core.observers import EpisodeLog
from dkl_core.runs import finish_run, start_run

from .hard_spots import HazardMap
from .own_runs import OwnRunBuffer
from .route import load_or_build, route_path
from .route_config import RoutePPOConfig

EVAL_WORKER_BASE = 90


class Curriculum:
    """Reverse curriculum over the route's waypoints (frontier moves from the end to 0)."""

    def __init__(self, config: RoutePPOConfig, waypoints: int, frontier: int | None = None):
        self.settings = config.curriculum
        self.frontier = max(waypoints - 1 - self.settings.span, 0) if frontier is None else frontier
        self.results: deque[bool] = deque(maxlen=self.settings.window)

    @property
    def done(self) -> bool:
        full = len(self.results) == self.results.maxlen
        return self.frontier == 0 and full and self.rate() >= self.settings.threshold

    def rate(self) -> float:
        return sum(self.results) / len(self.results) if self.results else 0.0

    def add(self, summary: dict[str, Any]) -> bool:
        """Count a curriculum episode; True when the frontier moved."""
        if summary["start_mode"] != "curriculum":
            return False
        if not self.frontier <= summary["start_waypoint"] <= self.frontier + self.settings.span:
            return False  # drawn before the last move
        reach = self.settings.success_waypoints
        success = bool(summary["target"]) or (
            reach is not None and summary["waypoint"] >= summary["start_waypoint"] + reach
        )
        self.results.append(success)
        full = len(self.results) == self.results.maxlen
        if full and self.rate() >= self.settings.threshold and self.frontier > 0:
            self.frontier = max(self.frontier - self.settings.step, 0)
            self.results.clear()
            return True
        return False


class EpisodeStats:
    """Episode summaries since the last TensorBoard write."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(self, logger) -> None:
        if not self.rows:
            return
        rows, self.rows = self.rows, []
        logger.record("episodes/count", len(rows))
        logger.record("episodes/target_rate", np.mean([r["target"] for r in rows]))
        logger.record("episodes/finish_rate", np.mean([r["finished"] for r in rows]))
        logger.record("episodes/damage_rate", np.mean([r["stop"] in DAMAGE for r in rows]))
        logger.record("episodes/stall_rate", np.mean([r["stop"] == "S06" for r in rows]))
        logger.record(
            "episodes/waypoints_gained",
            np.mean([r["waypoint"] - r["start_waypoint"] for r in rows]),
        )
        for mode in ("level", "curriculum", "archive", "hard_spot", "own_hard_spot"):
            subset = [r for r in rows if r["start_mode"] == mode]
            if subset:
                logger.record(f"starts_{mode}/progress", np.mean([r["progress"] for r in subset]))
                logger.record(f"starts_{mode}/target_rate", np.mean([r["target"] for r in subset]))
        level = [r for r in rows if r["start_mode"] == "level" and r["target"]]
        if level:
            logger.record("starts_level/best_frames", min(r["level_frames"] for r in level))
            logger.record(
                "starts_level/mean_frames", float(np.mean([r["level_frames"] for r in level]))
            )


DAMAGE = {"S01", "S02", "S03", "S04", "S08", "S13"}


def eval_plan(config: RoutePPOConfig, checkpoint: int, count: int, deterministic: bool, envs: int):
    """Episode specs, dealt round-robin to the eval workers.

    Seeds come from (checkpoint, run): every eval gets new start delays, and the same checkpoint
    always gets the same ones (determinism rule). With fixed seeds 10000 + i, one small policy
    change made many of the same 32 runs fail at one spot (ppo_route_jj_002, 25.75 to 26.25 M).
    """
    plans: list[list[dict[str, Any]]] = [[] for _ in range(envs)]
    seeds = np.random.SeedSequence([config.ppo.seed, checkpoint, int(deterministic)])
    run_seeds = seeds.generate_state(count).tolist()
    for i in range(count):
        plans[i % envs].append(
            {
                "episode_id": checkpoint // 1000 * 100 + i + (50 if deterministic else 0),
                "checkpoint": checkpoint,
                "individual_id": int(deterministic),
                "seed": int(run_seeds[i]),
            }
        )
    return plans


def evaluate(model, venv, config: RoutePPOConfig, folder: Path, checkpoint: int) -> dict:
    """Runs from the level start with random start delays, recorded for the movie tool."""
    results: list[dict[str, Any]] = []
    parts: list[Any] = []
    envs = venv.num_envs
    for count, deterministic in (
        (config.eval.stochastic, False),
        (config.eval.deterministic, True),
    ):
        if count <= 0:
            continue
        plans = eval_plan(config, checkpoint, count, deterministic, envs)
        for i, plan in enumerate(plans):
            venv.env_method("begin_eval", str(folder), plan, indices=[i])
        remaining = [len(p) for p in plans]
        observation = venv.reset()
        while any(remaining):
            actions, _ = model.predict(observation, deterministic=deterministic)
            observation, _, dones, infos = venv.step(actions)
            for i, done in enumerate(dones):
                if done and infos[i].get("recorded") and remaining[i] > 0:
                    results.append(infos[i]["route"] | {"deterministic": deterministic})
                    remaining[i] -= 1
        for worker_parts in venv.env_method("end_eval"):
            parts += [part for name, part in worker_parts if name == "EpisodeLog"]
    EpisodeLog.merge(parts)
    return summarize_eval(results)


def summarize_eval(results: list[dict[str, Any]]) -> dict[str, Any]:
    stochastic = [r for r in results if not r["deterministic"]] or results
    deterministic = [r for r in results if r["deterministic"]]
    target = [r["level_frames"] for r in results if r["target"]]
    finished = [r["level_frames"] for r in results if r["finished"]]
    summary: dict[str, Any] = {
        "runs": len(results),
        "target_rate": float(np.mean([r["target"] for r in stochastic])),
        "finish_rate": float(np.mean([r["finished"] for r in stochastic])),
        "progress_mean": float(np.mean([r["progress"] for r in stochastic])),
        "progress_max": float(max(r["progress"] for r in results)),
        "best_target_frames": min(target) if target else None,
        # Speed stage: the typical 100% time, not only the best one.
        "mean_target_frames": float(np.mean(target)) if target else None,
        "median_target_frames": float(np.median(target)) if target else None,
        "best_finish_frames": min(finished) if finished else None,
    }
    for bit in range(3):
        summary[f"room{bit}_rate"] = float(
            np.mean([r["bonus_mask"] >> bit & 1 for r in stochastic])
        )
    for i, letter in enumerate("KONG"):
        summary[f"letter_{letter}_rate"] = float(
            np.mean([r["letters"] >> (3 - i) & 1 for r in stochastic])
        )
    # Success per route segment: share of runs that got past each tenth of the route.
    for tenth in range(1, 11):
        summary[f"segment_{tenth * 10:03d}"] = float(
            np.mean([r["progress"] >= tenth / 10 for r in stochastic])
        )
    if deterministic:
        summary["det_progress"] = deterministic[0]["progress"]
        summary["det_frames"] = deterministic[0]["level_frames"]
        summary["det_target"] = bool(deterministic[0]["target"])
    return summary


def demo_data(
    config: RoutePPOConfig, route_file: Path
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The reference route's (observation, action, waypoint) samples; must reach the target."""
    from .imitation import demo_dataset
    from .route import Route
    from .route_env import RouteEnv

    env = RouteEnv(config, Route.load(route_file), worker_id=EVAL_WORKER_BASE - 1)
    data, actions, waypoints, end = demo_dataset(env)
    env.close()
    if not end.get("target"):
        raise SystemExit(f"the route replay in the PPO env did not reach the target: {end}")
    print(f"BC: {len(actions)} samples from the reference route ({end['level_frames']} frames)")
    return data, actions, waypoints


class InterleavedBC:
    """A few cloning minibatches before each PPO update (BCSettings.interleave_*)."""

    def __init__(
        self,
        model,
        config: RoutePPOConfig,
        data: dict,
        actions: np.ndarray,
        waypoints: np.ndarray,
        hazard: HazardMap,
        own: OwnRunBuffer | None = None,
    ) -> None:
        import torch

        self.model = model
        self.settings = config.bc
        self.own = own if config.own_runs.clone else None
        self.own_share = config.own_runs.own_share
        self.rng = np.random.default_rng(config.ppo.seed + 2)
        self.observations, _ = model.policy.obs_to_tensor(data)
        self.targets = torch.as_tensor(actions, device=model.policy.device)
        self.waypoints = waypoints
        self.hazard = hazard
        self.generator = torch.Generator().manual_seed(config.ppo.seed + 1)

    def sample_weights(self, waypoints: np.ndarray | None = None) -> np.ndarray:
        waypoints = self.waypoints if waypoints is None else waypoints
        if self.settings.interleave_mode == "all":
            return np.ones(len(waypoints))
        return self.hazard.sample_weights(waypoints)

    def weight(self, steps: int) -> float:
        s = self.settings
        return max(0.0, s.interleave_weight * (1 - steps / s.interleave_until))

    def step(self, steps: int, logger) -> None:
        import torch

        weight = self.weight(steps)
        samples = self.sample_weights()
        logger.record("bc/cloned_share", float((samples > 0).mean()))
        own_weights = None
        if self.own is not None and len(self.own):
            own_weights = self.sample_weights(self.own.column("waypoints").astype(int))
            if own_weights.sum() <= 0:
                own_weights = None
        if self.settings.interleave_batches <= 0 or weight <= 0:
            return
        if samples.sum() <= 0 and own_weights is None:
            return
        size = self.settings.batch_size
        # Share of each batch from the own finishes (all of it if the demo has no weighted sample).
        n_own = (
            0
            if own_weights is None
            else size
            if samples.sum() <= 0
            else round(size * self.own_share)
        )
        n_demo = size - n_own
        probabilities = (
            torch.as_tensor(samples / samples.sum(), dtype=torch.float32) if n_demo else None
        )
        policy = self.model.policy
        policy.set_training_mode(True)
        losses = []
        for _ in range(self.settings.interleave_batches):
            parts_obs, parts_targets = [], []
            if n_demo:
                assert probabilities is not None
                # Drawn in proportion to the sample weights: the harder the spot, the more cloning.
                batch = torch.multinomial(
                    probabilities, n_demo, replacement=True, generator=self.generator
                ).to(policy.device)
                parts_obs.append({key: value[batch] for key, value in self.observations.items()})
                parts_targets.append(self.targets[batch])
            if n_own:
                assert self.own is not None and own_weights is not None
                rows = self.rng.choice(len(own_weights), n_own, p=own_weights / own_weights.sum())
                own_obs, own_actions, _ = self.own.batch(rows)
                tensor_obs, _ = policy.obs_to_tensor(own_obs)
                parts_obs.append(tensor_obs)
                parts_targets.append(torch.as_tensor(own_actions, device=policy.device))
            obs = {key: torch.cat([part[key] for part in parts_obs]) for key in parts_obs[0]}
            targets = torch.cat(parts_targets)
            loss = -policy.get_distribution(obs).log_prob(targets).mean()
            policy.optimizer.zero_grad()
            (weight * loss).backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), self.model.max_grad_norm)
            policy.optimizer.step()
            losses.append(loss.item())
        logger.record("bc/interleave_loss", float(np.mean(losses)))
        logger.record("bc/interleave_weight", weight)
        logger.record("bc/own_share_drawn", n_own / size)


class SelfImitation:
    """Self-imitation learning (Oh et al. 2018) on the own 100% finishes (SILSettings)."""

    def __init__(self, model, config: RoutePPOConfig, own: OwnRunBuffer) -> None:
        self.model = model
        self.settings = config.sil
        self.own = own
        self.rng = np.random.default_rng(config.ppo.seed + 3)

    def step(self, logger) -> None:
        import torch

        s = self.settings
        if len(self.own) < s.batch_size:
            return
        policy = self.model.policy
        policy.set_training_mode(True)
        losses, positive, advantages = [], [], []
        for _ in range(s.batches):
            rows = self.rng.choice(len(self.own), s.batch_size, replace=False)
            observations, actions, returns = self.own.batch(rows)
            obs, _ = policy.obs_to_tensor(observations)
            action_t = torch.as_tensor(actions, device=policy.device)
            return_t = torch.as_tensor(returns, device=policy.device)
            values, log_prob, _ = policy.evaluate_actions(obs, action_t)
            # Only where the episode did better than the critic expected (clipped advantage).
            advantage = (return_t - values.flatten()).clamp(min=0)
            policy_loss = -(log_prob * advantage.detach()).mean()
            value_loss = 0.5 * (advantage**2).mean()
            loss = s.weight * (policy_loss + s.value_weight * value_loss)
            policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), self.model.max_grad_norm)
            policy.optimizer.step()
            losses.append(loss.item())
            positive.append(float((advantage > 0).float().mean()))
            advantages.append(float(advantage.mean()))
        logger.record("sil/loss", float(np.mean(losses)))
        logger.record("sil/positive_share", float(np.mean(positive)))
        logger.record("sil/advantage_mean", float(np.mean(advantages)))


def pretrain_bc(model, config: RoutePPOConfig, data: dict, actions: np.ndarray, logger) -> None:
    """Cross-entropy on the reference route's (observation, action) pairs."""
    import torch

    policy = model.policy
    policy.set_training_mode(True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.bc.learning_rate)
    observations, _ = policy.obs_to_tensor(data)
    targets = torch.as_tensor(actions, device=policy.device)
    generator = torch.Generator().manual_seed(config.ppo.seed)
    losses: list[float] = []
    correct = 0
    for epoch in range(config.bc.epochs):
        order = torch.randperm(len(targets), generator=generator)
        losses, correct = [], 0
        for begin in range(0, len(order), config.bc.batch_size):
            batch = order[begin : begin + config.bc.batch_size].to(policy.device)
            obs = {key: value[batch] for key, value in observations.items()}
            distribution = policy.get_distribution(obs)
            loss = -distribution.log_prob(targets[batch]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            predicted = distribution.distribution.probs.argmax(dim=1)
            correct += int((predicted == targets[batch]).sum())
        logger.record("bc/loss", float(np.mean(losses)))
        logger.record("bc/accuracy", correct / len(targets))
        logger.dump(step=epoch)
    print(f"BC: final loss {np.mean(losses):.3f}, accuracy {correct / len(targets):.2f}")


def format_spots(waypoints: np.ndarray) -> str:
    """Waypoint indices as ranges, e.g. "105-109, 131"."""
    ranges: list[list[int]] = []
    for w in map(int, waypoints):
        if ranges and w == ranges[-1][1] + 1:
            ranges[-1][1] = w
        else:
            ranges.append([w, w])
    return ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges)


def latest_checkpoint(folder: Path) -> Path | None:
    checkpoints = sorted((folder / "checkpoints").glob("ckpt_*.zip"))
    return checkpoints[-1] if checkpoints else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    args = parser.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    from .extractor import RouteExtractor
    from .route_env import make_route_env

    config = RoutePPOConfig.load(args.config, args.set)
    folder = start_run(config)
    route = load_or_build(config)
    route_file = route_path(config)
    n_waypoints = len(route.waypoints)
    del route  # the workers load their own copy
    torch.set_num_threads(1)
    settings = config.ppo

    state_file = folder / "train_state.json"
    checkpoint = None if args.fresh else latest_checkpoint(folder)
    saved = json.loads(state_file.read_text()) if checkpoint and state_file.exists() else {}
    curriculum = Curriculum(config, n_waypoints, saved.get("frontier"))

    # VecMonitor: SB3's own episode reward and length charts (rollout/ep_rew_mean).
    venv = VecMonitor(
        SubprocVecEnv(
            [partial(make_route_env, r, config, str(route_file)) for r in range(settings.n_envs)],
            start_method="spawn",
        )
    )
    venv.env_method("set_frontier", curriculum.frontier, saved.get("curriculum_done", False))
    eval_venv = SubprocVecEnv(
        [
            partial(make_route_env, EVAL_WORKER_BASE + i, config, str(route_file), True)
            for i in range(config.eval.envs)
        ],
        start_method="spawn",
    )
    # SB3 opens progress.csv for writing: keep the file of the previous session on a resume.
    csv_file = folder / "tensorboard" / "progress.csv"
    if csv_file.exists() and csv_file.stat().st_size > 0:
        csv_file.rename(csv_file.with_name(f"progress_{int(time.time())}.csv"))
    logger = configure(str(folder / "tensorboard"), ["csv", "tensorboard"])

    if checkpoint is not None:
        model = PPO.load(checkpoint, env=venv, device=settings.device)
        print(f"resumed from {checkpoint.name}, frontier {curriculum.frontier}/{n_waypoints}")
    else:
        model = PPO(
            "MultiInputPolicy",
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
            policy_kwargs={
                "features_extractor_class": RouteExtractor,
                "features_extractor_kwargs": {
                    "cnn_features": config.network.cnn_features,
                    "vector_features": config.network.vector_features,
                },
                "net_arch": {
                    "pi": config.network.policy_layers,
                    "vf": config.network.value_layers,
                },
            },
            verbose=0,
        )
    model.set_logger(logger)
    print(f"device {model.device}, {settings.n_envs} envs, {n_waypoints} waypoints")
    bc = config.bc
    hazard = HazardMap(
        n_waypoints, bc.hazard_decay, bc.hazard_threshold, bc.hazard_min_visits, bc.hazard_lead
    )
    hazard_file = folder / "hard_spots.json"
    if checkpoint is not None and hazard_file.exists():
        hazard.load(hazard_file)
    own_buffer = None
    if config.own_runs.clone or config.sil.enabled:
        screen_shape = venv.observation_space["screen"].shape  # type: ignore[index]
        own_buffer = OwnRunBuffer(config.own_runs.buffer_samples, tuple(screen_shape))
    # "is not None": the buffer has __len__, so an empty one is falsy (SIL never ran, 32.5-38.25 M).
    sil = (
        SelfImitation(model, config, own_buffer)
        if config.sil.enabled and own_buffer is not None
        else None
    )
    interleaved = None
    if bc.enabled or bc.interleave_batches > 0:
        data, actions, sample_waypoints = demo_data(config, route_file)
        if checkpoint is None and bc.enabled:
            pretrain_bc(model, config, data, actions, logger)
        if bc.interleave_batches > 0:
            interleaved = InterleavedBC(
                model, config, data, actions, sample_waypoints, hazard, own_buffer
            )

    stats = EpisodeStats()

    class RouteCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            interval = config.eval.interval
            self.next_eval = (model.num_timesteps // interval + 1) * interval
            self.started = time.time()
            self.start_steps = model.num_timesteps
            self.last_spots = ""

        def _on_step(self) -> bool:
            for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
                if done and "route" in info:
                    summary = info["route"]
                    stats.rows.append(summary)
                    hazard.add(summary)
                    if curriculum.add(summary):
                        self.training_env.env_method("set_frontier", curriculum.frontier, False)
                        print(f"step {self.num_timesteps:>10,}  frontier -> {curriculum.frontier}")
            if curriculum.done and not saved.get("curriculum_done"):
                saved["curriculum_done"] = True
                self.training_env.env_method("set_frontier", 0, True)
                print(f"step {self.num_timesteps:>10,}  curriculum complete")
            if self.num_timesteps >= self.next_eval:
                self._checkpoint_and_eval()
                self.next_eval += config.eval.interval
            return True

        def _on_rollout_end(self) -> None:
            # Runs before the PPO update of this rollout (OnPolicyAlgorithm.learn).
            if own_buffer is not None:
                added = 0
                for worker in self.training_env.env_method("pop_successes"):
                    for episode in worker:
                        own_buffer.add(episode)
                        added += 1
                self.logger.record("own_runs/added", added)
                self.logger.record("own_runs/episodes", len(own_buffer.episodes))
                self.logger.record("own_runs/samples", len(own_buffer))
            if interleaved is not None:
                interleaved.step(self.num_timesteps, self.logger)
            if sil is not None:
                sil.step(self.logger)
            hard = hazard.hard()
            rates = hazard.rates()
            self.logger.record("hard_spots/count", len(hard))
            self.logger.record("hard_spots/max_rate", float(rates.max()))
            self.logger.record("hard_spots/hardest", int(rates.argmax()))
            spots = format_spots(hard)
            if spots != self.last_spots:
                print(f"step {self.num_timesteps:>10,}  hard spots: {spots or 'none'}")
                self.last_spots = spots
            if config.starts.hard_spot > 0:
                # Every rollout: the weights change with the failure rates.
                self.training_env.env_method("set_hard_spots", hazard.spot_weights())
            stats.record(self.logger)
            self.logger.record("curriculum/frontier", curriculum.frontier)
            self.logger.record("curriculum/frontier_share", curriculum.frontier / n_waypoints)
            self.logger.record("curriculum/frontier_rate", curriculum.rate())
            elapsed = max(time.time() - self.started, 1e-6)
            self.logger.record(
                "time/steps_per_second", (self.num_timesteps - self.start_steps) / elapsed
            )

        def _checkpoint_and_eval(self) -> None:
            step = self.num_timesteps
            model.save(folder / "checkpoints" / f"ckpt_{step:09d}.zip")
            hazard.save(hazard_file)
            state_file.write_text(
                json.dumps(
                    {
                        "steps": step,
                        "frontier": curriculum.frontier,
                        "curriculum_done": bool(saved.get("curriculum_done")),
                    }
                )
            )
            began = time.time()
            summary = evaluate(model, eval_venv, config, folder, step)
            for key, value in summary.items():
                if isinstance(value, bool):
                    value = int(value)
                if isinstance(value, int | float) and not (
                    isinstance(value, float) and math.isnan(value)
                ):
                    self.logger.record(f"eval/{key}", value)
            with (folder / "eval.jsonl").open("a") as file:
                file.write(
                    json.dumps({"step": step, "frontier": curriculum.frontier} | summary) + "\n"
                )
            best = summary["best_target_frames"]
            print(
                f"step {step:>10,}  eval: target {summary['target_rate']:.2f}  "
                f"finish {summary['finish_rate']:.2f}  progress {summary['progress_mean']:.2f} "
                f"(max {summary['progress_max']:.2f})  best 100% "
                f"{best if best is not None else '-'}  frontier {curriculum.frontier}  "
                f"({time.time() - began:.0f} s)",
                flush=True,
            )

    remaining = settings.total_steps - model.num_timesteps
    if remaining > 0:
        model.learn(
            total_timesteps=remaining,
            callback=RouteCallback(),
            reset_num_timesteps=checkpoint is None,
        )
    venv.close()
    eval_venv.close()
    finish_run(folder)


if __name__ == "__main__":
    main()
