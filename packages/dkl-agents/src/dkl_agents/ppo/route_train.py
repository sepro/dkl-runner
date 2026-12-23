"""Train PPO on a reference route (Phase 5, Track B, as chosen in the PPO plan).

Usage:
  uv run dkl-train-ppo-route configs/ppo/jj_route.yaml [--set ppo.total_steps=1000000]
  uv run tensorboard --logdir data/runs --port 6006 --bind_all     # live charts

The run resumes from its latest checkpoint (curriculum frontier included); --fresh starts over.

Several levels with one policy (`levels` in the config, configs/ppo/multi.yaml): every worker plays
one level, and each level has its own route, curriculum, hard spots, own runs and evals
(`LevelTrainer`). Its evals go to data/runs/<experiment_id>_<level>/. The policy gets no level
number: it has to go by the screen and the route, so that it can also play a new level.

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
import shutil
import time
from collections import deque
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Any

import numpy as np

from dkl_core import paths
from dkl_core.observers import EpisodeLog
from dkl_core.runs import finish_run, start_run

from .examples import examples_file
from .hard_spots import HazardMap, stalled
from .own_runs import OwnRunBuffer, load_runs, save_runs
from .pace import PaceMap
from .route import load_or_build, route_path
from .route_config import RoutePPOConfig, TeacherSettings
from .sharp import sharp_actions

if TYPE_CHECKING:
    from .teacher import Teacher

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
            for share in ("run_share", "jump_share"):
                logger.record(f"starts_level/{share}", float(np.mean([r[share] for r in level])))


DAMAGE = {"S01", "S02", "S03", "S04", "S08", "S13"}


# Kinds of test runs: drawn from the policy, its most likely action, and a lower temperature.
SAMPLED, TOP_CHOICE, SHARP = 0, 1, 2


def eval_plan(config: RoutePPOConfig, checkpoint: int, count: int, kind: int, envs: int):
    """Episode specs, dealt round-robin to the eval workers.

    Seeds come from (checkpoint, run): every eval gets new start delays, and the same checkpoint
    always gets the same ones (determinism rule). With fixed seeds 10000 + i, one small policy
    change made many of the same 32 runs fail at one spot (ppo_route_jj_002, 25.75 to 26.25 M).
    """
    plans: list[list[dict[str, Any]]] = [[] for _ in range(envs)]
    seeds = np.random.SeedSequence([config.ppo.seed, checkpoint, int(kind)])
    run_seeds = seeds.generate_state(count).tolist()
    for i in range(count):
        plans[i % envs].append(
            {
                "episode_id": checkpoint // 1000 * 100 + i + 50 * int(kind),
                "checkpoint": checkpoint,
                "individual_id": int(kind),
                "seed": int(run_seeds[i]),
            }
        )
    return plans


@dataclass(frozen=True)
class EvalGroup:
    """Eval workers that play one level, and where its recordings go."""

    folder: Path
    workers: list[int]


def evaluate(
    model, venv, config: RoutePPOConfig, groups: list[EvalGroup], checkpoint: int
) -> list[dict[str, Any]]:
    """Runs from the level start with random start delays, recorded for the movie tool.

    One summary per group. The groups play at the same time.
    """
    group_of = {worker: g for g, group in enumerate(groups) for worker in group.workers}
    results: list[list[dict[str, Any]]] = [[] for _ in groups]
    parts: list[list[Any]] = [[] for _ in groups]
    for count, kind in (
        (config.eval.stochastic, SAMPLED),
        (config.eval.deterministic, TOP_CHOICE),
        (config.eval.sharp, SHARP),
    ):
        if count <= 0:
            continue
        remaining = [0] * venv.num_envs
        for group in groups:
            plans = eval_plan(config, checkpoint, count, kind, len(group.workers))
            for worker, plan in zip(group.workers, plans, strict=True):
                venv.env_method("begin_eval", str(group.folder), plan, indices=[worker])
                remaining[worker] = len(plan)
        observation = venv.reset()
        while any(remaining):
            if kind == SHARP:
                actions = sharp_actions(model, observation, config.eval.sharp_temperature)
            else:
                actions, _ = model.predict(observation, deterministic=kind == TOP_CHOICE)
            observation, _, dones, infos = venv.step(actions)
            for i, done in enumerate(dones):
                if done and infos[i].get("recorded") and remaining[i] > 0:
                    summary = infos[i]["route"] | {"kind": kind}
                    results[group_of[i]].append(summary)
                    remaining[i] -= 1
        for i, worker_parts in enumerate(venv.env_method("end_eval")):
            parts[group_of[i]] += [part for name, part in worker_parts if name == "EpisodeLog"]
    for group_parts in parts:
        EpisodeLog.merge(group_parts)
    return [summarize_eval(group_results) for group_results in results]


def summarize_eval(results: list[dict[str, Any]]) -> dict[str, Any]:
    sharp = [r for r in results if r["kind"] == SHARP]
    results = [r for r in results if r["kind"] != SHARP]  # their numbers keep their meaning
    stochastic = [r for r in results if r["kind"] == SAMPLED] or results
    deterministic = [r for r in results if r["kind"] == TOP_CHOICE]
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
    complete = [r for r in results if r["target"]]
    for share in ("run_share", "jump_share"):  # of the 100% runs
        summary[share] = float(np.mean([r[share] for r in complete])) if complete else None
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
    if sharp:
        done = [r["level_frames"] for r in sharp if r["target"]]
        summary["sharp_runs"] = len(sharp)
        summary["sharp_rate"] = float(np.mean([r["target"] for r in sharp]))
        summary["sharp_progress"] = float(np.mean([r["progress"] for r in sharp]))
        summary["sharp_progress_max"] = float(max(r["progress"] for r in sharp))
        summary["sharp_best_frames"] = min(done) if done else None
        summary["sharp_mean_frames"] = float(np.mean(done)) if done else None
        for bit in range(3):
            summary[f"sharp_room{bit}_rate"] = float(
                np.mean([r["bonus_mask"] >> bit & 1 for r in sharp])
            )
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

    def step(self, steps: int, logger, warm_start: bool = False) -> None:
        """Cloning at hard spots; `warm_start`: the whole route, no own runs, more batches.

        With bc.warm_keeps_hard_spots, a warm start also keeps the hard-spot pass: on level 4
        (ppo_multi_002, 244 M) whole-route cloning alone lifted the level-start runs (furthest 2%
        to 24%) but stopped the backwards practice at its hard spots, which the hard-spot pass
        had moved (user, 13 Dec 2026).
        """
        if warm_start:
            self._clone(steps, logger, warm_start=True)
            if not self.settings.warm_keeps_hard_spots:
                return
        self._clone(steps, logger, warm_start=False)

    def _clone(self, steps: int, logger, warm_start: bool) -> None:
        import torch

        weight = self.weight(steps)
        samples = np.ones(len(self.waypoints)) if warm_start else self.sample_weights()
        batches = self.settings.warm_batches if warm_start else self.settings.interleave_batches
        logger.record("bc/cloned_share", float((samples > 0).mean()))
        own_weights = None
        if self.own is not None and len(self.own) and not warm_start:
            own_weights = self.sample_weights(self.own.column("waypoints").astype(int))
            if own_weights.sum() <= 0:
                own_weights = None
        if batches <= 0 or weight <= 0:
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
        for _ in range(batches):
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
        logger.record(
            "bc/warm_loss" if warm_start else "bc/interleave_loss", float(np.mean(losses))
        )
        logger.record("bc/interleave_weight", weight)
        logger.record("bc/own_share_drawn", n_own / size)


class PaceCloning:
    """Cloning minibatches weighted by time lost or gained (PaceSettings, pace.PaceMap)."""

    def __init__(
        self,
        model,
        config: RoutePPOConfig,
        data: dict,
        actions: np.ndarray,
        waypoints: np.ndarray,
        own: OwnRunBuffer,
        reference: np.ndarray,
    ) -> None:
        s = self.settings = config.pace
        self.model = model
        self.data, self.actions, self.waypoints = data, actions, waypoints
        self.own = own
        self.map = PaceMap(
            reference, config.env.frame_skip, s.window, s.min_excess, s.quantile, s.min_passes
        )
        self.rng = np.random.default_rng(config.ppo.seed + 4)
        self.measured = -1  # own.added_episodes at the last measurement
        self.own_weights = np.zeros(0)

    def step(self, logger) -> None:
        import torch

        if self.measured != self.own.added_episodes:
            episodes = [e["waypoints"] for e in self.own.episodes]
            self.map.update(episodes)
            self.own_weights = self.map.own_weights(episodes)
            self.measured = self.own.added_episodes
        s = self.settings
        demo_weights = self.map.demo_weights(self.waypoints)
        logger.record("pace/slow_waypoints", len(self.map.slow()))
        logger.record("pace/slowest", int(self.map.excess.argmax()))
        logger.record("pace/max_excess", float(self.map.excess.max()))
        has_demo = s.own_share < 1 and demo_weights.sum() > 0
        has_own = self.own_weights.sum() > 0
        if not has_demo and not has_own:
            return
        n_own = round(s.batch_size * s.own_share) if has_demo else s.batch_size
        n_own = n_own if has_own else 0
        n_demo = s.batch_size - n_own
        policy = self.model.policy
        policy.set_training_mode(True)
        losses: dict[str, list[float]] = {"demo": [], "own": []}
        for _ in range(s.batches):
            loss = torch.zeros((), device=policy.device)
            if n_demo:
                rows = self.rng.choice(
                    len(demo_weights), n_demo, p=demo_weights / demo_weights.sum()
                )
                batch = {key: value[rows] for key, value in self.data.items()}
                loss = loss + self._loss(batch, self.actions[rows], losses["demo"]) * n_demo
            if n_own:
                p = self.own_weights / self.own_weights.sum()
                batch, actions, _ = self.own.batch(self.rng.choice(len(p), n_own, p=p))
                loss = loss + self._loss(batch, actions, losses["own"]) * n_own
            policy.optimizer.zero_grad()
            (s.weight * loss / s.batch_size).backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), self.model.max_grad_norm)
            policy.optimizer.step()
        for name, values in losses.items():
            if values:
                logger.record(f"pace/{name}_loss", float(np.mean(values)))

    def _loss(self, observations: dict, actions: np.ndarray, log: list[float]):
        import torch

        policy = self.model.policy
        obs, _ = policy.obs_to_tensor(observations)
        targets = torch.as_tensor(actions, device=policy.device)
        loss = -policy.get_distribution(obs).log_prob(targets).mean()
        log.append(loss.item())
        return loss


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


MIN_EXPLORED_LOG_PROB = -20.0


def use_executed_actions(rollout: dict[str, Any], policy: Any) -> int:
    """Store the action a worker really played when it explored (RouteEnvSettings.explore_*).

    `rollout`: the locals of OnPolicyAlgorithm.collect_rollouts at the callback, before the step
    goes into the rollout buffer. The played action replaces the sampled one in place, with its
    log-probability under the policy, so the PPO update sees the action that earned the reward.
    Returns the number of replaced actions.
    """
    import torch

    infos = rollout["infos"]
    changed = [i for i, info in enumerate(infos) if "executed_action" in info]
    if not changed:
        return 0
    actions, log_probs = rollout["actions"], rollout["log_probs"]
    for i in changed:
        actions[i] = infos[i]["executed_action"]
    with torch.no_grad():
        distribution = policy.get_distribution(rollout["obs_tensor"])
        played = torch.as_tensor(np.asarray(actions).reshape(-1), device=log_probs.device)
        new = distribution.log_prob(played)
    for i in changed:
        # Floor: a very sure policy gave an explored action log-probabilities down to -365
        # (level 7, 19 Dec). PPO's ratio exp(new - old) then overflowed and the update made
        # every weight NaN. With the floor the ratio stays finite and the clip limits it.
        log_probs[i] = torch.clamp(new[i], min=MIN_EXPLORED_LOG_PROB)
    return len(changed)


class ScopedLogger:
    """Puts a level's charts in their own group: "ff/eval/target_rate"."""

    def __init__(self, logger, scope: str | None) -> None:
        self.logger = logger
        self.prefix = f"{scope}/" if scope else ""

    def record(self, key: str, value: Any) -> None:
        self.logger.record(self.prefix + key, value)


class LevelTrainer:
    """Everything the trainer keeps per level: curriculum, hard spots, own runs, cloning, evals."""

    def __init__(
        self,
        config: RoutePPOConfig,  # single-level config (RoutePPOConfig.for_level)
        workers: list[int],
        eval_workers: list[int],
        saved: dict[str, Any],
        learned: bool = False,
        teacher: TeacherSettings | None = None,
        warm_start_until: int = 0,
        imitate: bool | None = None,
        examples: str | None = None,
    ) -> None:
        self.config = config
        self.examples = examples
        self.saving: Thread | None = None  # the running save of the own-run store
        # Clones from its own best runs: by default only a level without a teacher.
        self.imitates = teacher is None if imitate is None else imitate
        self.name = config.level_name
        self.workers = workers
        self.folder = paths.run_dir(config.experiment_id)
        route = load_or_build(config)
        self.route_file = route_path(config)
        self.n_waypoints = len(route.waypoints)
        self.reference_frames = np.array([w.frames for w in route.waypoints] + [route.frames])
        if learned and "frontier" not in saved:
            saved = {"frontier": 0, "curriculum_done": True}
        self.curriculum = Curriculum(config, self.n_waypoints, saved.get("frontier"))
        self.curriculum_done = bool(saved.get("curriculum_done", False))
        bc = config.bc
        self.hazard = HazardMap(
            self.n_waypoints,
            bc.hazard_decay,
            bc.hazard_threshold,
            bc.hazard_min_visits,
            bc.hazard_lead,
        )
        # The same map from level-start episodes only: where runs that arrive on their own fail
        # (TargetedPractice). Always measured, so it is ready when a stall switches it on.
        self.arrival = HazardMap(
            self.n_waypoints,
            bc.hazard_decay,
            bc.hazard_threshold,
            bc.hazard_min_visits,
            bc.hazard_lead,
            span=bc.hazard_lead,  # losses soon after the waypoint, not only at it
        )
        suffix = f"_{self.name}" if self.name else ""
        self.hazard_file = self.folder / f"hard_spots{suffix}.json"
        self.arrival_file = self.folder / f"hard_spots{suffix}_arrival.json"
        self.store_file = self.folder / f"own_runs{suffix}.pkl"
        targeted = config.starts.targeted
        self.targeted = targeted.mode == "on" or (
            targeted.mode == "after_stall" and bool(saved.get("targeted", False))
        )
        self.eval = EvalGroup(
            paths.run_dir(config.experiment_id + suffix) if self.name else self.folder, eval_workers
        )
        self.eval.folder.mkdir(parents=True, exist_ok=True)
        # Eval 100% rates of this run so far: the stall test of TargetedPractice.
        self.eval_rates: list[float] = []
        # Tests of this trainer start only, for the stall watchdog: a restart (usually after a
        # change made for a stall, as level 7's practice focus on 18 Dec) gets a full window.
        # With the older tests loaded, the first test after a resume would stop the run again.
        self.eval_rows: list[dict[str, Any]] = []
        eval_file = self.eval.folder / "eval.jsonl"
        if eval_file.exists():
            for line in eval_file.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.eval_rates.append(float(row["target_rate"]))
        level_file = paths.run_dir(config.route.archive_run) / "level.json"
        if self.name and level_file.exists():  # main map and panels for the movie tool
            shutil.copy(level_file, self.eval.folder / "level.json")
        self.stats = EpisodeStats()
        self.last_spots = ""
        self.own_buffer: OwnRunBuffer | None = None
        self.interleaved: InterleavedBC | None = None
        self.pace: PaceCloning | None = None
        self.sil: SelfImitation | None = None
        self.warm_start_until = warm_start_until
        self.teacher_settings = teacher
        self.teacher: Teacher | None = None  # loaded in setup (needs torch)

    def label(self) -> str:
        return f"{self.name}: " if self.name else ""

    def pace_of(self, episode: dict[str, Any]) -> float:
        """Frames of a 100% finish / reference frames from its first waypoint to the finish
        (lower = faster). A finish ends at the route end (reference_frames[-1])."""
        first = int(episode["waypoints"][0]) if len(episode["waypoints"]) else 0
        first = min(max(first, 0), len(self.reference_frames) - 1)
        span = float(self.reference_frames[-1] - self.reference_frames[first])
        frames = len(episode["actions"]) * self.config.env.frame_skip
        return frames / max(span, 60.0)  # short stretches (< 1 s) would give noisy paces

    def state(self) -> dict[str, Any]:
        return {
            "frontier": self.curriculum.frontier,
            "curriculum_done": self.curriculum_done,
            "targeted": self.targeted,
        }

    def setup(self, model, venv, resumed: bool, logger) -> None:
        """Cloning data and own-run buffer; needs the model and the running workers."""
        config = self.config
        bc = config.bc
        venv.env_method(
            "set_frontier", self.curriculum.frontier, self.curriculum_done, indices=self.workers
        )
        if resumed and self.hazard_file.exists():
            self.hazard.load(self.hazard_file)
        if resumed and self.arrival_file.exists():
            self.arrival.load(self.arrival_file)
        if self.targeted:
            print(f"{self.label()}targeted practice: hard spots from level-start runs")
        if config.own_runs.clone or config.sil.enabled or config.pace.enabled:
            screen_shape = venv.observation_space["screen"].shape
            self.own_buffer = OwnRunBuffer(
                config.own_runs.buffer_samples,
                tuple(screen_shape),
                config.own_runs.keep,
                self.pace_of,
            )
            self.fill_store(resumed)
        # "is not None": the buffer has __len__, so an empty one is falsy (SIL never ran,
        # 32.5-38.25 M).
        if config.sil.enabled and self.own_buffer is not None:
            self.sil = SelfImitation(model, config, self.own_buffer)
        if self.teacher_settings is not None:
            from .teacher import Teacher

            t = self.teacher_settings
            checkpoint = paths.run_dir(t.run) / "checkpoints" / t.checkpoint
            self.teacher = Teacher(
                model, checkpoint, t, self.workers, self.own_buffer, config.ppo.seed + 5
            )
            print(f"{self.label()}teacher {t.run}/{t.checkpoint}")
        if not bc.enabled and bc.interleave_batches <= 0:
            return
        data, actions, sample_waypoints = demo_data(config, self.route_file)
        if not resumed and bc.enabled:
            pretrain_bc(model, config, data, actions, logger)
        if bc.interleave_batches > 0:
            self.interleaved = InterleavedBC(
                model, config, data, actions, sample_waypoints, self.hazard, self.own_buffer
            )
        if config.pace.enabled and self.own_buffer is not None:
            self.pace = PaceCloning(
                model,
                config,
                data,
                actions,
                sample_waypoints,
                self.own_buffer,
                self.reference_frames,
            )

    def fill_store(self, resumed: bool) -> None:
        """The store of the last checkpoint, and the example runs it does not have yet.

        A restart emptied the store before 22 Dec 2026: the teacher and the cloning lost their
        full runs until the policy had made new ones.
        """
        assert self.own_buffer is not None
        loaded = None
        if resumed and self.store_file.exists():
            saved = load_runs(self.store_file)
            loaded = saved["examples"]
            self.own_buffer.restore(saved["episodes"])
        if self.examples is not None and self.examples != loaded:
            for episode in load_runs(examples_file(self.examples)):
                self.own_buffer.add(episode)
        if len(self.own_buffer):
            print(
                f"{self.label()}own-run store: {len(self.own_buffer.episodes)} runs, "
                f"{len(self.own_buffer)} steps"
            )

    def save_store(self) -> None:
        if self.own_buffer is None:
            return
        saved = {"examples": self.examples, "episodes": list(self.own_buffer.episodes)}
        # In the background: about 1 GB per level (8 s). A stop halfway keeps the previous file.
        if self.saving is not None:
            self.saving.join()
        self.saving = Thread(target=save_runs, args=(self.store_file, saved))
        self.saving.start()

    def add_episode(self, summary: dict[str, Any], steps: int, venv) -> None:
        self.stats.rows.append(summary)
        self.hazard.add(summary)
        if summary["start_mode"] == "level":
            self.arrival.add(summary)
        if self.curriculum.add(summary):
            venv.env_method("set_frontier", self.curriculum.frontier, False, indices=self.workers)
            print(f"step {steps:>10,}  {self.label()}frontier -> {self.curriculum.frontier}")

    def check_curriculum(self, steps: int, venv) -> None:
        if self.curriculum.done and not self.curriculum_done:
            self.curriculum_done = True
            venv.env_method("set_frontier", 0, True, indices=self.workers)
            print(f"step {steps:>10,}  {self.label()}curriculum complete")

    def rollout_end(self, steps: int, venv, logger: ScopedLogger, imitate: bool) -> None:
        """Before the PPO update: collect own runs, clone (if it is this level's turn), log."""
        if self.own_buffer is not None:
            added = 0
            for worker in venv.env_method("pop_successes", indices=self.workers):
                for episode in worker:
                    first = max(int(episode["waypoints"][0]), 0)
                    if 1 - first / self.n_waypoints < self.config.own_runs.min_cover:
                        continue
                    self.own_buffer.add(episode)
                    added += 1
            logger.record("own_runs/added", added)
            logger.record("own_runs/episodes", len(self.own_buffer.episodes))
            logger.record("own_runs/samples", len(self.own_buffer))
            for half, size in self.own_buffer.half_sizes().items():
                logger.record(f"own_runs/{half}_samples", size)
            paces = self.own_buffer.paces()
            if len(paces):
                logger.record("own_runs/pace_mean", float(paces.mean()))
                logger.record("own_runs/pace_max", float(paces.max()))
        self.hazard.first = 0 if self.curriculum_done else self.curriculum.frontier
        self.arrival.first = self.hazard.first
        hard = self.hazard.hard()
        arrival_hard = self.arrival.hard()  # also keeps its marks (hysteresis) up to date
        warm_start = steps < self.warm_start_until
        if self.interleaved is not None and (imitate or warm_start):
            self.interleaved.step(steps, logger, warm_start)
        if imitate:
            if self.pace is not None:
                self.pace.step(logger)
            if self.sil is not None:
                self.sil.step(logger)
        if self.teacher is not None:  # every rollout: the other levels change the policy each time
            self.teacher.step(logger)
        rates = self.hazard.rates()
        logger.record("hard_spots/count", len(hard))
        logger.record("hard_spots/max_rate", float(rates.max()))
        logger.record("hard_spots/hardest", int(rates.argmax()))
        arrival_rates = self.arrival.rates()
        logger.record("hard_spots/arrival_count", len(arrival_hard))
        logger.record("hard_spots/arrival_max_rate", float(arrival_rates.max()))
        logger.record("hard_spots/arrival_hardest", int(arrival_rates.argmax()))
        logger.record("hard_spots/targeted", int(self.targeted))
        practice = self.arrival if self.targeted else self.hazard
        spots = format_spots(arrival_hard if self.targeted else hard)
        if spots != self.last_spots:
            source = "level-start runs" if self.targeted else "all episodes"
            print(
                f"step {steps:>10,}  {self.label()}hard spots ({source}): {spots or 'none'}",
                flush=True,
            )
            self.last_spots = spots
        starts = self.config.starts
        if starts.hard_spot > 0 or starts.own_hard_spot > 0:
            # Every rollout: the weights change with the failure rates. The own-state captures
            # need the spots too (own_hard_spot alone was never fed before targeted practice).
            venv.env_method("set_hard_spots", practice.spot_weights(), indices=self.workers)
        self.stats.record(logger)
        logger.record("curriculum/frontier", self.curriculum.frontier)
        logger.record("curriculum/frontier_share", self.curriculum.frontier / self.n_waypoints)
        logger.record("curriculum/frontier_rate", self.curriculum.rate())

    def record_eval(self, summary: dict[str, Any], step: int, logger: ScopedLogger) -> None:
        for key, value in summary.items():
            if isinstance(value, bool):
                value = int(value)
            if isinstance(value, int | float) and not (
                isinstance(value, float) and math.isnan(value)
            ):
                logger.record(f"eval/{key}", value)
        self.eval_rates.append(float(summary["target_rate"]))
        targeted = self.config.starts.targeted
        if (
            targeted.mode == "after_stall"
            and not self.targeted
            and stalled(self.eval_rates, targeted.window, targeted.patience, targeted.min_gain)
        ):
            self.targeted = True
            print(f"step {step:>10,}  {self.label()}stalled: targeted practice on", flush=True)
        frontier = self.curriculum.frontier
        row = {"step": step, "frontier": frontier} | summary
        self.eval_rows.append(row)
        with (self.eval.folder / "eval.jsonl").open("a") as file:
            file.write(json.dumps(row) + "\n")
        best = summary["best_target_frames"]
        print(
            f"step {step:>10,}  {self.label()}eval: target {summary['target_rate']:.2f}  "
            f"finish {summary['finish_rate']:.2f}  progress {summary['progress_mean']:.2f} "
            f"(max {summary['progress_max']:.2f})  best 100% "
            f"{best if best is not None else '-'}  frontier {frontier}",
            flush=True,
        )


def steps_since_improvement(rows: list[dict[str, Any]], gain: float) -> int:
    """Steps from the last test that improved to the latest test.

    Improved: progress_mean or target_rate at least `gain` above its value at the last
    improvement, or the backwards-practice frontier lower (nearer the level start) than ever.
    The bar is measured from the last improvement, not from the best test so far: a steady
    climb in small steps (level 7, 19 Dec: 0.033 to 0.083 in 3 M steps, under 0.02 per test)
    is progress. The first test counts as an improvement, so a new run gets the full window.
    """
    if not rows:
        return 0
    anchor_progress = anchor_target = -1.0
    best_frontier = None
    last = rows[0]["step"]
    for row in rows:
        frontier = row.get("frontier")
        better = (
            row["progress_mean"] >= anchor_progress + gain
            or row["target_rate"] >= anchor_target + gain
            or (frontier is not None and (best_frontier is None or frontier < best_frontier))
        )
        if better:
            last = row["step"]
            anchor_progress = max(anchor_progress, row["progress_mean"])
            anchor_target = max(anchor_target, row["target_rate"])
        if frontier is not None:
            best_frontier = frontier if best_frontier is None else min(best_frontier, frontier)
    return rows[-1]["step"] - last


def level_trainers(config: RoutePPOConfig, saved: dict[str, Any]) -> list[LevelTrainer]:
    """One trainer per level, with its share of the workers (eval.envs eval workers each)."""
    per_level = config.eval.envs
    if not config.levels:
        workers = list(range(config.ppo.n_envs))
        return [LevelTrainer(config, workers, list(range(per_level)), saved)]
    trainers, first = [], 0
    for i, task in enumerate(config.levels):
        trainers.append(
            LevelTrainer(
                config.for_level(task),
                list(range(first, first + task.envs)),
                list(range(i * per_level, (i + 1) * per_level)),
                saved.get("levels", {}).get(task.name, {}),
                task.learned,
                task.teacher,
                task.warm_start_until,
                task.imitate,
                task.examples,
            )
        )
        first += task.envs
    return trainers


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
    from stable_baselines3.common.save_util import load_from_zip_file
    from stable_baselines3.common.vec_env import VecMonitor

    from .extractor import RouteExtractor
    from .route_env import make_route_env
    from .vec_env import LightSubprocVecEnv
    from .widen import load_widened, vector_inputs

    config = RoutePPOConfig.load(args.config, args.set)
    folder = start_run(config)
    torch.set_num_threads(1)
    settings = config.ppo

    state_file = folder / "train_state.json"
    checkpoint = None if args.fresh else latest_checkpoint(folder)
    saved = json.loads(state_file.read_text()) if checkpoint and state_file.exists() else {}
    trainers = level_trainers(config, saved)
    trainer_of = {worker: trainer for trainer in trainers for worker in trainer.workers}

    # VecMonitor: SB3's own episode reward and length charts (rollout/ep_rew_mean).
    venv = VecMonitor(
        LightSubprocVecEnv(
            [
                partial(make_route_env, r, trainer_of[r].config, str(trainer_of[r].route_file))
                for r in range(settings.n_envs)
            ],
            start_method="spawn",
        )
    )
    eval_venv = LightSubprocVecEnv(
        [
            partial(
                make_route_env,
                EVAL_WORKER_BASE + worker,
                trainer.config.without_input_delay(),
                str(trainer.route_file),
                True,
            )
            for trainer in trainers
            for worker in trainer.eval.workers
        ],
        start_method="spawn",
    )
    # SB3 opens progress.csv for writing: keep the file of the previous session on a resume.
    csv_file = folder / "tensorboard" / "progress.csv"
    if csv_file.exists() and csv_file.stat().st_size > 0:
        csv_file.rename(csv_file.with_name(f"progress_{int(time.time())}.csv"))
    logger = configure(str(folder / "tensorboard"), ["csv", "tensorboard"])

    hyperparameters: dict[str, Any] = {
        "learning_rate": settings.learning_rate,
        "n_steps": settings.n_steps,
        "batch_size": settings.batch_size,
        "n_epochs": settings.n_epochs,
        "gamma": settings.gamma,
        "ent_coef": settings.ent_coef,
        "clip_range": settings.clip_range,
        "target_kl": settings.target_kl,
    }

    def new_model() -> PPO:
        return PPO(
            "MultiInputPolicy",
            venv,
            **hyperparameters,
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

    if checkpoint is None:
        model = new_model()
    else:
        data, _, _ = load_from_zip_file(checkpoint, device="cpu")
        assert data is not None
        inputs = vector_inputs(venv.observation_space)
        if vector_inputs(data["observation_space"]) < inputs:
            model = new_model()
            load_widened(checkpoint, model)
            print(f"widened {checkpoint.name} to {inputs} vector inputs")
        else:
            # The config wins over the values saved in the checkpoint (they were ignored before).
            model = PPO.load(checkpoint, env=venv, device=settings.device, **hyperparameters)
        print(f"resumed from {checkpoint.name}")
    model.set_logger(logger)
    for trainer in trainers:
        trainer.setup(model, venv, checkpoint is not None, logger)
        print(
            f"{trainer.label()}{len(trainer.workers)} envs, {trainer.n_waypoints} waypoints, "
            f"frontier {trainer.curriculum.frontier}"
        )
    print(f"device {model.device}, {settings.n_envs} envs", flush=True)

    class RouteCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            interval = config.eval.interval
            self.next_eval = (model.num_timesteps // interval + 1) * interval
            self.started = time.time()
            self.start_steps = model.num_timesteps
            self.rollouts = 0
            # A level with a teacher is learned and protected: by default the cloning turns go to
            # the others (LevelTask.imitate changes this per level).
            self.imitating = [t for t in trainers if t.imitates] or trainers
            self.updates_seen = model._n_updates  # epochs done: fewer than n_epochs = a brake
            self.brakes = 0
            self.stalled = False  # set by the stall watchdog (eval.stall_stop_steps)

        def _on_step(self) -> bool:
            use_executed_actions(self.locals, model.policy)
            finished = zip(self.locals["dones"], self.locals["infos"], strict=True)
            for worker, (done, info) in enumerate(finished):
                if done and "route" in info:
                    trainer_of[worker].add_episode(
                        info["route"], self.num_timesteps, self.training_env
                    )
            for trainer in trainers:
                trainer.check_curriculum(self.num_timesteps, self.training_env)
            if self.num_timesteps >= self.next_eval:
                self._checkpoint_and_eval()
                self.next_eval += config.eval.interval
            return not self.stalled  # False ends model.learn (stall watchdog)

        def _on_rollout_end(self) -> None:
            # Runs before the PPO update of this rollout (OnPolicyAlgorithm.learn). The levels take
            # turns with the cloning updates: their number per PPO update stays as it was tuned.
            if config.imitate_every_update:
                turns = self.imitating
            else:
                turns = [self.imitating[self.rollouts % len(self.imitating)]]
            for trainer in trainers:
                trainer.rollout_end(
                    self.num_timesteps,
                    self.training_env,
                    ScopedLogger(self.logger, trainer.name),
                    imitate=trainer in turns,
                )
            self._count_brake()
            self.rollouts += 1
            elapsed = max(time.time() - self.started, 1e-6)
            self.logger.record(
                "time/steps_per_second", (self.num_timesteps - self.start_steps) / elapsed
            )

        def _count_brake(self) -> None:
            """Whether the KL brake (ppo.target_kl) cut the previous update round short."""
            epochs = model._n_updates - self.updates_seen
            self.updates_seen = model._n_updates
            if self.rollouts == 0 or settings.target_kl is None:
                return
            braked = epochs < settings.n_epochs
            self.brakes += braked
            self.logger.record("train/kl_brake", float(braked))
            self.logger.record("train/kl_brakes", self.brakes)
            if braked:
                print(
                    f"step {self.num_timesteps:,}  kl brake: {epochs} of {settings.n_epochs} "
                    f"epochs ({self.brakes} of {self.rollouts} rounds)",
                    flush=True,
                )

        def _checkpoint_and_eval(self) -> None:
            step = self.num_timesteps
            model.save(folder / "checkpoints" / f"ckpt_{step:09d}.zip")
            for trainer in trainers:
                trainer.hazard.save(trainer.hazard_file)
                trainer.arrival.save(trainer.arrival_file)
                trainer.save_store()
            states = {str(trainer.name): trainer.state() for trainer in trainers}
            levels = {"levels": states} if config.levels else trainers[0].state()
            state_file.write_text(json.dumps({"steps": step} | levels))
            began = time.time()
            summaries = evaluate(model, eval_venv, config, [t.eval for t in trainers], step)
            for trainer, summary in zip(trainers, summaries, strict=True):
                trainer.record_eval(summary, step, ScopedLogger(self.logger, trainer.name))
            print(f"step {step:>10,}  evals took {time.time() - began:.0f} s", flush=True)
            watch = config.eval.stall_stop_steps
            if watch is not None:
                idle = [
                    steps_since_improvement(t.eval_rows, config.eval.stall_gain) for t in trainers
                ]
                if min(idle) >= watch:
                    note = {"step": step, "idle_steps": idle, "levels": [t.name for t in trainers]}
                    (folder / "STALLED").write_text(json.dumps(note))
                    (folder / "STOP").touch()
                    print(f"step {step:>10,}  STALLED: no level improved for {min(idle):,} steps"
                          " (eval.stall_stop_steps): stop", flush=True)  # fmt: skip
                    self.stalled = True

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
