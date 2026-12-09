"""Keeps a learned level while the policy learns others: a frozen teacher on that level's states.

Measured on ppo_multi_001: with 3 of 12 workers on level 1 as its only protection, the 100% rate
there fell from 92% to 58% in 250 k steps. Level 2 and 3 updates change the shared layers, and
practice repairs the damage too slowly.

Before each PPO update the policy is therefore pulled to the action probabilities of the frozen
level 1 policy (KL divergence), only on level 1 states: half from the current rollout (where the
policy is now), half from its own 100% runs (the whole route at every update).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from torch.distributions import Categorical, kl_divergence

from .own_runs import OwnRunBuffer
from .route_config import TeacherSettings


class Teacher:
    def __init__(
        self,
        model,
        checkpoint: Path,
        settings: TeacherSettings,
        workers: list[int],
        own: OwnRunBuffer | None,
        seed: int,
    ) -> None:
        self.model = model
        self.settings = settings
        self.workers = workers
        self.own = own
        self.rng = np.random.default_rng(seed)
        # Only the policy is kept: a loaded PPO model also holds a rollout buffer.
        self.policy = PPO.load(checkpoint, device=model.device, n_steps=2).policy
        self.policy.set_training_mode(False)
        for parameter in self.policy.parameters():
            parameter.requires_grad_(False)

    def step(self, logger) -> None:
        s = self.settings
        policy = self.model.policy
        policy.set_training_mode(True)
        losses, agree = [], []
        for _ in range(s.batches):
            obs = self._observations()
            with torch.no_grad():
                target = self._categorical(self.policy, self._teacher_view(obs))
            current = self._categorical(policy, obs)
            loss = kl_divergence(target, current).mean()
            policy.optimizer.zero_grad()
            (s.weight * loss).backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), self.model.max_grad_norm)
            policy.optimizer.step()
            losses.append(loss.item())
            same = target.probs.argmax(dim=1) == current.probs.argmax(dim=1)
            agree.append(same.float().mean().item())
        logger.record("teacher/kl", float(np.mean(losses)))
        logger.record("teacher/agreement", float(np.mean(agree)))

    def _teacher_view(self, obs: dict[str, Any]) -> dict[str, Any]:
        """The inputs the teacher was trained with: later inputs come after them."""
        size = self.policy.observation_space["vector"].shape[0]  # type: ignore[index]
        return obs | {"vector": obs["vector"][:, :size]}

    @staticmethod
    def _categorical(policy, obs: dict[str, Any]) -> Categorical:
        distribution = policy.get_distribution(obs).distribution
        assert isinstance(distribution, Categorical)
        return distribution

    def _observations(self) -> dict[str, Any]:
        size = self.settings.batch_size
        n_own = size // 2 if self.own is not None and len(self.own) >= size else 0
        buffer = self.model.rollout_buffer
        rows = self.rng.integers(buffer.buffer_size, size=size - n_own)
        workers = self.rng.choice(self.workers, size - n_own)
        device = self.model.device
        # The rollout buffer already holds the screens as the network takes them (channels first).
        parts = [
            {
                key: torch.as_tensor(value[rows, workers], device=device)
                for key, value in buffer.observations.items()
            }
        ]
        if n_own:
            assert self.own is not None
            own, _, _ = self.own.batch(self.rng.integers(len(self.own), size=n_own))
            parts.append(self.model.policy.obs_to_tensor(own)[0])
        return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
