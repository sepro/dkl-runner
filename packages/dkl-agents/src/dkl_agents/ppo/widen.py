"""Loads a checkpoint into a model with more vector inputs (env.button_inputs).

The weights of the new inputs start at zero, so the policy first plays exactly as before and then
learns to use them. The optimizer state is kept in the same way.
"""

from __future__ import annotations

from pathlib import Path

import torch
from stable_baselines3 import PPO


def vector_inputs(space) -> int:
    return space["vector"].shape[0]


def _pad(old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    if old.shape == new.shape:
        return old
    if old.dim() != 2 or old.shape[0] != new.shape[0] or old.shape[1] > new.shape[1]:
        raise ValueError(f"cannot widen {tuple(old.shape)} to {tuple(new.shape)}")
    padded = torch.zeros_like(new)
    padded[:, : old.shape[1]] = old
    return padded


def load_widened(checkpoint: Path, model: PPO) -> None:
    """Copies the checkpoint into `model`, a fresh model for the wider observation."""
    old = PPO.load(checkpoint, device=model.device, n_steps=2)
    policy = model.policy
    current = policy.state_dict()
    policy.load_state_dict(
        {key: _pad(value, current[key]) for key, value in old.policy.state_dict().items()}
    )
    state = old.policy.optimizer.state_dict()
    for parameter, values in zip(
        policy.optimizer.param_groups[0]["params"], state["state"].values(), strict=True
    ):
        for name in ("exp_avg", "exp_avg_sq"):
            values[name] = _pad(values[name], parameter)
    policy.optimizer.load_state_dict(state)
    model.num_timesteps = old.num_timesteps
    model._n_updates = old._n_updates
