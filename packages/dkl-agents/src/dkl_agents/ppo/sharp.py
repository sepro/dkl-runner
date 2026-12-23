"""Playing with less randomness: the policy's choices at a temperature below 1.

Measured 21 Dec 2026 on ppo_multi_002 (362.5 M, 64 runs each): level 2 finishes 70% of its runs
when every action is drawn from the policy, 97% at temperature 0.5. A choice the policy gives 1%
comes up several times in a run of 900 steps, so tests that draw every action mostly measure
those slips. Training still draws from the policy itself (PPO needs that).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def sharp_actions(model: Any, observation: Any, temperature: float) -> np.ndarray:
    """Actions drawn at `temperature` (1: as the policy, 0: always the most likely action)."""
    import torch

    policy = model.policy
    policy.set_training_mode(False)
    with torch.no_grad():
        tensors, _ = policy.obs_to_tensor(observation)
        logits = policy.get_distribution(tensors).distribution.logits
        if temperature <= 0:
            actions = logits.argmax(dim=1)
        else:
            actions = torch.distributions.Categorical(logits=logits / temperature).sample()
    return actions.cpu().numpy()
