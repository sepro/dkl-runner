"""SB3 SubprocVecEnv whose game processes do not import torch (see `light_worker`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import gymnasium as gym
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices

from .light_worker import class_name, start_workers


class LightSubprocVecEnv(SubprocVecEnv):
    """SubprocVecEnv with torch-free game processes (about 0.5 GB less per game)."""

    def __init__(self, env_fns: list[Callable[[], gym.Env]], start_method: str = "spawn") -> None:
        self.waiting = False
        self.closed = False
        self.remotes, self.processes = start_workers(env_fns, start_method)  # type: ignore[assignment]
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        VecEnv.__init__(self, len(env_fns), observation_space, action_space)

    def env_is_wrapped(
        self, wrapper_class: type[gym.Wrapper], indices: VecEnvIndices = None
    ) -> list[bool]:
        # Send the class name: the class itself would import SB3 and torch in the game process.
        remotes: Sequence = self._get_target_remotes(indices)
        for remote in remotes:
            remote.send(("is_wrapped", class_name(wrapper_class)))
        return [remote.recv() for remote in remotes]
