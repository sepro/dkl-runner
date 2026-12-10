"""Game worker processes that do not import torch.

SB3's SubprocVecEnv starts each worker with `_worker` from its own module, and the child
process imports that module, Stable-Baselines3 and torch. On ppo_multi_002 this took about
0.5 GB of the 0.7 GB of each game process (21 games: about 10 GB), but a game never needs torch.
This module imports only the standard library, numpy and gymnasium. Keep it that way.

The protocol is the same as SB3 2.x (`stable_baselines3.common.vec_env.subproc_vec_env`), so the
SB3 `SubprocVecEnv` in the trainer talks to these workers unchanged (`LightSubprocVecEnv`).
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
from collections.abc import Callable
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any

import gymnasium as gym


class EnvFactory:
    """Pickles an environment factory with the standard pickle.

    SB3 uses cloudpickle (`CloudpickleWrapper`) for lambdas, but its class lives in an SB3 module:
    unpickling it in the child would import SB3 and torch again. The trainer passes
    `functools.partial` objects of module-level functions, which the standard pickle handles.
    """

    def __init__(self, factory: Callable[[], gym.Env]) -> None:
        self.factory = factory

    def __getstate__(self) -> bytes:
        return pickle.dumps(self.factory)

    def __setstate__(self, state: bytes) -> None:
        self.factory = pickle.loads(state)


def class_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def is_wrapped(env: gym.Env, wrapper_name: str) -> bool:
    """Whether a wrapper class of this name wraps env.

    The trainer sends the class name, not the class: SB3's VecMonitor asks
    `env_is_wrapped(Monitor)`, and unpickling the Monitor class in the child imports SB3 and torch.
    """
    current: Any = env
    while isinstance(current, gym.Wrapper):
        if any(class_name(base) == wrapper_name for base in type(current).__mro__):
            return True
        current = current.env
    return False


def worker(remote: Connection, parent_remote: Connection, factory: EnvFactory) -> None:  # noqa: C901
    """Command loop of one game process (same commands and replies as SB3 `_worker`)."""
    parent_remote.close()
    env = factory.factory()
    reset_info: dict[str, Any] | None = {}
    while True:
        try:
            cmd, data = remote.recv()
            if cmd == "step":
                observation, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                if done:
                    # SB3 VecEnv API: keep the final observation, then reset.
                    info["terminal_observation"] = observation
                    observation, reset_info = env.reset()
                remote.send((observation, reward, done, info, reset_info))
            elif cmd == "reset":
                options = {"options": data[1]} if data[1] else {}
                observation, reset_info = env.reset(seed=data[0], **options)
                remote.send((observation, reset_info))
            elif cmd == "render":
                remote.send(env.render())
            elif cmd == "close":
                env.close()
                remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "env_method":
                method = env.get_wrapper_attr(data[0])
                remote.send(method(*data[1], **data[2]))
            elif cmd == "get_attr":
                remote.send(env.get_wrapper_attr(data))
            elif cmd == "has_attr":
                try:
                    env.get_wrapper_attr(data)
                    remote.send(True)
                except AttributeError:
                    remote.send(False)
            elif cmd == "set_attr":
                remote.send(setattr(env, data[0], data[1]))
            elif cmd == "is_wrapped":
                remote.send(is_wrapped(env, data))
            else:
                raise NotImplementedError(f"`{cmd}` is not implemented in the worker")
        except (EOFError, KeyboardInterrupt):
            break


def start_workers(
    factories: list[Callable[[], gym.Env]], start_method: str = "spawn"
) -> tuple[list[Connection], list[BaseProcess]]:
    """Start one worker per factory. Returns the parent ends of the pipes and the processes."""
    ctx = mp.get_context(start_method)
    remotes, processes = [], []
    for factory in factories:
        remote, work_remote = ctx.Pipe()
        # daemon=True: a crash of the trainer must not leave game processes behind.
        process = ctx.Process(  # pyright: ignore[reportAttributeAccessIssue]
            target=worker, args=(work_remote, remote, EnvFactory(factory)), daemon=True
        )
        process.start()
        work_remote.close()
        remotes.append(remote)
        processes.append(process)
    return remotes, processes
