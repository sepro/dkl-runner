"""Trainer speed and worker memory: packed screens and game workers without torch."""

import subprocess
import sys
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from dkl_agents.ppo.own_runs import OwnRunBuffer
from dkl_agents.ppo.screen_pack import SHADES, pack_screen, unpack_screens

SHAPE = (64, 80, 20)


def random_screens(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [SHADES[rng.integers(0, 4, SHAPE)] for _ in range(n)]


def test_packed_screens_are_lossless_and_four_times_smaller():
    screens = random_screens(5)
    items = [pack_screen(s) for s in screens]
    assert all(len(item) == 1 + np.prod(SHAPE) // 4 for item in items)
    assert np.array_equal(unpack_screens(items, SHAPE), np.stack(screens))


def test_a_screen_with_other_values_falls_back_to_zlib():
    odd = np.full(SHAPE, 7, np.uint8)
    screens = [odd, *random_screens(2)]
    items = [pack_screen(s) for s in screens]
    assert items[0][:1] == b"Z"
    assert np.array_equal(unpack_screens(items, SHAPE), np.stack(screens))


def test_own_run_batch_returns_the_stored_steps():
    screens = random_screens(6, seed=1)
    buffer = OwnRunBuffer(1000, SHAPE)
    buffer.add(
        {
            "screens": [pack_screen(s) for s in screens],
            "vectors": np.arange(6 * 3, dtype=np.float32).reshape(6, 3),
            "actions": np.arange(6),
            "returns": np.arange(6, dtype=np.float64),
        }
    )
    observations, actions, returns = buffer.batch(np.array([4, 1]))
    assert np.array_equal(observations["screen"], np.stack([screens[4], screens[1]]))
    assert actions.tolist() == [4, 1] and returns.tolist() == [4.0, 1.0]


def test_game_worker_modules_do_not_import_torch():
    # A game process imports these modules. torch in a game process costs about 0.5 GB.
    code = (
        "import sys; import dkl_agents.ppo.light_worker, dkl_agents.ppo.route_env, "
        "dkl_agents.ppo.route_train, dkl_agents.ppo.screen_pack; "
        "print('torch' in sys.modules or 'stable_baselines3' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_vec_monitor_does_not_import_torch_in_the_game_process():
    # VecMonitor asks env_is_wrapped(Monitor): the Monitor class must not reach the game process.
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.vec_env import VecMonitor

    from dkl_agents.ppo.vec_env import LightSubprocVecEnv

    venv = VecMonitor(LightSubprocVecEnv([partial(gym.make, "CartPole-v1")]))
    try:
        venv.reset()
        pid = venv.venv.processes[0].pid  # type: ignore[attr-defined]
        maps = Path(f"/proc/{pid}/maps").read_text()
        assert "libtorch" not in maps
    finally:
        venv.close()


def test_light_vec_env_steps_and_resets_like_sb3():
    pytest.importorskip("stable_baselines3")
    from dkl_agents.ppo.vec_env import LightSubprocVecEnv

    venv = LightSubprocVecEnv([partial(gym.make, "CartPole-v1") for _ in range(2)])
    try:
        venv.seed(3)
        obs = venv.reset()
        assert np.asarray(obs).shape == (2, 4)
        done_seen = False
        for _ in range(200):
            obs, rewards, dones, infos = venv.step(np.zeros(2, dtype=np.int64))
            if dones.any():
                done_seen = True
                assert "terminal_observation" in infos[int(np.argmax(dones))]
        assert done_seen
        assert venv.get_attr("spec")[0].id == "CartPole-v1"
        from gymnasium.wrappers import TimeLimit
        from stable_baselines3.common.monitor import Monitor

        assert venv.env_is_wrapped(TimeLimit) == [True, True]  # gym.make adds a TimeLimit
        assert venv.env_is_wrapped(Monitor) == [False, False]
    finally:
        venv.close()
