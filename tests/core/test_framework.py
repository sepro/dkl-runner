"""Phase 2 framework tests (T13 to T21)."""

import random
import time
from functools import partial

import polars as pl
import pytest
from gymnasium.utils.env_checker import check_env

from dkl_core import paths
from dkl_core.env import DKLEnv, EnvConfig, EpisodeContext, Job, RunConfig, WorkerPool, run_sequence
from dkl_core.observers import BackgroundCapture, EpisodeLog, ReplayRecorder
from dkl_core.runs import finish_run, start_run

pytestmark = [pytest.mark.rom, pytest.mark.slow]


def genes(seed: int, length: int = 200) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    return [(rng.choice([1, 1, 2, 3, 4, 0, 5]), rng.randint(2, 12)) for _ in range(length)]


def states_of(env: DKLEnv, gene_list) -> list:
    states = []
    env.reset()
    for action, frames in gene_list:
        _, _, terminated, truncated, info = env.step_frames(action, frames)
        states.append(info["state"])
        if terminated or truncated:
            break
    return states


@pytest.fixture
def env(rom):
    environment = DKLEnv()
    yield environment
    environment.close()


def test_determinism(env):  # T13
    assert states_of(env, genes(1)) == states_of(env, genes(1))


def test_gymnasium_checker(env):  # T14
    check_env(env, skip_render_check=True)


def test_run_sequence_equals_step_loop(env):  # T15
    gene_list = genes(2)
    result = run_sequence(env, gene_list)
    env.reset()
    stop = None
    for action, frames in [*gene_list, *[(0, env.config.frame_skip)] * 10_000]:
        _, _, terminated, truncated, info = env.step_frames(action, frames)
        if terminated or truncated:
            stop = info["stop"]
            break
    assert result == env.result(stop)


def test_observers_do_not_change_the_game(env, tmp_path):  # T16
    plain = states_of(env, genes(3))
    observed_env = DKLEnv(
        observers=[
            BackgroundCapture(output_root=tmp_path / "bg"),
            ReplayRecorder(tmp_path, record_every=1),
            EpisodeLog(tmp_path),
        ]
    )
    observed = states_of(observed_env, genes(3))
    observed_env.close()
    assert plain == observed


def test_stop_conditions_through_env():  # T17
    cases = {
        "jj_before_enemy_solo": ([(1, 4)] * 60, "S03"),
        "jj_before_pit": ([(1, 4)] * 60, "S04"),
        "jj_before_end": ([(3, 20)] + [(1, 4)] * 30, "S05"),
    }
    for state, (gene_list, expected) in cases.items():
        if not paths.state_path(state).exists():
            pytest.skip(f"missing {state}")
        env = DKLEnv(EnvConfig(save_state=state))
        assert run_sequence(env, gene_list).stop == expected, state
        env.close()


def _plain_env(worker_id: int) -> DKLEnv:
    return DKLEnv(worker_id=worker_id)


def test_parallel_equals_serial(rom):  # T18
    jobs = [Job(EpisodeContext("t18", i), genes=genes(100 + i)) for i in range(8)]
    with WorkerPool(_plain_env, workers=4) as pool:
        parallel = pool.run(jobs)
    env = DKLEnv()
    serial = [run_sequence(env, job.genes or [], job.context) for job in jobs]
    env.close()
    assert parallel == serial


def test_throughput(rom):  # T19 (target 1000 steps/s on the Ryzen; recorded here)
    env = DKLEnv(EnvConfig(stop_conditions=[], max_steps=10**9))
    env.reset()
    rng = random.Random(0)
    start = time.perf_counter()
    for _ in range(2000):
        env.step(rng.randrange(8))
    rate = 2000 / (time.perf_counter() - start)
    env.close()
    print(f"\nthroughput: {rate:.0f} steps/s ({4 * rate:.0f} frames/s)")
    assert rate > 100


def test_replay_rows(tmp_path, rom):  # T20
    probe = DKLEnv()
    _, info = probe.reset()
    start_x = info["state"].x_raw
    probe.close()
    recorder = ReplayRecorder(tmp_path, record_every=1)
    env = DKLEnv(observers=[recorder])
    for episode in range(3):
        run_sequence(env, genes(episode, 40), EpisodeContext("t20", episode))
    env.close()
    path = recorder.close()
    replay = pl.read_parquet(path)
    for _episode, frames in replay.group_by("episode_id"):
        frames = frames.sort("frame")
        assert frames["frame"][0] == 0
        assert frames["x_raw"][0] == start_x
        assert frames["frame"].diff().drop_nulls().max() == 1  # one row per frame
        assert frames["stop"][-1] is not None


def _framework_env(worker_id: int, run_folder, record_every: int) -> DKLEnv:
    return DKLEnv(
        observers=[
            EpisodeLog(run_folder),
            ReplayRecorder(run_folder, record_every, worker_id=worker_id),
        ],
        experiment_id="t21",
        worker_id=worker_id,
    )


def test_run_record(tmp_path, monkeypatch, rom):  # T21
    # A scratch data folder that shares the real ROM and save states.
    real_data = rom.parent.parent
    (tmp_path / "rom").symlink_to(real_data / "rom")
    (tmp_path / "states").symlink_to(real_data / "states")
    monkeypatch.setenv("DKL_DATA", str(tmp_path))
    config = RunConfig(experiment_id="t21")
    folder = start_run(config)
    jobs = [Job(EpisodeContext("t21", i), genes=genes(i, 60)) for i in range(4)]
    factory = partial(_framework_env, run_folder=folder, record_every=4)
    with WorkerPool(factory, workers=2) as pool:
        pool.run(jobs)
    finish_run(folder)
    assert (folder / "config.yaml").exists()
    assert (folder / "run.json").exists()
    episodes = pl.read_parquet(folder / "episodes.parquet")
    assert episodes.height == 4
    assert len(list((folder / "replays").glob("all_w*.parquet"))) == 2
