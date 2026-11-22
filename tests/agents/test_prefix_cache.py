"""Phase 3 test T08: the prefix cache changes nothing but the speed."""

import random

import polars as pl
import pytest

from dkl_core.env import DKLEnv, EpisodeContext, PrefixCache, run_sequence
from dkl_core.observers import ReplayRecorder

pytestmark = [pytest.mark.rom, pytest.mark.slow]


def family(seed: int, children: int = 6) -> list[list[tuple[int, int]]]:
    """A parent and children that share long prefixes (like elites and their offspring)."""
    rng = random.Random(seed)
    # 30 genes of walking right (120 frames, before the first enemy), then random genes.
    parent = [(1, 4)] * 30 + [(rng.choice([1, 3, 4, 0]), rng.randint(2, 8)) for _ in range(40)]
    out = [parent]
    for _ in range(children):
        cut = rng.randint(10, 32)
        out.append(
            parent[:cut] + [(rng.choice([1, 3, 4, 0]), rng.randint(2, 8)) for _ in range(30)]
        )
    return out


def run_all(tmp_path, name: str, cache: PrefixCache | None):
    recorder = ReplayRecorder(tmp_path / name, record_every=4, worker_id=0)
    env = DKLEnv(observers=[recorder])
    results = [
        run_sequence(
            env, genes, EpisodeContext("t08", i, generation=0, individual_id=i), cache=cache
        )
        for i, genes in enumerate(family(3))
    ]
    env.close()
    recorder.close()
    replay = pl.read_parquet(next((tmp_path / name / "replays").glob("*.parquet")))
    return results, replay.sort(["episode_id", "frame"])


def test_cached_runs_equal_uncached_runs(tmp_path, rom):
    plain, plain_replay = run_all(tmp_path, "plain", None)
    cache = PrefixCache(every=5)
    cached, cached_replay = run_all(tmp_path, "cached", cache)
    assert cache.hits > 0
    assert cached == plain
    assert cached_replay.equals(plain_replay)
