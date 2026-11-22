"""Phase 3 GA tests (T05, T10 and the operators)."""

import random
from functools import partial

import polars as pl
import pytest

from dkl_agents.ga.config import FitnessConfig, GAConfig, GenomeConfig, MutationConfig
from dkl_agents.ga.genome import crossover, fitness, locate_stop, mutate
from dkl_agents.ga.train import GATrainer, make_env
from dkl_core.env import WorkerPool
from dkl_core.env.observer import EpisodeResult
from dkl_core.runs import start_run


def result(max_x: float, max_x_frame: int, stop: str, frames: int = 100) -> EpisodeResult:
    return EpisodeResult(stop, 10, frames, max_x, max_x_frame, max_x, 300.0, 0.0)


def test_fitness_hand_calculation():  # T10
    config = FitnessConfig()
    assert fitness(result(1000, 600, "S03"), config) == pytest.approx(1000 - 300)
    # Finished: a fixed X and the exit frame, so the own max X has no effect.
    assert fitness(result(3990, 2900, "S05", 3000), config) == pytest.approx(14_000 - 1500)
    assert fitness(result(3960, 2900, "S05", 3000), config) == pytest.approx(14_000 - 1500)
    assert fitness(result(500, 0, "S06"), config) == pytest.approx(500)


def test_locate_stop():
    genes = [(1, 10), (3, 5), (1, 10)]
    assert locate_stop(genes, 7) == (0, False)
    assert locate_stop(genes, 15) == (1, False)
    assert locate_stop(genes, 26) == (2, True)


def test_mutation_keeps_genes_valid_and_spares_the_early_genes():
    genome, config = GenomeConfig(), MutationConfig(change_action=0.5, change_hold=0.5)
    rng = random.Random(1)
    parent = [(1, 8)] * 200
    changed_early = changed_late = 0
    for _ in range(50):
        child = mutate(rng, parent, stop_gene=180, used_all=False, genome=genome, config=config)
        for index, (action, hold) in enumerate(child[:150]):
            assert action in genome.actions
            assert genome.hold_min <= hold <= genome.hold_max
            changed_early += (action, hold) != parent[index] and index < 100
        changed_late += sum(g != (1, 8) for g in child[165:195])
    # Focus rule: genes near the stop point change far more often than early genes.
    assert changed_late / (30 * 50) > 3 * changed_early / (100 * 50)


def test_crossover_combines_parents():
    rng = random.Random(0)
    child = crossover(rng, [(1, 2)] * 10, [(5, 9)] * 10)
    assert child[0] == (1, 2) and child[-1] == (5, 9)
    assert len(child) == 10


@pytest.mark.rom
@pytest.mark.slow
def test_training_resumes_where_it_stopped(
    tmp_path, monkeypatch, rom
):  # T05 (determinism) + resume
    real_data = rom.parent.parent
    (tmp_path / "rom").symlink_to(real_data / "rom")
    (tmp_path / "states").symlink_to(real_data / "states")
    monkeypatch.setenv("DKL_DATA", str(tmp_path))
    config = GAConfig.model_validate(
        {
            "experiment_id": "resume_test",
            "evolution": {"population": 4, "elite": 1},
            "parallel": {"workers": 1},
            "recorder": {"record_every": 4, "capture_sprites": True},
        }
    )
    folder = start_run(config)
    factory = partial(make_env, config=config, run_folder=folder)
    with WorkerPool(factory, 1) as pool:
        GATrainer(config, folder).run(pool, max_generations=2)  # record_best asserts determinism
    with WorkerPool(factory, 1) as pool:
        GATrainer(config, folder).run(pool, max_generations=3)
    generations = sorted(int(p.stem[4:8]) for p in (folder / "metrics").glob("gen_*.parquet"))
    assert generations == [0, 1, 2]
    assert len(list((folder / "best" / "replays").glob("gen_*.parquet"))) == 3
    episodes = pl.read_parquet(folder / "episodes.parquet")
    assert episodes.height == 12
