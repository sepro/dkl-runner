"""Phase 5 Go-Explore tests (spec Section 12: T03 to T08)."""

import random
import zlib

import pytest

from dkl_agents.goexplore.archive import Archive, rank_key
from dkl_agents.goexplore.config import (
    ExploreConfig,
    GoExploreConfig,
    SeedConfig,
    SelectionConfig,
)
from dkl_agents.goexplore.runner import Arrival, CellKey, Runner
from dkl_agents.goexplore.train import GoExploreTrainer, random_genes
from dkl_core import paths

KEY = CellKey(0x01, 10, 9, 0, 0, 0)


def arrival(frames: int, key: CellKey = KEY) -> Arrival:
    return Arrival(key, frames, [(1, frames)], b"state")


def test_entry_replacement_keeps_faster():  # T04
    archive = Archive()
    assert archive.add(arrival(500), 0, None) == "new"
    archive.entries[KEY].times_chosen = 7
    assert archive.add(arrival(600), 1, None) is None
    assert archive.add(arrival(450), 2, None) == "faster"
    entry = archive.entries[KEY]
    assert entry.frames == 450
    assert entry.times_chosen == 0  # a faster entry gets new exploration
    assert entry.found_iteration == 0


def test_ranking_order():  # T08
    results = [
        (True, 0b00, 3000),
        (True, 0b11, 4000),
        (False, 0b11, 1000),
        (True, 0b01, 3500),
        (True, 0b11, 3900),
    ]
    ranked = sorted(results, key=lambda r: rank_key(*r), reverse=True)
    assert ranked == [
        (True, 0b11, 3900),
        (True, 0b11, 4000),
        (True, 0b01, 3500),
        (True, 0b00, 3000),
        (False, 0b11, 1000),
    ]


def test_selection_is_reproducible():
    archive = Archive()
    for column in range(20):
        archive.add(arrival(100 + column, CellKey(1, column, 9, 0, 0, 0)), 0, None)
    pick = lambda: [e.key for e in archive.select(random.Random(3), 10, 1, SelectionConfig())]  # noqa: E731
    assert pick() == pick()


def test_random_genes_respect_config():
    config = GoExploreConfig(experiment_id="t").explore
    genes = random_genes(random.Random(0), config)
    assert len(genes) == config.budget_genes
    assert all(config.hold_min <= hold <= config.hold_max for _, hold in genes)
    assert all(action in config.actions for action, _ in genes)


@pytest.fixture
def runner(rom):
    config = GoExploreConfig(experiment_id="test_goexplore")
    runner = Runner(config.level, config.cell, config.explore.no_new_cell_frames)
    yield runner
    runner.close()


@pytest.mark.rom
@pytest.mark.slow
def test_cell_key_flags(runner):  # T03
    runner.load(paths.state_path("jj_riding_rambi").read_bytes())
    key = runner.cell_key(0)
    assert key.map_id == 0x01 and key.rambi == 1 and key.carry == 0
    runner.load(paths.state_path("jj_bonus1_inside").read_bytes())
    key = runner.cell_key(0)
    assert key.map_id == 0x28 and key.rambi == 0


@pytest.mark.rom
@pytest.mark.slow
def test_bonus_mask_set_on_return(runner):  # T11
    runner.load(paths.state_path("jj_bonus1_inside").read_bytes())
    # Hold right with jumps: enough to cross room 0x28 (research driver, see test_bonus_routes).
    genes = [(1, 6), (3, 14)] * 40
    result = runner.run(runner.save(), [], 0, 0, genes, {})
    assert result.bonus_mask & 0b01
    assert result.final_map == 0x01


@pytest.mark.rom
@pytest.mark.slow
def test_determinism_and_save_states(runner):  # T05 + T06
    genes = random_genes(random.Random(5), GoExploreConfig(experiment_id="t").explore)
    result = runner.run(None, [], 0, 0, genes, {})
    assert result.arrivals
    for arrival_ in result.arrivals[:: max(1, len(result.arrivals) // 10)]:
        # T06: the save state is in the cell.
        runner.load(zlib.decompress(arrival_.state))
        assert runner.cell_key(arrival_.key.bonus_mask) == arrival_.key
        # T05: the action list from the level start reaches the cell at the stored frame.
        replay = runner.run(None, [], 0, 0, arrival_.genes, {})
        assert arrival_.key in replay.cells_seen
        assert replay.frames == arrival_.frames


@pytest.mark.rom
@pytest.mark.slow
def test_iterations_are_reproducible(rom, tmp_path, monkeypatch):  # T07
    monkeypatch.setenv("DKL_DATA", str(paths.data_dir()))

    def archive_after_two_iterations(name: str) -> dict:
        config = GoExploreConfig(
            experiment_id=f"test_goexplore_{name}",
            workers=2,
            runs_per_iteration=6,
            seed_route=SeedConfig(ga_population=None),
            explore=ExploreConfig(budget_genes=15),
        )
        trainer = GoExploreTrainer(config)
        for leftover in trainer.folder.glob("*"):
            leftover.unlink()
        trainer.run(max_iterations=2)
        result = {k: (e.frames, e.genes) for k, e in trainer.archive.entries.items()}
        for leftover in trainer.folder.glob("*"):
            leftover.unlink()
        trainer.folder.rmdir()
        return result

    assert archive_after_two_iterations("a") == archive_after_two_iterations("b")


@pytest.mark.rom
@pytest.mark.slow
def test_chained_runs_replay_from_level_start(runner):  # T05 for entries found from save states
    # The first run ends while A is held; the second run (from the saved arrival) starts with
    # no button. Measured bug: a load kept the snapshot's held A, so the stitched route did not
    # replay from the level start.
    first = runner.run(None, [], 0, 0, [(1, 20), (3, 10), (6, 12)], {})
    start = first.arrivals[-1]
    second = runner.run(
        zlib.decompress(start.state), start.genes, start.frames, 0, [(0, 6), (1, 30), (3, 16)], {}
    )
    assert second.arrivals
    for arrival_ in second.arrivals:
        replay = runner.run(None, [], 0, 0, arrival_.genes, {})
        assert arrival_.key in replay.cells_seen
        assert replay.frames == arrival_.frames


def test_polish_mutation_is_local_and_reproducible():  # spec 7.5
    from dkl_agents.goexplore.config import PolishConfig
    from dkl_agents.goexplore.polish import mutate

    genes = [(2, 8)] * 200
    config = PolishConfig(max_edits=3, window=12)
    for seed in range(50):
        child = mutate(random.Random(seed), genes, [0, 1, 2, 3], config)
        assert child == mutate(random.Random(seed), genes, [0, 1, 2, 3], config)
        assert all(hold >= 1 for _, hold in child)
        changed = [i for i, (a, b) in enumerate(zip(genes, child, strict=False)) if a != b]
        # Edits stay in one window; an insert or delete only shifts the rest by a few genes.
        if changed and len(child) == len(genes):
            assert changed[-1] - changed[0] < config.window


def test_letters_rank_below_bonus_rooms_and_above_time():
    from dkl_agents.goexplore.archive import category, describe

    routes = [(True, 0b11, 3000, 0b0000), (True, 0b11, 3300, 0b1111), (True, 0b01, 2500, 0b1111)]
    ranked = sorted(routes, key=lambda r: rank_key(*r), reverse=True)
    assert ranked == [routes[1], routes[0], routes[2]]
    assert category(0b11, 0) == 3  # routes without letters keep the old finish keys
    assert category(0b11, 0b1111) == 63
    assert describe(category(0b11, 0b1010)) == "both bonus, K-N-"


def test_finishes_are_kept_per_letter_set():
    archive = Archive()
    archive.add_finish(3, 3000, [(2, 10)], 1)
    archive.add_finish(3, 3200, [(2, 10)], 2, letters=0b1000)
    archive.add_finish(3, 3100, [(2, 10)], 3, letters=0b1000)  # faster: replaces
    assert sorted(archive.finishes) == [3, 3 | 0b1000 << 2]
    assert archive.finishes[35].frames == 3100
    best = archive.best_finish()
    assert best is not None and best.letters == 0b1000  # one letter beats 100 frames


def test_letter_weight_steers_selection():
    archive = Archive()
    plain, lettered = CellKey(1, 5, 9, 0, 0, 0), CellKey(1, 6, 9, 0, 0, 0, letters=0b1111)
    archive.add(arrival(100, plain), 0, None)
    archive.add(arrival(100, lettered), 0, None)
    picks = archive.select(random.Random(0), 2000, 100, SelectionConfig(letter_weight=2.0))
    share = sum(e.key == lettered for e in picks) / len(picks)
    assert 0.9 < share < 0.98  # weight 16 against 1


def test_category_supports_more_than_two_bonus_rooms():
    from dkl_agents.goexplore.archive import category, describe, split_category

    for mask in range(16):
        for letters in range(16):
            assert split_category(category(mask, letters)) == (mask, letters)
    assert category(0b11, 0b1111) == 63  # two-room ids unchanged
    assert describe(category(0b101, 0b1000)) == "bonus 1+3, K---"


def test_room_share_sends_runs_to_rooms_nobody_completed():
    import random
    from collections import Counter

    from dkl_agents.goexplore.archive import Archive, Entry
    from dkl_agents.goexplore.config import SelectionConfig

    archive = Archive(bonus_maps={0x2F: 0, 0x23: 1})
    keys = [CellKey(0x0B, c, 5, 0b01, 0, 0) for c in range(200)]  # room 0x2F done (bit 0)
    keys += [CellKey(0x2F, c, 3, 0, 0, 0) for c in range(10)]
    keys += [CellKey(0x23, c, 3, 0b01, 0, 0) for c in range(5)]  # room 0x23 never completed
    for key in keys:
        archive.entries[key] = Entry(key, [], b"", 0, 0)
    config = SelectionConfig(room_share=0.5)
    picks = Counter(e.key.map_id for e in archive.select(random.Random(1), 64, 0, config, 0x0B))
    assert picks[0x23] == 32  # the open room gets the share
    assert picks[0x0B] + picks[0x2F] == 32
