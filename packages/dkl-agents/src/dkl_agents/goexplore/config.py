"""Go-Explore configuration (spec Phase 5, Section 7)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field

from dkl_core.config import StrictModel


class CellConfig(StrictModel):
    width: int = 32  # px, one metatile
    height: int = 32


class LevelConfig(StrictModel):
    save_state: str = "jj_start_dk"
    main_map: int = 0x01
    # Bonus map ID -> bit in the bonus mask. A return from that map to the main map sets the bit.
    bonus_maps: dict[int, int] = {0x28: 0, 0x33: 1}


class ExploreConfig(StrictModel):
    actions: list[int] = [0, 1, 2, 3, 4, 5, 6, 7]  # IDs in the default action set
    budget_genes: int = 50  # S11: genes per exploration run
    hold_min: int = Field(default=2, ge=1)
    hold_max: int = Field(default=16, ge=1)
    # Random play that changes the action every gene only shakes in place; repeating the
    # previous action most of the time gives runs that actually travel.
    repeat_probability: float = 0.9
    no_new_cell_frames: int = 300  # S06 (Phase 5 form)


class SelectionConfig(StrictModel):
    front_bonus: float = 3.0  # weight factor for cells that recently found new cells
    front_window: int = 5  # iterations
    # Extra weight for cells with more bonus bits: those routes are rare and slower, so
    # without help they get few runs compared to the many plain cells around them.
    bonus_bit_weight: float = 2.0
    # The same for each KONG letter in the cell key. 1.0 = letters get no extra exploration.
    letter_weight: float = 1.0


class SeedConfig(StrictModel):
    # Action list (genes) that seeds the archive, e.g. the best GA genome. Empty: one random run.
    ga_population: str | None = "ga_jj_001"  # run folder with population.json (elite 0 = best)


class PolishConfig(StrictModel):
    """GA polish of a finished route (spec Phase 5, Section 7.5)."""

    population: int = Field(default=56, ge=2)  # a multiple of the worker count fills the pool
    elite: int = Field(default=4, ge=1)
    tournament: int = Field(default=3, ge=1)
    # Each child gets 1 to max_edits small edits in one window at a random point. A route is
    # open-loop, so an edit changes everything after it; few, local edits keep most children
    # on a route that still finishes (Phase 3: spread-out mutations broke most finished runs).
    max_edits: int = Field(default=3, ge=1)
    window: int = Field(default=12, ge=1)  # genes
    hold_delta: int = Field(default=4, ge=1)
    # Edit weights: shorter holds and deleted genes save frames directly.
    weights: dict[str, float] = {
        "shorten": 0.35,
        "hold": 0.2,
        "action": 0.2,
        "delete": 0.15,
        "insert": 0.1,
    }
    max_generations: int = 1000
    stall_generations: int = 50  # spec 7.5 step 4
    record_top: int = Field(default=5, ge=0)  # best runs per generation kept for movies


class GoExploreConfig(StrictModel):
    experiment_id: str
    level: LevelConfig = LevelConfig()
    cell: CellConfig = CellConfig()
    explore: ExploreConfig = ExploreConfig()
    selection: SelectionConfig = SelectionConfig()
    seed_route: SeedConfig = SeedConfig()
    polish: PolishConfig = PolishConfig()
    runs_per_iteration: int = 64
    workers: int = 2
    max_iterations: int = 1000
    checkpoint_every: int = 10  # iterations
    seed: int = 0

    @classmethod
    def load(cls, path: Path, overrides: list[str] | None = None) -> GoExploreConfig:
        data = yaml.safe_load(path.read_text()) or {}
        for override in overrides or []:
            key, _, raw = override.partition("=")
            target = data
            *parents, leaf = key.split(".")
            for part in parents:
                target = target.setdefault(part, {})
            target[leaf] = yaml.safe_load(raw)
        return cls.model_validate(data)
