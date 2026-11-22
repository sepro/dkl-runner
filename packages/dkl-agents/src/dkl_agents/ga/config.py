"""GA configuration (spec Phase 3, Section 7)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field

from dkl_core.config import StrictModel
from dkl_core.env.config import EnvConfig, ParallelConfig, RecorderConfig


class GenomeConfig(StrictModel):
    actions: list[int] = [0, 1, 2, 3, 4, 5, 6, 7]  # IDs in the env action set
    hold_min: int = Field(default=2, ge=1)
    hold_max: int = Field(default=16, ge=1)
    initial_length: int = 50
    max_length: int = 2000


class FitnessConfig(StrictModel):
    finish_bonus: float = 10_000.0
    time_weight: float = 0.5  # per frame to reach max X (or the exit, if finished)
    # Finished runs score this X instead of their own max X. The exit pose varies by a few
    # pixels, and without a fixed value a slower run that ends a bit further right can win.
    finish_x: float = 4_000.0


class MutationConfig(StrictModel):
    change_action: float = 0.05  # per gene
    change_hold: float = 0.05  # per gene
    hold_delta: int = 4
    insert: float = 0.02  # per genome
    delete: float = 0.02  # per genome
    extend: float = 0.3  # per genome, if the run used the whole genome
    extend_genes: int = 10
    focus_window: int = 20  # genes before the stop gene
    focus_factor: float = 4.0
    # Measured in Phase 3: 0.25 gave ~5 mutations per child in the part of the genome that
    # already works (250 genes), so most children died early and the obstacle was rarely tried.
    calm_factor: float = 0.02
    always_focus_mutation: bool = True  # every child changes at least one gene near the stop
    # Stall boost: after this many generations without a better best run, double the
    # mutation rates near the failure point and widen the focus window (until it improves).
    stall_boost_after: int = 10
    stall_boost: float = 2.0
    # For a parent that finished, the stop gene is the exit, so a focus window there can only
    # change the last few frames. Put the window at a random point instead: time can be saved
    # anywhere along the route. The stall boost is not used for these parents, because more
    # mutations in the calm part mostly break a route that already works.
    # Tried at gen 246: finishing runs fell from ~35 to ~6 per generation, so it is off.
    random_focus_when_finished: bool = False


class EvolutionConfig(StrictModel):
    population: int = 100
    elite: int = 5
    tournament: int = 4
    # One-point crossover joins two timelines at the same gene index; between unrelated
    # genomes the second half rarely fits. Measured in Phase 3: 0.5 was too destructive.
    crossover_rate: float = 0.2
    max_generations: int = 2000
    stall_generations: int = 50  # stop when complete and no improvement for this long
    seed: int = 0


class GAConfig(StrictModel):
    experiment_id: str
    env: EnvConfig = EnvConfig()
    parallel: ParallelConfig = ParallelConfig()
    recorder: RecorderConfig = RecorderConfig(capture_sprites=True)
    genome: GenomeConfig = GenomeConfig()
    fitness: FitnessConfig = FitnessConfig()
    mutation: MutationConfig = MutationConfig()
    evolution: EvolutionConfig = EvolutionConfig()
    movie_every: int = 1  # render the best run of every N-th generation
    prefix_cache: bool = True  # start children from cached parent states (Section 7.5)

    @classmethod
    def load(cls, path: Path, overrides: list[str] | None = None) -> GAConfig:
        data = yaml.safe_load(path.read_text()) or {}
        for override in overrides or []:
            key, _, raw = override.partition("=")
            target = data
            *parents, leaf = key.split(".")
            for part in parents:
                target = target.setdefault(part, {})
            target[leaf] = yaml.safe_load(raw)
        return cls.model_validate(data)
