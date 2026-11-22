"""Genomes, fitness and the evolution operators (spec Phase 3, Sections 7.1 to 7.4)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import accumulate

from dkl_agents.ga.config import FitnessConfig, GenomeConfig, MutationConfig
from dkl_core.env.observer import EpisodeResult

Gene = tuple[int, int]  # (action ID, hold frames)


@dataclass
class Individual:
    genes: list[Gene]
    individual_id: int
    parents: tuple[int, ...] = ()
    result: EpisodeResult | None = None
    fitness: float = float("-inf")
    stop_gene: int = 0  # gene that was active when the run stopped
    used_all: bool = False  # the run went past the last gene
    tags: list[str] = field(default_factory=list)


def random_gene(rng: random.Random, config: GenomeConfig) -> Gene:
    return rng.choice(config.actions), rng.randint(config.hold_min, config.hold_max)


def random_genome(rng: random.Random, config: GenomeConfig) -> list[Gene]:
    return [random_gene(rng, config) for _ in range(config.initial_length)]


def fitness(result: EpisodeResult, config: FitnessConfig) -> float:
    if result.success:
        # Once the level is done, only the time to the exit matters.
        return config.finish_bonus + config.finish_x - config.time_weight * result.frames
    # "Frames to max X", not total frames: the frames after the last progress don't count.
    return result.max_x - config.time_weight * result.max_x_frame


def locate_stop(genes: list[Gene], frames: int) -> tuple[int, bool]:
    """Index of the gene active at `frames`, and whether the run outlived the genome."""
    ends = list(accumulate(hold for _, hold in genes))
    for index, end in enumerate(ends):
        if frames <= end:
            return index, False
    return len(genes) - 1, True


def crossover(rng: random.Random, a: list[Gene], b: list[Gene]) -> list[Gene]:
    """One-point crossover at the same gene index in both parents."""
    point = rng.randint(1, max(1, min(len(a), len(b)) - 1))
    return a[:point] + b[point:]


def mutate(
    rng: random.Random,
    genes: list[Gene],
    stop_gene: int,
    used_all: bool,
    genome: GenomeConfig,
    config: MutationConfig,
) -> list[Gene]:
    """Mutate, with higher rates near the gene where the parent's run failed (focus rule).

    The genes well before the stop point brought the run this far, so they mostly stay;
    the genes around the stop point caused the failure, so they change most.
    """
    out: list[Gene] = []
    focus_start = max(0, stop_gene - config.focus_window)
    for index, (action, hold) in enumerate(genes):
        factor = config.focus_factor if index >= focus_start else config.calm_factor
        if rng.random() < config.change_action * factor:
            action = rng.choice(genome.actions)
        if rng.random() < config.change_hold * factor:
            hold += rng.randint(-config.hold_delta, config.hold_delta)
            hold = min(genome.hold_max, max(genome.hold_min, hold))
        out.append((action, hold))
    if rng.random() < config.insert and out:
        position = rng.randint(focus_start, len(out))
        out.insert(position, random_gene(rng, genome))
    if rng.random() < config.delete and len(out) > 1:
        position = rng.randint(min(focus_start, len(out) - 1), len(out) - 1)
        del out[position]
    if used_all and rng.random() < config.extend:
        out.extend(random_gene(rng, genome) for _ in range(config.extend_genes))
    if config.always_focus_mutation and out == genes:
        # No change happened: change one gene in the focus window, so no evaluation is spent
        # on an exact copy of the parent.
        position = rng.randint(min(focus_start, len(out) - 1), min(stop_gene, len(out) - 1))
        action, hold = out[position]
        if rng.random() < 0.5:
            out[position] = (
                rng.choice([a for a in genome.actions if a != action] or [action]),
                hold,
            )
        else:
            delta = rng.choice([d for d in range(-config.hold_delta, config.hold_delta + 1) if d])
            out[position] = (action, min(genome.hold_max, max(genome.hold_min, hold + delta)))
    return out[: genome.max_length]


def tournament(rng: random.Random, population: list[Individual], size: int) -> Individual:
    return max(rng.sample(population, min(size, len(population))), key=lambda i: i.fitness)
