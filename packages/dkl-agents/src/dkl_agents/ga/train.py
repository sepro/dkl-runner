"""Train the GA (spec Phase 3, Section 7.3).

Usage: uv run dkl-train-ga configs/ga/jungle_jaunt.yaml [--set evolution.population=64]

Writes to data/runs/<experiment_id>/:
  config.yaml, run.json, status.json (live), population.json (resume point)
  metrics/gen_XXXX.parquet     one row per generation
  actions/gen_XXXX.parquet     every genome with its result
  replays/gen_XXXX_wYY.parquet replay frames of every run (with sprites)
  best/replays/gen_XXXX_w99.parquet  the best run of each generation, recorded again
A stopped run resumes from population.json when started again with the same config.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from functools import partial
from pathlib import Path

import polars as pl

from dkl_agents.ga.config import GAConfig
from dkl_agents.ga.genome import (
    Individual,
    crossover,
    fitness,
    locate_stop,
    mutate,
    random_genome,
    tournament,
)
from dkl_core import paths
from dkl_core.env import DKLEnv, EpisodeContext, Job, WorkerPool, run_sequence
from dkl_core.observers import EpisodeLog, ReplayRecorder
from dkl_core.runs import finish_run, start_run

BEST_WORKER_ID = 99


def make_env(worker_id: int, config: GAConfig, run_folder: Path) -> DKLEnv:
    observers = [
        EpisodeLog(run_folder),
        ReplayRecorder(
            run_folder,
            record_every=config.recorder.record_every,
            capture_sprites=config.recorder.capture_sprites,
            worker_id=worker_id,
        ),
    ]
    return DKLEnv(
        config.env, observers=observers, experiment_id=config.experiment_id, worker_id=worker_id
    )


class GATrainer:
    def __init__(self, config: GAConfig, run_folder: Path) -> None:
        self.config = config
        self.folder = run_folder
        self.rng = random.Random(config.evolution.seed)
        self.next_id = 0
        self.generation = 0
        self.population: list[Individual] = []
        self.best_ever: Individual | None = None
        self.best_ever_generation = 0
        self.history: list[dict] = []
        self.best_env: DKLEnv | None = None

    # --- population ------------------------------------------------------------------------

    def _new_id(self) -> int:
        self.next_id += 1
        return self.next_id - 1

    def initial_population(self) -> list[Individual]:
        return [
            Individual(random_genome(self.rng, self.config.genome), self._new_id())
            for _ in range(self.config.evolution.population)
        ]

    def mutation_config(self):
        """The mutation settings, boosted while the best run is stalled."""
        mutation = self.config.mutation
        stalled = self.generation - self.best_ever_generation
        if stalled < mutation.stall_boost_after:
            return mutation
        boost = mutation.stall_boost
        return mutation.model_copy(
            update={
                "change_action": mutation.change_action * boost,
                "change_hold": mutation.change_hold * boost,
                "insert": min(1.0, mutation.insert * boost),
                "delete": min(1.0, mutation.delete * boost),
                "focus_window": int(mutation.focus_window * boost),
            }
        )

    def next_population(self) -> list[Individual]:
        evolution, ranked = self.config.evolution, self.ranked()
        mutation = self.mutation_config()
        base_mutation = self.config.mutation
        children = [
            Individual(list(p.genes), self._new_id(), (p.individual_id,), tags=["elite"])
            for p in ranked[: evolution.elite]
        ]
        while len(children) < evolution.population:
            mother = tournament(self.rng, ranked, evolution.tournament)
            if self.rng.random() < evolution.crossover_rate:
                father = tournament(self.rng, ranked, evolution.tournament)
                genes = crossover(self.rng, mother.genes, father.genes)
                parents = (mother.individual_id, father.individual_id)
            else:
                genes, parents = list(mother.genes), (mother.individual_id,)
            finished = mother.result is not None and mother.result.success
            if finished and base_mutation.random_focus_when_finished:
                focus_gene = self.rng.randint(0, mother.stop_gene)
                genes = mutate(
                    self.rng, genes, focus_gene, False, self.config.genome, base_mutation
                )
            else:
                genes = mutate(
                    self.rng,
                    genes,
                    mother.stop_gene,
                    mother.used_all,
                    self.config.genome,
                    mutation,
                )
            children.append(Individual(genes, self._new_id(), parents))
        return children

    def ranked(self) -> list[Individual]:
        return sorted(self.population, key=lambda i: i.fitness, reverse=True)

    # --- evaluation ------------------------------------------------------------------------

    def evaluate(self, pool: WorkerPool) -> None:
        jobs = [
            Job(
                EpisodeContext(
                    experiment_id=self.config.experiment_id,
                    episode_id=self.generation * 100_000 + i,
                    generation=self.generation,
                    individual_id=ind.individual_id,
                    save_state=self.config.env.save_state,
                ),
                genes=ind.genes,
            )
            for i, ind in enumerate(self.population)
        ]
        for ind, result in zip(self.population, pool.run(jobs), strict=True):
            ind.result = result
            ind.fitness = fitness(result, self.config.fitness)
            ind.stop_gene, ind.used_all = locate_stop(ind.genes, result.frames)

    def record_best(self) -> Individual:
        """Run the generation's best genome again in this process, with sprite capture."""
        best = self.ranked()[0]
        if self.best_env is None:
            recorder = ReplayRecorder(
                self.folder / "best",
                record_every=self.config.recorder.record_every,
                capture_sprites=True,
                worker_id=BEST_WORKER_ID,
            )
            self.best_env = DKLEnv(self.config.env, observers=[recorder])
        context = EpisodeContext(
            experiment_id=self.config.experiment_id,
            episode_id=self.generation,
            generation=self.generation,
            individual_id=best.individual_id,
        )
        result = run_sequence(self.best_env, best.genes, context)
        assert result == best.result, "replay differs from the evaluation (determinism)"
        self.best_env.observers[0].close()  # write best/replays/gen_XXXX now
        return best

    # --- logging ---------------------------------------------------------------------------

    def log_generation(self, seconds: float, best: Individual) -> dict:
        results = [i.result for i in self.population if i.result]
        stops: dict[str, int] = {}
        for r in results:
            stops[str(r.stop)] = stops.get(str(r.stop), 0) + 1
        max_xs = sorted(r.max_x for r in results)
        fitnesses = [i.fitness for i in self.population]
        assert best.result is not None
        row = {
            "generation": self.generation,
            "best_fitness": best.fitness,
            "mean_fitness": sum(fitnesses) / len(fitnesses),
            "best_max_x": best.result.max_x,
            "median_max_x": max_xs[len(max_xs) // 2],
            "completed": sum(1 for r in results if r.success),
            "best_frames": best.result.frames,
            "best_stop": best.result.stop,
            "best_genes": len(best.genes),
            "mean_genes": sum(len(i.genes) for i in self.population) / len(self.population),
            "seconds": seconds,
            "frames_evaluated": sum(r.frames for r in results),
        } | {f"stop_{k}": v for k, v in sorted(stops.items())}
        self.history.append(row)
        metrics_dir = self.folder / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        tmp = metrics_dir / f"gen_{self.generation:04d}.tmp.parquet"
        pl.DataFrame([row]).write_parquet(tmp)
        tmp.replace(metrics_dir / f"gen_{self.generation:04d}.parquet")

        actions_dir = self.folder / "actions"
        actions_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            [
                {
                    "generation": self.generation,
                    "individual_id": i.individual_id,
                    "parents": list(i.parents),
                    "elite": "elite" in i.tags,
                    "actions": [a for a, _ in i.genes],
                    "holds": [h for _, h in i.genes],
                    "fitness": i.fitness,
                    "max_x": i.result.max_x if i.result else None,
                    "stop": i.result.stop if i.result else None,
                    "frames": i.result.frames if i.result else None,
                    "save_state": self.config.env.save_state,
                }
                for i in self.population
            ]
        ).write_parquet(actions_dir / f"gen_{self.generation:04d}.parquet")
        return row

    def save_resume_point(self) -> None:
        state = {
            "generation": self.generation + 1,
            "next_id": self.next_id,
            "rng": list(self.rng.getstate()[1]) + [self.rng.getstate()[0]],
            "population": [
                {
                    "id": i.individual_id,
                    "parents": list(i.parents),
                    "genes": i.genes,
                    "tags": i.tags,
                }
                for i in self.next_population_cache
            ],
            "best_ever_generation": self.best_ever_generation,
        }
        tmp = self.folder / "population.json.tmp"
        tmp.write_text(json.dumps(state))
        tmp.replace(self.folder / "population.json")

    def load_resume_point(self) -> bool:
        path = self.folder / "population.json"
        if not path.exists():
            return False
        state = json.loads(path.read_text())
        self.generation = state["generation"]
        self.next_id = state["next_id"]
        *internal, version = state["rng"]
        self.rng.setstate((version, tuple(internal), None))
        self.population = [
            Individual([tuple(g) for g in p["genes"]], p["id"], tuple(p["parents"]), tags=p["tags"])
            for p in state["population"]
        ]
        self.best_ever_generation = state["best_ever_generation"]
        metrics = sorted((self.folder / "metrics").glob("gen_*.parquet"))
        self.history = [pl.read_parquet(m).to_dicts()[0] for m in metrics if ".tmp" not in m.name]
        return True

    def write_status(self, row: dict, done: str | None = None) -> None:
        status = {"latest": row, "generations": len(self.history), "done": done}
        (self.folder / "status.json").write_text(json.dumps(status, indent=1, default=str))

    # --- main loop -------------------------------------------------------------------------

    def run(self, pool: WorkerPool, max_generations: int | None = None) -> str:
        evolution = self.config.evolution
        if not self.load_resume_point():
            self.population = self.initial_population()
        limit = max_generations or evolution.max_generations
        stop_reason = "max_generations"
        best_fitness = max((h["best_fitness"] for h in self.history), default=float("-inf"))
        while self.generation < limit:
            started = time.perf_counter()
            self.evaluate(pool)
            best = self.record_best()
            row = self.log_generation(time.perf_counter() - started, best)
            if best.fitness > best_fitness + 1e-9:
                best_fitness, self.best_ever_generation = best.fitness, self.generation
            print(
                f"gen {self.generation:4d}  best {row['best_fitness']:9.1f}  "
                f"max_x {row['best_max_x']:6.0f}  median {row['median_max_x']:6.0f}  "
                f"done {row['completed']:3d}  {row['seconds']:5.1f}s",
                flush=True,
            )
            completed_ever = any(h["completed"] for h in self.history)
            stalled = self.generation - self.best_ever_generation >= evolution.stall_generations
            self.next_population_cache = self.next_population()
            self.save_resume_point()
            self.write_status(row)
            if completed_ever and stalled:
                stop_reason = "complete_and_stalled"
                break
            self.population = self.next_population_cache
            self.generation += 1
        self.write_status(self.history[-1], done=stop_reason)
        if self.best_env is not None:
            self.best_env.close()
        return stop_reason


def rerecord(config: GAConfig, folder: Path, generations: list[int] | None, all_runs: bool) -> None:
    """Record runs again from their saved genomes (the emulator is deterministic).

    all_runs = False: the best run of each generation -> best/replays/
    all_runs = True: every run of the generation -> replays/ (replaces the old files)
    """
    files = sorted((folder / "actions").glob("gen_*.parquet"))
    for path in files:
        table = pl.read_parquet(path)
        generation = int(table["generation"][0])
        if generations is not None and generation not in generations:
            continue
        rows = table.sort("fitness", descending=True).to_dicts()
        if not all_runs:
            rows = rows[:1]
        target = folder / ("replays" if all_runs else "best")
        worker = 0 if all_runs else BEST_WORKER_ID
        for old in (target / "replays" if not all_runs else target).glob(
            f"gen_{generation:04d}_w*.parquet"
        ):
            old.unlink()
        recorder = ReplayRecorder(
            folder if all_runs else folder / "best",
            record_every=config.recorder.record_every,
            capture_sprites=True,
            worker_id=worker,
        )
        env = DKLEnv(config.env, observers=[recorder])
        for row in rows:
            context = EpisodeContext(
                experiment_id=config.experiment_id,
                episode_id=generation
                if not all_runs
                else generation * 100_000 + row["individual_id"],
                generation=generation,
                individual_id=row["individual_id"],
            )
            run_sequence(env, list(zip(row["actions"], row["holds"], strict=True)), context)
        recorder.close()
        env.close()
        print(f"generation {generation}: recorded {len(rows)} run(s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--set", action="append", default=[], help="override, e.g. evolution.population=64"
    )
    parser.add_argument("--generations", type=int, help="stop after this generation number")
    parser.add_argument("--rerecord-best", action="store_true", help="record best runs again")
    parser.add_argument("--rerecord-all", type=int, nargs="*", help="record all runs of these gens")
    args = parser.parse_args()

    config = GAConfig.load(args.config, args.set)
    if args.rerecord_best or args.rerecord_all is not None:
        folder = paths.run_dir(config.experiment_id)
        if args.rerecord_best:
            rerecord(config, folder, None, all_runs=False)
        if args.rerecord_all:
            rerecord(config, folder, args.rerecord_all, all_runs=True)
        return
    folder = start_run(config)
    trainer = GATrainer(config, folder)
    factory = partial(make_env, config=config, run_folder=folder)
    with WorkerPool(factory, config.parallel.workers, prefix_cache=config.prefix_cache) as pool:
        reason = trainer.run(pool, args.generations)
    finish_run(folder)
    print(f"stopped: {reason} -> {folder}")


if __name__ == "__main__":
    main()
