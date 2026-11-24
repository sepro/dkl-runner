"""GA polish of the best Go-Explore route (spec Phase 5, Section 7.5).

Usage:
    uv run dkl-polish-goexplore configs/goexplore/jungle_jaunt.yaml --mask 3
    uv run dkl-polish-goexplore configs/goexplore/jungle_jaunt.yaml --mask 3 --generations 100

The GA starts from the best finished route of one finish category and evolves it toward fewer
level frames. Category = bonus mask | KONG letters << 2: 3 = both bonus rooms without letters,
63 = both bonus rooms and all four letters (see `archive.category`). Every child is played
from the level start, so each finish is a complete route. The polish writes back to the
Go-Explore run folder:

  archive.pkl, finishes.json   cells reached faster and faster finishes (spec 7.5 step 3)
  polish/mask<m>/state.json    population and random state (resumable)
  polish/mask<m>/metrics.jsonl one line per generation
  polish/mask<m>/generations.jsonl  the best `record_top` runs of each generation (with genes)

Do not run it while dkl-train-goexplore writes to the same run folder.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import time
from dataclasses import dataclass
from pathlib import Path

from dkl_core import paths

from . import train as goexplore_train
from .archive import Archive, category, describe, rank_key, with_archive_maps
from .config import GoExploreConfig, PolishConfig
from .runner import CellKey, Gene, Runner, RunResult

EDITS = ("shorten", "hold", "action", "delete", "insert")


@dataclass
class Child:
    genes: list[Gene]
    finished: bool = False
    bonus_mask: int = 0
    frames: int = 1 << 30
    letters: int = 0

    def rank(self) -> tuple[int, int, int, int]:
        return rank_key(self.finished, self.bonus_mask, self.frames, self.letters)


# --- worker side ----------------------------------------------------------------------------


def _evaluate(args: tuple[list[list[Gene]], dict[CellKey, int]]) -> list[RunResult]:
    genomes, best_frames = args
    runner = goexplore_train._runner
    assert runner is not None
    return [
        runner.run(None, [], 0, 0, genes, best_frames, stop_at_budget=False) for genes in genomes
    ]


# --- operators -------------------------------------------------------------------------------


def mutate(
    rng: random.Random, genes: list[Gene], actions: list[int], config: PolishConfig
) -> list[Gene]:
    """1 to max_edits edits inside one window at a random point of the route."""
    out = list(genes)
    start = rng.randrange(len(out))
    names = list(config.weights)
    weights = [config.weights[name] for name in names]
    for _ in range(rng.randint(1, config.max_edits)):
        if not out:
            break
        index = min(len(out) - 1, start + rng.randrange(config.window))
        action, hold = out[index]
        edit = rng.choices(names, weights=weights)[0]
        if edit == "shorten":
            out[index] = (action, max(1, hold - rng.randint(1, config.hold_delta)))
        elif edit == "hold":
            delta = rng.choice([d for d in range(-config.hold_delta, config.hold_delta + 1) if d])
            out[index] = (action, max(1, hold + delta))
        elif edit == "action":
            out[index] = (rng.choice([a for a in actions if a != action] or [action]), hold)
        elif edit == "delete" and len(out) > 1:
            del out[index]
        elif edit == "insert":
            out.insert(index, (rng.choice(actions), rng.randint(1, config.hold_delta * 2)))
    return out


def tournament(rng: random.Random, population: list[Child], size: int) -> Child:
    return max(rng.sample(population, min(size, len(population))), key=Child.rank)


# --- trainer ---------------------------------------------------------------------------------


class Polisher:
    def __init__(self, config: GoExploreConfig, mask: int) -> None:
        self.config = config
        self.settings = config.polish
        self.mask = mask
        self.run_folder = paths.run_dir(config.experiment_id)
        self.folder = self.run_folder / "polish" / f"mask{mask}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.archive = Archive.load(self.run_folder / "archive.pkl")
        status = json.loads((self.run_folder / "status.json").read_text())
        self.archive_iteration = status["iteration"]  # found_iteration for new polish cells
        self.rng = random.Random(config.seed * 1000 + mask)
        self.generation = 0
        self.stall = 0
        self.population: list[Child] = []
        self.verifier: Runner | None = None

    # --- persistence ---------------------------------------------------------------------

    def start(self) -> None:
        state_path = self.folder / "state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            self.generation = state["generation"] + 1
            self.stall = state["stall"]
            self.rng.setstate(goexplore_train._tuple_state(state["rng"]))
            self.population = [
                Child(
                    [(a, h) for a, h in c["genes"]],
                    c["finished"],
                    c["mask"],
                    c["frames"],
                    c.get("letters", 0),
                )
                for c in state["population"]
            ]
            return
        finish = self.archive.finishes.get(self.mask)
        if finish is None:
            raise SystemExit(f"no finished route in category {self.mask} in the archive")
        genes = [(int(a), int(h)) for a, h in finish.genes]
        seed = Child(genes, True, finish.bonus_mask, finish.frames, finish.letters)
        self.population = [seed]
        print(f"seed: {describe(self.mask)}, {finish.frames} frames, {len(seed.genes)} genes")

    def checkpoint(self) -> None:
        self.archive.save(self.run_folder / "archive.pkl")
        goexplore_train.write_finishes(self.archive, self.run_folder)
        state = {
            "generation": self.generation,
            "stall": self.stall,
            "rng": self.rng.getstate(),
            "population": [
                {
                    "genes": c.genes,
                    "finished": c.finished,
                    "mask": c.bonus_mask,
                    "frames": c.frames,
                    "letters": c.letters,
                }
                for c in self.population
            ],
        }
        (self.folder / "state.json").write_text(json.dumps(state))

    # --- one generation --------------------------------------------------------------------

    def children(self) -> list[Child]:
        actions = self.config.explore.actions
        count = self.settings.population - min(self.settings.elite, len(self.population))
        children = []
        for _ in range(count):
            parent = tournament(self.rng, self.population, self.settings.tournament)
            children.append(Child(mutate(self.rng, parent.genes, actions, self.settings)))
        return children

    def step(self, pool) -> dict:
        started = time.perf_counter()
        elites = sorted(self.population, key=Child.rank, reverse=True)[: self.settings.elite]
        children = self.children()
        workers = max(1, self.config.workers)
        batches = [children[i::workers] for i in range(workers)]
        best_frames = self.archive.best_frames()
        outputs = pool.map(_evaluate, [([c.genes for c in b], best_frames) for b in batches])
        results: list[RunResult] = [None] * len(children)  # type: ignore[list-item]
        for worker, batch_results in enumerate(outputs):
            for index, result in enumerate(batch_results):
                results[worker + index * workers] = result

        previous_best = elites[0].rank()
        new_cells = faster_cells = finished = 0
        for child, result in zip(children, results, strict=True):
            # Merge in job order, so the archive is reproducible.
            for arrival in result.arrivals:
                change = self.archive.add(arrival, self.archive_iteration, None)
                new_cells += change == "new"
                faster_cells += change == "faster"
            child.finished, child.bonus_mask, child.frames, child.letters = (
                result.finished,
                result.bonus_mask,
                result.frames,
                result.letters,
            )
            if result.finished:
                finished += 1
                child.genes = result.genes  # cut at the finish frame
                self.add_finish(child)
        self.population = elites + children
        best = max(self.population, key=Child.rank)
        self.stall = 0 if best.rank() > previous_best else self.stall + 1
        self.record_top()
        return {
            "generation": self.generation,
            "best_mask": best.bonus_mask,
            "best_letters": best.letters,
            "best_frames": best.frames,
            "best_finished": best.finished,
            "finished": finished,
            "finished_target": sum(
                c.finished and category(c.bonus_mask, c.letters) == self.mask for c in children
            ),
            "new_cells": new_cells,
            "faster_cells": faster_cells,
            "finish_frames": {str(m): f.frames for m, f in sorted(self.archive.finishes.items())},
            "stall": self.stall,
            "seconds": round(time.perf_counter() - started, 2),
        }

    def record_top(self) -> None:
        """generations.jsonl: the best runs of this generation with their genes, for movies."""
        top = sorted(self.population, key=Child.rank, reverse=True)[: self.settings.record_top]
        row = {
            "generation": self.generation,
            "top": [
                {
                    "rank": rank,
                    "finished": c.finished,
                    "bonus_mask": c.bonus_mask,
                    "letters": c.letters,
                    "frames": c.frames,
                    "genes": c.genes,
                }
                for rank, c in enumerate(top)
            ],
        }
        with (self.folder / "generations.jsonl").open("a") as file:
            file.write(json.dumps(row) + "\n")

    def add_finish(self, child: Child) -> None:
        if not self.archive.is_new_finish(child.bonus_mask, child.frames, child.letters):
            return
        # The child already ran from the level start; this second play is a determinism check.
        if self.verifier is None:
            self.verifier = Runner(self.config.level, self.config.cell, 1 << 30)
        replay = self.verifier.run(
            None, [], 0, 0, child.genes, {}, stop_at_budget=False, record_arrivals=False
        )
        if not (
            replay.finished
            and replay.frames == child.frames
            and replay.bonus_mask == child.bonus_mask
            and replay.letters == child.letters
        ):
            print(f"WARNING: polished route does not replay: {replay.stop} at {replay.frames}")
            return
        self.archive.add_finish(
            child.bonus_mask, child.frames, child.genes, self.archive_iteration, child.letters
        )

    def run(self, max_generations: int | None) -> None:
        self.start()
        limit = max_generations if max_generations is not None else self.settings.max_generations
        context = mp.get_context("fork")
        with context.Pool(
            self.config.workers,
            initializer=goexplore_train._init_worker,
            initargs=(self.config,),
        ) as pool:
            while self.generation < limit:
                row = self.step(pool)
                with (self.folder / "metrics.jsonl").open("a") as file:
                    file.write(json.dumps(row) + "\n")
                finishes = goexplore_train.finish_summary(row["finish_frames"])
                best = describe(category(row["best_mask"], row["best_letters"]))
                print(
                    f"gen {row['generation']:4d}  best {best}"
                    f":{row['best_frames']}  "
                    f"finished {row['finished']:2d} (target {row['finished_target']:2d})  "
                    f"cells +{row['new_cells']} faster {row['faster_cells']:3d}  "
                    f"archive {finishes}  stall {row['stall']}  {row['seconds']:.1f}s",
                    flush=True,
                )
                stalled = self.stall >= self.settings.stall_generations
                last = stalled or self.generation == limit - 1
                # The state names the last completed generation; a resume starts after it.
                if self.generation % 10 == 0 or last:
                    self.checkpoint()
                if stalled:
                    print(f"stop: {self.stall} generations without a new best")
                if last:
                    break
                self.generation += 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--mask", type=int, default=3, help="finish category of the seed route (see above)"
    )
    parser.add_argument("--set", action="append", default=[], help="override, e.g. workers=4")
    parser.add_argument("--generations", type=int, help="stop before this generation number")
    args = parser.parse_args()
    config = with_archive_maps(GoExploreConfig.load(args.config, args.set))
    Polisher(config, args.mask).run(args.generations)


if __name__ == "__main__":
    main()
