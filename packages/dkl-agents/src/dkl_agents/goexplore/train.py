"""Go-Explore on Jungle Jaunt with the bonus rooms (spec Phase 5, Track A).

Usage:
    uv run dkl-train-goexplore configs/goexplore/jungle_jaunt.yaml
    uv run dkl-train-goexplore configs/goexplore/jungle_jaunt.yaml --iterations 50

The run folder (data/runs/<experiment_id>) gets archive.pkl (checkpoint, resumable),
metrics.jsonl (one line per iteration), finishes.json (best route per bonus mask) and status.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import time
import zlib
from collections import Counter
from pathlib import Path

from dkl_core import paths

from .archive import (
    POOL_SQUARE,
    Archive,
    Entry,
    Finish,
    category,
    chart_score,
    describe,
    rank_key,
    split_category,
)
from .climb import NO_MEMORY, Memory
from .config import ExploreConfig, GoExploreConfig
from .runner import CellKey, Gene, Runner, RunResult

# --- worker side ----------------------------------------------------------------------------

_runner: Runner | None = None


def _init_worker(config: GoExploreConfig) -> None:
    global _runner
    _runner = Runner(config.level, config.cell, config.explore.no_new_cell_frames)


# state, genes, frames, mask, new genes, memory of the climb rules
Job = tuple[bytes | None, list[Gene], int, int, list[Gene], Memory]


def _run_batch(
    args: tuple[list[Job], dict[CellKey, int], dict[int, int]],
) -> list[RunResult]:
    # One call per worker per iteration: the best-frames table goes over once, not once per run.
    jobs, best_frames, bonus_maps = args
    assert _runner is not None
    _runner.bonus_maps = bonus_maps
    return [
        _runner.run(state, genes, frames, mask, new_genes, best_frames, start_climb=climb)
        for state, genes, frames, mask, new_genes, climb in jobs
    ]


# --- main side -------------------------------------------------------------------------------


def random_genes(rng: random.Random, config: ExploreConfig) -> list[Gene]:
    genes: list[Gene] = []
    action = rng.choice(config.actions)
    for _ in range(config.budget_genes):
        if genes and rng.random() >= config.repeat_probability:
            action = rng.choice(config.actions)
        genes.append((action, rng.randint(config.hold_min, config.hold_max)))
    return genes


def seed_genes(config: GoExploreConfig) -> list[Gene] | None:
    """The best finish of another Go-Explore run (route_from), or the best GA genome."""
    if config.seed_route.route_from:
        source = Archive.load(paths.run_dir(config.seed_route.route_from) / "archive.pkl")
        best = source.best_finish()
        return list(best.genes) if best else None
    if not config.seed_route.ga_population:
        return None
    population = paths.run_dir(config.seed_route.ga_population) / "population.json"
    if not population.exists():
        return None
    data = json.loads(population.read_text())
    return [(int(a), int(h)) for a, h in data["population"][0]["genes"]]


class GoExploreTrainer:
    def __init__(self, config: GoExploreConfig) -> None:
        self.config = config
        self.folder = paths.run_dir(config.experiment_id)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.archive = Archive(bonus_maps=dict(config.level.bonus_maps))
        if config.seed_route.route_from:  # keep the bits of the seed route's rooms
            source = Archive.load(paths.run_dir(config.seed_route.route_from) / "archive.pkl")
            self.archive.bonus_maps.update(source.bonus_maps)
        self.iteration = 0
        self.rng = random.Random(config.seed)
        self.verifier: Runner | None = None
        self.last_replay_path: frozenset = frozenset()  # squares of the last replays() run
        self.letters_known = 0  # KONG letters seen in any cell (see known_letters)

    # --- persistence ---------------------------------------------------------------------

    def resume(self) -> bool:
        archive_path, status_path = self.folder / "archive.pkl", self.folder / "status.json"
        if not archive_path.exists() or not status_path.exists():
            return False
        self.archive = Archive.load(archive_path)
        if not getattr(self.archive, "bonus_maps", None):  # archives pickled before the field
            self.archive.bonus_maps = dict(self.config.level.bonus_maps)
        status = json.loads(status_path.read_text())
        self.iteration = status["iteration"] + 1
        self.rng.setstate(_tuple_state(status["rng"]))
        self.drop_incomplete_finishes()
        return True

    def checkpoint(self) -> None:
        self.archive.save(self.folder / "archive.pkl")
        status = {"iteration": self.iteration, "rng": self.rng.getstate()}
        (self.folder / "status.json").write_text(json.dumps(status))
        write_finishes(self.archive, self.folder)

    def log(self, row: dict) -> None:
        with (self.folder / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(row) + "\n")

    # --- iterations ------------------------------------------------------------------------

    def seed(self, runner: Runner) -> None:
        """Iteration 0: play the seed route (or one random run) from the level start."""
        genes = seed_genes(self.config) or random_genes(self.rng, self.config.explore)
        started = time.perf_counter()
        runner.bonus_maps = dict(self.archive.bonus_maps)
        result = runner.run(None, [], 0, 0, genes, {}, stop_at_budget=False)
        self.merge([(None, result)], started)

    def step(self, pool) -> None:
        started = time.perf_counter()
        chosen = self.archive.select(
            self.rng,
            self.config.runs_per_iteration,
            self.iteration,
            self.config.selection,
            self.config.level.main_map,
        )
        jobs: list[Job] = [
            (
                zlib.decompress(entry.state),
                entry.genes,
                entry.frames,
                entry.key.bonus_mask,
                random_genes(self.rng, self.config.explore),
                getattr(entry, "climb", NO_MEMORY),  # archives pickled before the field
            )
            for entry in chosen
        ]
        workers = max(1, self.config.workers)
        batches = [jobs[i::workers] for i in range(workers)]
        best = self.archive.best_frames()
        maps = dict(self.archive.bonus_maps)
        outputs = pool.map(_run_batch, [(batch, best, maps) for batch in batches])
        # Put the results back in job order, so the merge (and the archive) is reproducible.
        results: list[RunResult] = [None] * len(jobs)  # type: ignore[list-item]
        for worker, batch_results in enumerate(outputs):
            for index, result in enumerate(batch_results):
                results[worker + index * workers] = result
        self.merge(list(zip(chosen, results, strict=True)), started)

    def merge(self, pairs: list[tuple[Entry | None, RunResult]], started: float) -> None:
        new = faster = 0
        stops: Counter[str] = Counter()
        frames_played = 0
        best_run: RunResult | None = None
        # Letters seen in this batch count as known before its finishes are judged.
        seen_letters = self.letters_known
        for _, result in pairs:
            for key in result.cells_seen:
                seen_letters |= key.letters
        if seen_letters != self.letters_known:
            self.letters_known = seen_letters
            self.drop_incomplete_finishes()
        for entry, result in pairs:
            stops[result.stop] += 1
            frames_played += result.frames - (entry.frames if entry else 0)
            found_new = False
            for arrival in result.arrivals:
                change = self.archive.add(arrival, self.iteration, entry.key if entry else None)
                new += change == "new"
                faster += change == "faster"
                found_new |= change == "new"
            for key in result.cells_seen:
                if key in self.archive.entries:
                    self.archive.entries[key].times_seen += 1
            if entry is not None:
                entry.times_chosen += 1
                if found_new:
                    entry.last_new_cell_iteration = self.iteration
            verified = None
            if result.finished and not self.counts_as_finish(result):
                result.finished = False  # skipped a known room: not a result (require_all_rooms)
                stops["S05-incomplete"] += 1
            cat = category(result.bonus_mask, result.letters)
            if result.finished and (
                self.is_new_finish(result) or self.archive.pool_wants(cat, result.frames)
            ):
                verified = self.replays(result)
                if verified:
                    finish = Finish(
                        result.bonus_mask, result.frames, list(result.genes), self.iteration,
                        result.letters,
                    )  # fmt: skip
                    self.archive.add_finish(
                        result.bonus_mask,
                        result.frames,
                        result.genes,
                        self.iteration,
                        result.letters,
                    )
                    if self.archive.add_to_pool(cat, finish, self.last_replay_path) == "new":
                        stops["pool-new"] += 1
            if (
                result.finished
                and verified is not False
                and (best_run is None or _rank(result) > _rank(best_run))
            ):
                best_run = result
        self.register_bonus_maps(pairs)
        if best_run is not None:
            self.log_iteration_best(best_run)
        self.log(self.metrics(new, faster, stops, frames_played, time.perf_counter() - started))

    def full_mask(self) -> int:
        return (1 << len(self.archive.bonus_maps)) - 1

    def known_letters(self) -> int:
        """Every KONG letter seen in any archive cell (bits 3 to 0 = K, O, N, G)."""
        letters = 0
        for key in self.archive.entries:
            letters |= key.letters
        return letters

    def is_complete(self, bonus_mask: int, letters: int) -> bool:
        level = self.config.level
        if level.require_all_rooms and bonus_mask != self.full_mask():
            return False
        known = self.letters_known
        return not level.require_all_letters or letters & known == known

    def counts_as_finish(self, result: RunResult) -> bool:
        return self.is_complete(result.bonus_mask, result.letters)

    def drop_incomplete_finishes(self) -> None:
        """Forget finishes that miss a known room or letter (after a discovery, or on resume)."""
        self.letters_known = self.known_letters()
        incomplete = [
            key
            for key, finish in self.archive.finishes.items()
            if not self.is_complete(finish.bonus_mask, finish.letters)
        ]
        for key in incomplete:
            del self.archive.finishes[key]

    def register_bonus_maps(self, pairs: list[tuple[Entry | None, RunResult]]) -> None:
        """Give each map seen for the first time the next free bonus bit (discover mode)."""
        if not self.config.level.discover_bonus_maps:
            return
        main, known = self.config.level.main_map, self.archive.bonus_maps
        seen = {key.map_id for _, result in pairs for key in result.cells_seen}
        for map_id in sorted(seen - {main} - set(known)):  # sorted: reproducible bits
            known[map_id] = len(known)
            print(
                f"NEW BONUS MAP 0x{map_id:02X} -> bit {known[map_id]} (iteration {self.iteration})",
                flush=True,
            )
        self.drop_incomplete_finishes()

    def log_iteration_best(self, result: RunResult) -> None:
        """The best finished run of this iteration, for the per-iteration movie."""
        row = {
            "iteration": self.iteration,
            "frames": result.frames,
            "bonus_mask": result.bonus_mask,
            "letters": result.letters,
            "genes": result.genes,
        }
        with (self.folder / "iteration_best.jsonl").open("a") as file:
            file.write(json.dumps(row) + "\n")

    def is_new_finish(self, result: RunResult) -> bool:
        return self.archive.is_new_finish(result.bonus_mask, result.frames, result.letters)

    def replays(self, result: RunResult) -> bool:
        """Check a new best route from the level start, in this process.

        The routes are stitched from save states. If a load ever differs from continuous play
        (it did once: held buttons), the route would not work from the start; this catches it.
        """
        if self.verifier is None:
            self.verifier = Runner(self.config.level, self.config.cell, 1 << 30)
        self.verifier.bonus_maps = dict(self.archive.bonus_maps)
        squares: set[tuple[int, int, int]] = set()
        verifier = self.verifier

        def visit(_: int) -> None:
            x, y = verifier.position()
            squares.add((verifier.read("location"), int(x) // POOL_SQUARE, int(y) // POOL_SQUARE))

        replay = verifier.run(
            None, [], 0, 0, result.genes, {}, stop_at_budget=False, record_arrivals=False,
            on_frame=visit,
        )  # fmt: skip
        self.last_replay_path = frozenset(squares)
        same = (
            replay.finished
            and replay.frames == result.frames
            and replay.bonus_mask == result.bonus_mask
            and replay.letters == result.letters
        )
        if not same:
            print(
                f"WARNING: route (mask {result.bonus_mask}, {result.frames} frames) does not "
                f"replay from the start: {replay.stop} at {replay.frames}",
                flush=True,
            )
        return same

    def metrics(self, new: int, faster: int, stops: Counter, frames: int, seconds: float) -> dict:
        per_map = Counter(key.map_id for key in self.archive.entries)
        per_mask = Counter(key.bonus_mask for key in self.archive.entries)
        per_letters = Counter(bin(key.letters).count("1") for key in self.archive.entries)
        best = self.archive.best_finish()
        right_most = max(
            (k.column for k in self.archive.entries if k.map_id == self.config.level.main_map),
            default=0,
        )
        return {
            "iteration": self.iteration,
            "cells": len(self.archive.entries),
            "new_cells": new,
            "faster_cells": faster,
            "cells_per_map": {str(k): v for k, v in sorted(per_map.items())},
            "cells_per_mask": {str(k): v for k, v in sorted(per_mask.items())},
            "cells_per_letter_count": {str(k): v for k, v in sorted(per_letters.items())},
            "max_column_main": right_most,
            "finish_frames": {str(m): f.frames for m, f in sorted(self.archive.finishes.items())},
            "bonus_maps": {f"0x{m:02X}": b for m, b in sorted(self.archive.bonus_maps.items())},
            "best_mask": best.bonus_mask if best else None,
            "best_letters": best.letters if best else None,
            "best_frames": best.frames if best else None,
            "best_score": (
                chart_score(True, best.bonus_mask, best.frames, best.letters) if best else None
            ),
            "stops": dict(stops),
            "frames_played": frames,
            "seconds": round(seconds, 2),
        }

    def run(self, max_iterations: int | None = None) -> None:
        limit = max_iterations if max_iterations is not None else self.config.max_iterations
        if not self.resume():
            runner = Runner(
                self.config.level, self.config.cell, self.config.explore.no_new_cell_frames
            )
            self.seed(runner)
            runner.close()
            self.print_row()
            self.checkpoint()
            self.iteration = 1
        context = mp.get_context("fork")
        with context.Pool(
            self.config.workers, initializer=_init_worker, initargs=(self.config,)
        ) as pool:
            while self.iteration <= limit:
                self.step(pool)
                self.print_row()
                if self.iteration % self.config.checkpoint_every == 0 or self.iteration == limit:
                    self.checkpoint()
                self.iteration += 1

    def print_row(self) -> None:
        line = (self.folder / "metrics.jsonl").read_text().strip().splitlines()[-1]
        row = json.loads(line)
        finishes = finish_summary(row["finish_frames"])
        print(
            f"iter {row['iteration']:4d}  cells {row['cells']:5d} (+{row['new_cells']:3d}, "
            f"faster {row['faster_cells']:3d})  maps {row['cells_per_map']}  "
            f"finish {finishes or '-'}  {row['seconds']:5.1f}s",
            flush=True,
        )


def write_finishes(archive: Archive, folder: Path) -> None:
    """finishes.json: best route per category (the key; 0 to 3 = bonus mask, no letters)."""
    finishes = {
        str(key): {
            "frames": f.frames,
            "iteration": f.iteration,
            "bonus_mask": f.bonus_mask,
            "letters": f.letters,
            "label": describe(key),
            "genes": f.genes,
        }
        for key, f in sorted(archive.finishes.items())
    }
    (folder / "finishes.json").write_text(json.dumps(finishes))
    # finish_pool.json: the different complete routes per category (Archive.add_to_pool).
    pools = getattr(archive, "finish_pool", {})
    pool = {
        str(key): [
            {"frames": p.finish.frames, "iteration": p.finish.iteration,
             "bonus_mask": p.finish.bonus_mask, "letters": p.finish.letters,
             "squares": len(p.path), "genes": p.finish.genes}
            for p in entries
        ]
        for key, entries in sorted(pools.items())
    }  # fmt: skip
    (folder / "finish_pool.json").write_text(json.dumps(pool))


def finish_summary(finish_frames: dict[str, int]) -> str:
    """The best finish per bonus mask, with the letter count: "m3:2948 m3+2L:3010"."""
    best: dict[tuple[int, int], int] = {}
    for key, frames in finish_frames.items():
        mask, letter_bits = split_category(int(key))
        letters = bin(letter_bits).count("1")
        best[(mask, letters)] = min(frames, best.get((mask, letters), 1 << 30))
    return " ".join(
        f"m{m}{f'+{n}L' if n else ''}:{frames}" for (m, n), frames in sorted(best.items())
    )


def _rank(result: RunResult) -> tuple[int, int, int, int]:
    return rank_key(result.finished, result.bonus_mask, result.frames, result.letters)


def _tuple_state(state: list) -> tuple:
    # json turns the random state's tuples into lists; random.setstate needs tuples.
    return (state[0], tuple(state[1]), state[2])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--set", action="append", default=[], help="override, e.g. workers=4")
    parser.add_argument("--iterations", type=int, help="stop after this iteration number")
    args = parser.parse_args()
    config = GoExploreConfig.load(args.config, args.set)
    GoExploreTrainer(config).run(args.iterations)


if __name__ == "__main__":
    main()
