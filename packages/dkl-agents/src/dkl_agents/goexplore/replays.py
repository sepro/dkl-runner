"""Replay files for a Go-Explore run (spec Phase 5, Section 10), for the movie tool and viewer.

Usage:
    uv run dkl-goexplore-replays [config]                    # best routes + 128 archive paths
    uv run dkl-goexplore-replays [config] --sample 256
    uv run dkl-goexplore-replays [config] --polish 3         # top runs of each polish generation
    uv run dkl-goexplore-replays [config] --iteration-best 400   # best run of each iteration

With --polish CATEGORY the runs come from polish/mask<CATEGORY>/generations.jsonl and go to a
separate run folder <experiment_id>_polish<CATEGORY> (generation = polish generation,
individual_id = rank in that generation), so the movie tool can show them.

Writes, in the run folder:
    best/replays/gen_XXXX_w00.parquet   the best route per bonus mask (individual_id = mask)
    replays/gen_XXXX_wYY.parquet        paths to a sample of archive cells (generation = the
                                        iteration that found the cell)
    actions/gen_all.parquet             one row per replayed run (score, stop, bonus mask)

Spec Section 10 asks for segments recorded during training. This module records afterwards
instead: every archive entry keeps its full action list, and a replay from the level start
gives the same frames (verified for each new best route during training). This costs no
training time, and the movie files have whole runs, so the Phase 4 loader can read them.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from dkl_core import paths
from dkl_core.env.observer import EmulatorView, EpisodeContext, EpisodeResult
from dkl_core.env.state import GameState
from dkl_core.observers.replay import ReplayRecorder

from .archive import Archive, Entry, chart_score, with_archive_maps
from .config import GoExploreConfig
from .runner import Gene, Runner

# Archive paths get individual ids from here, so (generation, individual_id) never equals a
# best route's (iteration, bonus mask): the movie loader looks attributes up by that pair.
ARCHIVE_ID_BASE = 1000


@dataclass(frozen=True)
class ReplayJob:
    episode_id: int
    generation: int  # iteration that found the cell (archive) or the best route
    individual_id: int  # bonus mask (best routes) or ARCHIVE_ID_BASE + index in the sample
    genes: list[Gene]
    group: str  # "best" or "archive"


def sample_leaves(archive: Archive, count: int) -> list[Entry]:
    """Entries at the end of a line of exploration, spread over the iterations.

    A leaf is an entry that is no other entry's parent: its path contains the paths of the
    cells before it, so leaves show the most of the archive with the fewest runs.
    """
    parents = {entry.parent for entry in archive.entries.values() if entry.parent is not None}
    leaves = sorted(
        (e for e in archive.entries.values() if e.key not in parents),
        key=lambda e: (e.found_iteration, e.key),
    )
    if len(leaves) <= count:
        return leaves
    step = len(leaves) / count
    return [leaves[int(i * step)] for i in range(count)]


def build_jobs(archive: Archive, sample: int) -> list[ReplayJob]:
    jobs: list[ReplayJob] = []
    for mask, finish in sorted(archive.finishes.items()):
        jobs.append(ReplayJob(len(jobs), finish.iteration, mask, finish.genes, "best"))
    for index, entry in enumerate(sample_leaves(archive, sample)):
        jobs.append(
            ReplayJob(
                len(jobs), entry.found_iteration, ARCHIVE_ID_BASE + index, entry.genes, "archive"
            )
        )
    return jobs


def record(args: tuple[GoExploreConfig, list[ReplayJob], int, Path]) -> list[dict]:
    config, jobs, worker_id, folder = args
    runner = Runner(config.level, config.cell, 1 << 30)
    view = EmulatorView(runner.emulator.pyboy, runner.emulator.memory_map)
    memory_map, memory = runner.emulator.memory_map, runner.emulator.pyboy.memory
    recorders = {
        "best": ReplayRecorder(folder / "best", 4, True, worker_id),
        "archive": ReplayRecorder(folder, 4, True, worker_id),
    }
    summaries = []
    for job in jobs:
        recorder = recorders[job.group]
        context = EpisodeContext(
            experiment_id=config.experiment_id,
            episode_id=job.episode_id,
            worker_id=worker_id,
            generation=job.generation,
            individual_id=job.individual_id,
            save_state=config.level.save_state,
        )
        runner.load(runner.start_state)
        recorder.on_episode_start(context, GameState.read(memory_map, memory, 0))

        def on_frame(frame: int, recorder=recorder, context=context) -> None:
            recorder.on_frame(context, GameState.read(memory_map, memory, frame), view)

        result = runner.run(None, [], 0, 0, job.genes, {}, stop_at_budget=False, on_frame=on_frame)
        # A path to an archive cell ends when its genes end, not at a stop condition.
        stop = result.stop if result.stop != "S07" else "END"
        recorder.on_episode_end(
            context,
            EpisodeResult(
                stop, len(job.genes), result.frames, 0.0, 0, result.final_x, result.final_y, 0.0
            ),
        )
        summaries.append(
            {
                "generation": job.generation,
                "individual_id": job.individual_id,
                "episode_id": job.episode_id,
                "group": job.group,
                "stop": stop,
                "frames": result.frames,
                "bonus_mask": result.bonus_mask,
                "letters": result.letters,
                "fitness": float(
                    chart_score(result.finished, result.bonus_mask, result.frames, result.letters)
                ),
                "max_x": result.final_x,
            }
        )
    for recorder in recorders.values():
        recorder.close()
    runner.close()
    return summaries


def write_replays(config: GoExploreConfig, sample: int, workers: int) -> Path:
    folder = paths.run_dir(config.experiment_id)
    archive = Archive.load(folder / "archive.pkl")
    for old in (folder / "replays", folder / "best" / "replays"):
        shutil.rmtree(old, ignore_errors=True)  # the recorder appends to existing files
    jobs = build_jobs(archive, sample)
    # Each worker gets jobs in iteration order, so the recorder writes each group once.
    batches = [
        sorted(jobs[w::workers], key=lambda j: (j.group, j.generation)) for w in range(workers)
    ]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(record, [(config, batch, w, folder) for w, batch in enumerate(batches)])
    summary = pl.DataFrame([row for part in parts for row in part]).sort("episode_id")
    (folder / "actions").mkdir(exist_ok=True)
    summary.write_parquet(folder / "actions" / "gen_all.parquet")
    return folder


def write_polish_replays(config: GoExploreConfig, category: int, workers: int) -> Path:
    source = paths.run_dir(config.experiment_id) / "polish" / f"mask{category}"
    folder = paths.run_dir(f"{config.experiment_id}_polish{category}")
    shutil.rmtree(folder / "replays", ignore_errors=True)  # the recorder appends
    jobs: list[ReplayJob] = []
    for line in (source / "generations.jsonl").read_text().splitlines():
        row = json.loads(line)
        for run in row["top"]:
            jobs.append(
                ReplayJob(
                    episode_id=row["generation"] * 100 + run["rank"],
                    generation=row["generation"],
                    individual_id=run["rank"],
                    genes=[(int(a), int(h)) for a, h in run["genes"]],
                    group="archive",
                )
            )
    batches = [sorted(jobs[w::workers], key=lambda j: j.generation) for w in range(workers)]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(record, [(config, batch, w, folder) for w, batch in enumerate(batches)])
    summary = pl.DataFrame([row for part in parts for row in part]).sort("episode_id")
    (folder / "actions").mkdir(parents=True, exist_ok=True)
    summary.write_parquet(folder / "actions" / "gen_all.parquet")
    return folder


def iteration_best_rows(
    config: GoExploreConfig, max_runs: int, from_first_complete: bool = False
) -> list[dict]:
    """Best finished run per iteration (every iteration that had a finished run).

    With `from_first_complete`, start at the first iteration with a complete route: every
    bonus room in the archive and all four KONG letters. If there are more iterations than
    `max_runs`, keep an even spread (always the first and the last).
    """
    folder = paths.run_dir(config.experiment_id)
    rooms = len(known_bonus_maps(config))
    log = folder / "iteration_best.jsonl"
    if not log.exists():  # runs from before the per-iteration log (e.g. Jungle Jaunt)
        return []
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    full = (1 << rooms) - 1
    if from_first_complete:
        complete = (i for i, r in enumerate(rows) if r["bonus_mask"] == full and r["letters"] == 15)
        first = next(complete, None)
        if first is None:
            return []
        rows = rows[first:]
    if len(rows) > max_runs:
        step = (len(rows) - 1) / (max_runs - 1)
        rows = [rows[round(i * step)] for i in range(max_runs)]
    return rows


# Polish run (pass block b, generation g, rank r) is recorded as "iteration" 1e6 (b+1) + 10 g + r.
POLISH_ID_BASE = 1_000_000


def known_bonus_maps(config: GoExploreConfig) -> dict[int, int]:
    """The run's bonus maps: the archive's (discover mode) or the config's (older archives)."""
    archive = Archive.load(paths.run_dir(config.experiment_id) / "archive.pkl")
    return getattr(archive, "bonus_maps", None) or dict(config.level.bonus_maps)


def with_polish_rows(config: GoExploreConfig, rows: list[dict], category: int, max_runs: int):
    """Add the best finished run of each polish generation; keep an even spread by finish time.

    The polish routes are the fastest completers, so a race coloured by finish time needs them.
    Identical routes (the polish repeats its best for many generations) are kept once.
    """
    # Every polish of this category: the current one (mask<c>) and earlier passes moved aside
    # (mask<c>_pass<n>). Generation numbers repeat across passes, so each pass gets its own
    # block of ids.
    polish = paths.run_dir(config.experiment_id) / "polish"
    folders = sorted(polish.glob(f"mask{category}_pass*")) + [polish / f"mask{category}"]
    for block, source in enumerate(f for f in folders if (f / "generations.jsonl").exists()):
        for line in (source / "generations.jsonl").read_text().splitlines():
            row = json.loads(line)
            # Every finished run of the recorded top runs (not only the best): the best is the
            # same route for many generations, the others are different routes with own times.
            for run in (r for r in row["top"] if r["finished"]):
                ident = POLISH_ID_BASE * (block + 1) + row["generation"] * 10 + run["rank"]
                rows.append({**run, "iteration": ident})
    unique: dict[str, dict] = {}
    for row in rows:
        unique.setdefault(json.dumps(row["genes"]), row)
    rows = sorted(unique.values(), key=lambda r: r["frames"])
    if len(rows) > max_runs:
        step = (len(rows) - 1) / (max_runs - 1)
        rows = [rows[round(i * step)] for i in range(max_runs)]
    return rows


def select_rows(
    config: GoExploreConfig,
    max_runs: int,
    from_first_complete: bool,
    polish_category: int | None,
    only_complete: bool,
) -> list[dict]:
    """The runs for --iteration-best, with the polish runs and the 100% filter if asked."""
    if polish_category is None and not only_complete:
        return iteration_best_rows(config, max_runs, from_first_complete)
    rows = iteration_best_rows(config, 1 << 30, from_first_complete)
    if only_complete:
        rows = complete_only(config, rows)
    if polish_category is not None:
        rows = with_polish_rows(config, rows, polish_category, 1 << 30)
        if only_complete:
            rows = complete_only(config, rows)
    rows = sorted(rows, key=lambda r: r["frames"])  # even spread by finish time
    if len(rows) > max_runs:
        step = (len(rows) - 1) / (max_runs - 1)
        rows = [rows[round(i * step)] for i in range(max_runs)]
    return rows


def complete_only(config: GoExploreConfig, rows: list[dict]) -> list[dict]:
    """Rows with every bonus room of the archive and all four KONG letters (100% runs).

    Runs logged before the 100% rules (require_all_rooms, require_all_letters) include
    finishes that skipped a room or a letter (level 2: 886 of 3473 rows were complete).
    """
    full = (1 << len(known_bonus_maps(config))) - 1
    return [r for r in rows if r["bonus_mask"] == full and r["letters"] == 0b1111]


def write_iteration_best_replays(
    config: GoExploreConfig,
    workers: int,
    max_runs: int,
    from_first_complete: bool = False,
    polish_category: int | None = None,
    only_complete: bool = False,
) -> Path:
    folder = paths.run_dir(f"{config.experiment_id}_iterbest")
    shutil.rmtree(folder / "replays", ignore_errors=True)  # the recorder appends
    jobs = [
        ReplayJob(
            episode_id=row["iteration"],
            generation=row["iteration"],
            individual_id=0,
            genes=[(int(a), int(h)) for a, h in row["genes"]],
            group="archive",
        )
        for row in select_rows(
            config, max_runs, from_first_complete, polish_category, only_complete
        )
    ]
    if not jobs:
        raise SystemExit("no iteration with a finished run (or a complete route) yet")
    batches = [sorted(jobs[w::workers], key=lambda j: j.generation) for w in range(workers)]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(record, [(config, batch, w, folder) for w, batch in enumerate(batches)])
    summary = pl.DataFrame([row for part in parts for row in part]).sort("episode_id")
    (folder / "actions").mkdir(parents=True, exist_ok=True)
    summary.write_parquet(folder / "actions" / "gen_all.parquet")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "config", type=Path, nargs="?", default=Path("configs/goexplore/jungle_jaunt.yaml")
    )
    parser.add_argument("--sample", type=int, default=128, help="archive paths to record")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--polish", type=int, help="finish category of a polish run")
    parser.add_argument("--set", action="append", default=[], help="config override")
    parser.add_argument(
        "--iteration-best",
        type=int,
        metavar="MAX_RUNS",
        help="best run of each iteration, at most MAX_RUNS, evenly spread (to <run>_iterbest)",
    )
    parser.add_argument(
        "--from-first-complete",
        action="store_true",
        help="with --iteration-best: start at the first route with all bonus rooms and letters",
    )
    parser.add_argument(
        "--only-complete",
        action="store_true",
        help="with --iteration-best: keep only 100%% runs (every room and all KONG letters)",
    )
    parser.add_argument(
        "--with-polish",
        type=int,
        metavar="CATEGORY",
        help="with --iteration-best: add the polish runs of this category (race by time)",
    )
    args = parser.parse_args()
    config = with_archive_maps(GoExploreConfig.load(args.config, args.set))
    if args.iteration_best:
        print(
            write_iteration_best_replays(
                config,
                args.workers,
                args.iteration_best,
                args.from_first_complete,
                args.with_polish,
                args.only_complete,
            )
        )
    elif args.polish is not None:
        print(write_polish_replays(config, args.polish, args.workers))
    else:
        print(write_replays(config, args.sample, args.workers))


if __name__ == "__main__":
    main()
