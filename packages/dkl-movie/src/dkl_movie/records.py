"""Speed records over the PPO training, and a race of all record runs.

Usage:
  uv run dkl-ppo-records                      # update the record list (all ppo_route_jj_* runs)
  uv run dkl-ppo-records --movie              # and render the race of the record holders

A record is a 100% run (both bonus rooms, all KONG letters) from the level start that is faster
than every recorded run before it. Sources: the evals (the fastest 100% run of each checkpoint)
and the races (`dkl-ppo-race`). Order: the time at which the replay was written, because the
experiments branch off from older checkpoints and reuse step numbers.

Writes data/runs/<out>/ (default ppo_records):
  records.json                  one entry per record: experiment, steps, frames, seconds, time
  replays/, actions/            the record runs as one race (movie tool)
Movie: data/movies/YYYYMMDD_<out>/YYYYMMDD_record_race.mp4
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from dkl_movie.config import DataConfig, MovieConfig
from dkl_movie.data import data_root, load_runs
from dkl_movie.naming import dated
from dkl_movie.presets_goexplore import data
from dkl_movie.render import MovieRenderer


@dataclass(frozen=True)
class Candidate:
    experiment: str
    steps: int  # training steps of the checkpoint
    frames: int
    time: float  # when the replay was written (seconds since the epoch)
    files: str  # glob of the replay files in the experiment's replays folder


def eval_candidates(folder: Path) -> list[Candidate]:
    log = folder / "eval.jsonl"
    if not log.exists():
        return []
    candidates = []
    for line in log.read_text().splitlines():
        row = json.loads(line)
        frames = row.get("best_target_frames")
        pattern = f"ckpt_{row['step']:09d}_w*.parquet"
        files = list((folder / "replays").glob(pattern))
        if frames and files:
            time = max(f.stat().st_mtime for f in files)
            candidates.append(Candidate(folder.name, row["step"], frames, time, pattern))
    return candidates


def race_candidates(folder: Path) -> list[Candidate]:
    summary, results = folder / "race.json", folder / "actions" / "gen_0000.parquet"
    files = list((folder / "replays").glob("*.parquet"))
    if not (summary.exists() and results.exists() and files):
        return []
    checkpoint = json.loads(summary.read_text())["checkpoint"]
    digits = re.findall(r"\d+", checkpoint)
    best = pl.read_parquet(results).filter(pl.col("target"))["frames"].min()
    if best is None:
        return []
    time = max(f.stat().st_mtime for f in files)
    return [Candidate(folder.name, int(digits[-1]), int(best), time, "*.parquet")]  # type: ignore[arg-type]


def find_records(candidates: list[Candidate]) -> list[Candidate]:
    records: list[Candidate] = []
    for candidate in sorted(candidates, key=lambda c: c.time):
        if not records or candidate.frames < records[-1].frames:
            records.append(candidate)
    return records


def record_replay(root: Path, record: Candidate) -> pl.DataFrame:
    """The replay rows of the record run: the finish with the record's number of frames."""
    files = sorted((root / "runs" / record.experiment / "replays").glob(record.files))
    table = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    ends = table.group_by("episode_id").agg(
        pl.col("frame").max(), pl.col("stop").drop_nulls().last()
    )
    match = ends.filter((pl.col("stop") == "S05") & (pl.col("frame") == record.frames))
    if match.is_empty():
        raise SystemExit(f"no replay of {record.frames} frames for {record}")
    return table.filter(pl.col("episode_id") == match["episode_id"].min())


def write_race(root: Path, out: str, records: list[Candidate]) -> Path:
    folder = root / "runs" / out
    for name in ("replays", "actions"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    replays, results = [], []
    for number, record in enumerate(records):
        replays.append(
            record_replay(root, record).with_columns(
                pl.lit(number, pl.Int64).alias("episode_id"),
                pl.lit(number, pl.Int32).alias("individual_id"),
                pl.lit(0, pl.Int32).alias("generation"),
            )
        )
        results.append(
            {
                "generation": 0,
                "individual_id": number,
                "stop": "S05",
                "frames": record.frames,
                "target": True,
                "label": f"{record.steps / 1e6:.2f} M steps",
            }
        )
    pl.concat(replays, how="diagonal_relaxed").write_parquet(
        folder / "replays" / "gen_0000_w00.parquet"
    )
    pl.DataFrame(results).write_parquet(folder / "actions" / "gen_0000.parquet")
    entries = [
        asdict(r)
        | {
            "seconds": round(r.frames / 60, 2),
            "time": datetime.fromtimestamp(r.time, UTC).isoformat(timespec="seconds"),
        }
        for r in records
    ]
    (folder / "records.json").write_text(json.dumps(entries, indent=1))
    return folder


def race_movie(experiment: str, out: Path, zoom: float = 2.5, seconds: float | None = None) -> Path:
    config = MovieConfig.model_validate(
        {
            "data": data(experiment, "replays"),
            "color": {"attribute": "finish_seconds", "colormap": "RdYlGn_r", "opacity": 0.95},
            "camera": {
                "mode": "follow",
                "zoom": zoom,
                "smoothing": 0.25,
                "others_opacity_when_following": 0.9,
                "on_target_death": "hold",  # wait at the exit for the older agents
            },
            "overlays": {
                "title": "Donkey Kong Land, Jungle Jaunt 100%: every record of the PPO training",
                "legend": False,
                "target_info": False,
                "alive_counter": False,
                "standings": True,
            },
            "output": {"width": 1920, "height": 1080, "file": str(out), "crf": 24,
                       "max_seconds": seconds},
        }
    )  # fmt: skip
    runs = load_runs(config.data, config.selection)
    config.camera.target = min(runs, key=lambda r: r.last_frame).key
    return MovieRenderer(config, runs=runs).render(progress=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--runs", default="ppo_route_jj_*", help="glob of the run folders")
    parser.add_argument("--out", default="ppo_records")
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--max-seconds", type=float, help="short preview of the movie")
    args = parser.parse_args()
    root = data_root(DataConfig(experiment_id=args.out))
    candidates: list[Candidate] = []
    for folder in sorted((root / "runs").glob(args.runs)):
        candidates += eval_candidates(folder) + race_candidates(folder)
    records = find_records(candidates)
    if not records:
        raise SystemExit(f"no recorded 100% run in {root / 'runs'}/{args.runs}")
    folder = write_race(root, args.out, records)
    for number, r in enumerate(records, 1):
        print(f"{number:3d}  {r.frames} frames  {r.frames / 60:5.2f} s  "
              f"{r.steps / 1e6:6.2f} M  {r.experiment}")  # fmt: skip
    print(folder / "records.json")
    if args.movie:
        print(race_movie(args.out, root / "movies" / dated(args.out) / dated("record_race.mp4"),
                         seconds=args.max_seconds))  # fmt: skip


if __name__ == "__main__":
    main()
