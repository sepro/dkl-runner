"""Ready-made movies for a Go-Explore run, with the bonus rooms as panels (spec Phase 5, 11).

Usage: uv run dkl-goexplore-movies goexplore_jj_001 [--out-dir data/movies/goexplore_jj_001]

Needs the replay files: run `uv run dkl-goexplore-replays` first.

Makes:
  best_routes.mp4    the best route per bonus mask, all at once, coloured by bonus rooms
  follow_both.mp4    the best route with both bonus rooms, the camera follows it into the panels
  archive.mp4        paths to a sample of archive cells, all at once, coloured by the
                     iteration that found the cell (full map with the panels)
  race.mp4           the archive paths and the best routes start together; the camera follows
                     the fastest route with both bonus rooms, a bit zoomed out

With --polish CATEGORY (needs `uv run dkl-goexplore-replays --polish CATEGORY` first):
  polish_generations.mp4  the best runs of every polish generation at once, coloured by
                          generation; the camera follows the best run, 2x zoomed out
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from dkl_movie.config import JUNGLE_JAUNT_PANELS, MovieConfig
from dkl_movie.data import data_root, load_runs
from dkl_movie.naming import dated
from dkl_movie.render import MovieRenderer

PANELS = [p.model_dump() for p in JUNGLE_JAUNT_PANELS]


def _level(experiment: str) -> dict | None:
    """level.json of the Go-Explore run (written by dkl-goexplore-assets), if there is one.

    Derived runs (<run>_iterbest, <run>_polish3) use the level file of their base run.
    """
    base = re.sub(r"_(iterbest|polish\d+)$", "", experiment)
    root = Path(os.environ.get("DKL_DATA", Path.cwd() / "data"))
    path = root / "runs" / base / "level.json"
    return json.loads(path.read_text()) if path.exists() else None


def data(experiment: str, source: str) -> dict:
    level = _level(experiment)
    if level is None:  # Jungle Jaunt runs from Phase 5
        return {"experiment_id": experiment, "source": source, "panels": PANELS}
    panels = [{"map_id": p["map_id"], "entry": p["entry"]} for p in level["panels"]]
    return {
        "experiment_id": experiment,
        "source": source,
        "map_id": level["main_map"],
        "panels": panels,
    }


def full_mask(experiment: str) -> int:
    """Bonus mask with every bonus room of the level."""
    level = _level(experiment)
    return 3 if level is None else (1 << len(level["panels"])) - 1


def best_routes(experiment: str, out: Path, speed: float = 1.5) -> Path:
    config = MovieConfig.model_validate(
        {
            "data": data(experiment, "best"),
            "color": {"attribute": "bonus_mask", "opacity": 1.0},
            "camera": {
                "mode": "leader",
                "zoom": 2,
                "smoothing": 0.25,
                # Start with the whole map so the panels and the links are seen once.
                "keyframes": [
                    {"time": 0, "mode": "full"},
                    {"time": 3, "mode": "leader", "zoom": 2},
                ],
            },
            "overlays": {"title": f"{experiment}: best route per bonus rooms"},
            "output": {"width": 960, "height": 540, "speed": speed, "file": str(out), "crf": 28},
        }
    )
    return MovieRenderer(config).render(progress=False)


def follow_both(experiment: str, out: Path) -> Path | None:
    probe = MovieConfig.model_validate({"data": data(experiment, "best")})
    runs = load_runs(probe.data, probe.selection)
    both = [r for r in runs if r.attributes.get("bonus_mask") == full_mask(experiment)]
    if not both:
        return None
    config = MovieConfig.model_validate(
        {
            "data": data(experiment, "best"),
            "selection": {"episode_ids": [both[0].key]},
            "color": {"attribute": "single", "single_color": "#ef5350", "opacity": 1.0},
            "camera": {"mode": "follow", "target": both[0].key, "zoom": 3, "smoothing": 0.15},
            "overlays": {"title": f"{experiment}: both bonus rooms"},
            "output": {"width": 960, "height": 540, "speed": 1.0, "file": str(out), "crf": 28},
        }
    )
    return MovieRenderer(config).render(progress=False)


def archive(experiment: str, out: Path, speed: float = 3.0) -> Path:
    config = MovieConfig.model_validate(
        {
            "data": data(experiment, "replays"),
            "color": {"attribute": "generation", "colormap": "viridis", "opacity": 0.85},
            # Two rows: the full width in one row makes the ghosts too small to see.
            "camera": {"mode": "full", "wrap_rows": 2},
            "overlays": {
                "title": f"{experiment}: paths to archive cells (colour = iteration found)",
                "death_marker_seconds": 1.5,
            },
            "output": {"width": 1280, "height": 720, "speed": speed, "file": str(out), "crf": 28},
        }
    )
    return MovieRenderer(config).render(progress=False)


def race(experiment: str, out: Path, zoom: float = 2.0) -> Path | None:
    """All recorded runs start at the same moment; follow the fastest route with both rooms."""
    best_config = MovieConfig.model_validate({"data": data(experiment, "best")})
    best = load_runs(best_config.data, best_config.selection)
    archive_config = MovieConfig.model_validate({"data": data(experiment, "replays")})
    runs = best + load_runs(archive_config.data, archive_config.selection)
    both = [r for r in best if r.attributes.get("bonus_mask") == full_mask(experiment)]
    if not both:
        return None
    target = min(both, key=lambda r: r.last_frame).key
    config = MovieConfig.model_validate(
        {
            "data": data(experiment, "best"),
            "color": {"attribute": "bonus_mask", "opacity": 0.9, "background_brightness": 1.0},
            # Zoom 2 at 1280 x 720 shows 640 x 360 level px (4 Game Boy screens wide). Keep the
            # zoom a whole number: the ghost sprites are scaled by whole numbers only.
            "camera": {
                "mode": "follow",
                "target": target,
                "zoom": zoom,
                "smoothing": 0.25,
                "others_opacity_when_following": 0.7,  # keep the crowd visible on white
            },
            "overlays": {
                "title": "Following the fastest route with both bonus rooms",
                "death_marker_seconds": 1.5,
            },
            "output": {"width": 1280, "height": 720, "speed": 1.0, "file": str(out), "crf": 26},
        }
    )
    return MovieRenderer(config, runs=runs).render(progress=False)


def polish_generations(experiment: str, category: int, out: Path) -> Path | None:
    """All recorded runs of a polish (the top runs of each generation) start together."""
    movie_experiment = f"{experiment}_polish{category}"
    probe = MovieConfig.model_validate({"data": data(movie_experiment, "replays")})
    runs = load_runs(probe.data, probe.selection)
    finished = [r for r in runs if r.attributes.get("stop") == "S05"]
    if not finished:
        return None
    # The best run by the Phase 5 score (bonus rooms and letters first, then time).
    target = max(finished, key=lambda r: float(r.attributes.get("fitness") or 0)).key
    config = MovieConfig.model_validate(
        {
            "data": data(movie_experiment, "replays"),
            "color": {"attribute": "generation", "colormap": "viridis", "opacity": 0.85},
            # 2x zoomed out: 288 level px high, twice the Game Boy's 144. Zoom stays a whole
            # number (ghost sprites scale by whole numbers), so the output is 1536 x 864.
            "camera": {
                "mode": "follow",
                "target": target,
                "zoom": 3,
                "smoothing": 0.25,
                "others_opacity_when_following": 0.7,
            },
            "overlays": {
                "title": f"GA polish: best {_top_count(runs)} runs of each generation "
                "(colour = generation)",
                "death_marker_seconds": 1.5,
            },
            "output": {"width": 1536, "height": 864, "speed": 1.0, "file": str(out), "crf": 26},
        }
    )
    return MovieRenderer(config, runs=runs).render(progress=False)


def iteration_best(experiment: str, out: Path) -> Path | None:
    """The best run of each Go-Explore iteration, from the first complete route on.

    All runs start together, coloured by iteration; the camera follows the fastest one.
    Needs `uv run dkl-goexplore-replays <config> --iteration-best N` first.
    """
    movie_experiment = f"{experiment}_iterbest"
    probe = MovieConfig.model_validate({"data": data(movie_experiment, "replays")})
    runs = load_runs(probe.data, probe.selection)
    finished = [r for r in runs if r.attributes.get("stop") == "S05"]
    if not finished:
        return None
    target = max(finished, key=lambda r: float(r.attributes.get("fitness") or 0)).key
    first = min(int(r.attributes.get("generation") or 0) for r in runs)
    last = max(int(r.attributes.get("generation") or 0) for r in runs)
    config = MovieConfig.model_validate(
        {
            "data": data(movie_experiment, "replays"),
            "color": {"attribute": "generation", "colormap": "viridis", "opacity": 0.85},
            "camera": {
                "mode": "follow",
                "target": target,
                "zoom": 3,
                "smoothing": 0.25,
                "others_opacity_when_following": 0.7,
            },
            "overlays": {
                "title": f"Best agent of each iteration ({len(runs)} runs, iterations "
                f"{first} to {last}, colour = iteration); camera follows the fastest",
                "death_marker_seconds": 1.5,
            },
            "output": {"width": 1536, "height": 864, "speed": 1.0, "file": str(out), "crf": 26},
        }
    )
    return MovieRenderer(config, runs=runs).render(progress=False)


def race_finish_time(experiment: str, out: Path, title: str = "") -> Path | None:
    """All recorded iteration-best runs start together, coloured by finish time.

    Red-yellow-green (RdYlGn reversed): the fastest finish is green, the slowest red. The camera
    follows the fastest finish. Needs `uv run dkl-goexplore-replays <config> --iteration-best N`.
    """
    movie_experiment = f"{experiment}_iterbest"
    probe = MovieConfig.model_validate({"data": data(movie_experiment, "replays")})
    runs = [r for r in load_runs(probe.data, probe.selection) if r.attributes.get("stop") == "S05"]
    if not runs:
        return None
    target = min(runs, key=lambda r: float(r.attributes.get("finish_seconds") or 1e9))
    best = float(target.attributes.get("finish_seconds") or 0)
    config = MovieConfig.model_validate(
        {
            "data": data(movie_experiment, "replays"),
            "color": {"attribute": "finish_seconds", "colormap": "RdYlGn_r", "opacity": 0.9},
            "camera": {
                "mode": "follow",
                "target": target.key,
                "zoom": 3,
                "smoothing": 0.25,
                "others_opacity_when_following": 0.8,
            },
            "overlays": {
                "title": title
                or f"{len(runs)} agents that complete the level, colour = finish time "
                f"(green fastest {best:.1f} s); camera follows the fastest",
                "death_marker_seconds": 1.5,
            },
            "output": {"width": 1536, "height": 864, "speed": 1.0, "file": str(out), "crf": 26},
        }
    )
    return MovieRenderer(config, runs=runs).render(progress=False)


def _top_count(runs: list) -> int:
    per_generation: dict[int, int] = {}
    for run in runs:
        generation = int(run.attributes.get("generation") or 0)
        per_generation[generation] = per_generation.get(generation, 0) + 1
    return max(per_generation.values(), default=0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("experiment_id")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--polish", type=int, help="only the polish movie of this category")
    parser.add_argument("--iteration-best", action="store_true", help="only that movie")
    parser.add_argument(
        "--race-finish-time", action="store_true", help="only the race coloured by finish time"
    )
    args = parser.parse_args()
    root = data_root(MovieConfig.model_validate({"data": data(args.experiment_id, "best")}).data)
    out_dir = args.out_dir or root / "movies" / dated(args.experiment_id)
    if args.race_finish_time:
        print(race_finish_time(args.experiment_id, out_dir / dated("race_finish_time.mp4")))
        return
    if args.iteration_best:
        print(iteration_best(args.experiment_id, out_dir / dated("iteration_best.mp4")))
        return
    if args.polish is not None:
        out = out_dir / dated(f"polish{args.polish}_generations.mp4")
        print(polish_generations(args.experiment_id, args.polish, out))
        return
    print(best_routes(args.experiment_id, out_dir / dated("best_routes.mp4")))
    print(follow_both(args.experiment_id, out_dir / dated("follow_both.mp4")))
    print(archive(args.experiment_id, out_dir / dated("archive.mp4")))
    print(race(args.experiment_id, out_dir / dated("race.mp4")))


if __name__ == "__main__":
    main()
