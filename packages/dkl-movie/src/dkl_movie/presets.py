"""Ready-made movies for a GA run.

Usage: uv run dkl-ga-movies ga_jj_001 [--out-dir data/movies/ga_jj_001]

Makes:
  best_compilation.mp4  the best run of each generation, one after the other (generations whose
                        best did not improve are skipped: elitism repeats the same run exactly)
  latest_best.mp4       the best run of the latest generation, following DK at game speed
  generation_NNNN.mp4   all runs of one generation at once (with --generation)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dkl_movie.config import MovieConfig
from dkl_movie.data import data_root, load_runs
from dkl_movie.naming import dated
from dkl_movie.render import MovieRenderer


def best_compilation(experiment: str, out: Path, speed: float = 3.0) -> Path:
    config = MovieConfig.model_validate(
        {
            "data": {"experiment_id": experiment, "source": "best"},
            # 25 fitness = 25 px further, or (after finishing) 50 frames faster.
            "selection": {"only_new_records": True, "record_min_gain": 25},
            "movie": {"type": "progression"},
            "color": {"attribute": "single", "single_color": "#ffd54f", "opacity": 1.0},
            "camera": {"mode": "leader", "zoom": 3, "smoothing": 0.2},
            "overlays": {
                "title": f"{experiment}: best run per generation",
                "death_marker_seconds": 1.0,
            },
            "output": {"width": 960, "height": 540, "speed": speed, "file": str(out), "crf": 30},
        }
    )
    return MovieRenderer(config).render(progress=False)


def latest_best(experiment: str, out: Path) -> Path:
    data = {"experiment_id": experiment, "source": "best"}
    probe = MovieConfig.model_validate({"data": data})
    runs = load_runs(probe.data, probe.selection)
    latest = max(r.generation or 0 for r in runs)
    config = MovieConfig.model_validate(
        {
            "data": data,
            "selection": {"generations": [latest]},
            "color": {"attribute": "single", "single_color": "#ffd54f", "opacity": 1.0},
            "camera": {"mode": "leader", "zoom": 4, "smoothing": 0.15},
            "overlays": {"title": f"{experiment}: best run"},
            "output": {"width": 960, "height": 540, "speed": 1.0, "file": str(out), "crf": 30},
        }
    )
    return MovieRenderer(config).render(progress=False)


def generation_movie(experiment: str, generation: int, out: Path) -> Path:
    config = MovieConfig.model_validate(
        {
            "data": {"experiment_id": experiment},
            "selection": {"generations": [generation]},
            "color": {"attribute": "fitness", "colormap": "plasma", "opacity": 0.8},
            "camera": {
                "mode": "full",
                "keyframes": [
                    {"time": 0, "mode": "group"},
                ],
                "smoothing": 0.4,
            },
            "overlays": {"title": experiment},
            "output": {"width": 960, "height": 540, "speed": 2.0, "file": str(out)},
        }
    )
    return MovieRenderer(config).render(progress=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("experiment_id")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--generation", type=int, action="append", default=[])
    parser.add_argument("--speed", type=float, default=3.0, help="compilation speed")
    args = parser.parse_args()
    root = data_root(
        MovieConfig.model_validate({"data": {"experiment_id": args.experiment_id}}).data
    )
    out_dir = args.out_dir or root / "movies" / dated(args.experiment_id)
    print(best_compilation(args.experiment_id, out_dir / dated("best_compilation.mp4"), args.speed))
    print(latest_best(args.experiment_id, out_dir / dated("latest_best.mp4")))
    for generation in args.generation:
        print(
            generation_movie(
                args.experiment_id, generation, out_dir / dated(f"generation_{generation:04d}.mp4")
            )
        )


if __name__ == "__main__":
    main()
