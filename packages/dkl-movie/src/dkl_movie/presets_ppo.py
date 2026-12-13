"""Race movie of a PPO checkpoint (needs `uv run dkl-ppo-race <config>` first).

Usage: uv run dkl-ppo-race-movie ppo_route_jj_002_race_30M [--out data/movies/....mp4]

All runs start together. Colour = finish time, red-yellow-green (green fastest); runs that did
not finish are grey. The camera follows the fastest 100% run (both bonus rooms and all KONG
letters) into the bonus room panels. When no run reaches 100%, colour = share of the route, and the
camera follows the furthest run.

dkl-ppo-race records the scene of the fastest run (or `uv run dkl-ppo-race-scene <race>`),
so the movie also shows the enemies, barrels and platforms around the fastest run (that run is
played again in the emulator to record them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dkl_movie.config import MovieConfig
from dkl_movie.data import data_root, load_runs, load_scene, load_scene_objects
from dkl_movie.naming import dated
from dkl_movie.presets_goexplore import data
from dkl_movie.render import MovieRenderer


def race_movie(
    experiment: str, out: Path, zoom: float = 3.0, speed: float = 1.0, title: str | None = None
) -> Path:
    probe = MovieConfig.model_validate({"data": data(experiment, "replays")})
    runs = load_runs(probe.data, probe.selection)
    complete = [r for r in runs if r.attributes.get("target")]
    root = data_root(probe.data)
    # Enemies, barrels and platforms of one run (dkl-ppo-race-scene), when recorded.
    objects = load_scene_objects(root / "runs" / experiment, load_scene(root, probe.data).offsets())
    if objects is None:
        print(f"no scene/ in {experiment}: no enemies or objects (run dkl-ppo-race-scene first)")
    finished = sum(r.attributes.get("finish_seconds") is not None for r in runs)
    if complete:
        target = min(complete, key=lambda r: float(r.attributes.get("finish_seconds") or 1e9))
        if objects is not None:  # the camera follows the run whose objects are shown
            target = next((r for r in runs if r.key == objects.run_key), target)
        best = float(target.attributes.get("finish_seconds") or 0)
        color = {"attribute": "finish_seconds", "colormap": "RdYlGn_r", "opacity": 0.9}
        text = (
            f"PPO: {len(runs)} agents, {finished} finish, {len(complete)} at 100% "
            f"(both rooms + KONG). Colour = finish time; camera follows the fastest 100% "
            f"run ({best:.1f} s)" + (", with its enemies and objects" if objects else "")
        )
    else:  # nobody completes the level (transfer test): how far do they get?
        target = max(runs, key=lambda r: float(r.attributes.get("progress") or 0))
        furthest = float(target.attributes.get("progress") or 0)
        color = {"attribute": "progress", "colormap": "RdYlGn", "opacity": 0.9}
        text = (
            f"PPO: {len(runs)} agents, {finished} finish, none at 100%. Colour = share of the "
            f"route; camera follows the furthest run ({furthest:.0%})"
        )
    config = MovieConfig.model_validate(
        {
            "data": data(experiment, "replays"),
            "color": color,
            "camera": {
                "mode": "follow",
                "target": target.key,
                "zoom": zoom,
                "smoothing": 0.25,
                "others_opacity_when_following": 0.8,
            },
            "overlays": {"title": title or text, "death_marker_seconds": 1.5},
            "output": {"width": 1536, "height": 864, "speed": speed, "file": str(out), "crf": 26},
        }
    )
    return MovieRenderer(config, runs=runs, objects=objects).render(progress=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("experiment_id")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--zoom", type=float, default=3.0)
    parser.add_argument("--title", help="replaces the default title")
    args = parser.parse_args()
    root = data_root(MovieConfig.model_validate({"data": data(args.experiment_id, "replays")}).data)
    out = args.out or root / "movies" / dated(args.experiment_id) / dated("race_finish_time.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(race_movie(args.experiment_id, out, args.zoom, title=args.title))
    summary = root / "runs" / args.experiment_id / "race.json"
    if summary.exists():
        print(json.loads(summary.read_text()))


if __name__ == "__main__":
    main()
