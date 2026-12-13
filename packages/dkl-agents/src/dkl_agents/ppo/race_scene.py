"""The objects around one race run, for the race movie: enemies, barrels, platforms, items.

Usage (dkl-ppo-race already does this after every race; use it for another run or an old race):
  uv run dkl-ppo-race-scene ppo_multi_002_ff_race_148M      # the fastest 100% run
  uv run dkl-ppo-race-scene ppo_multi_002_ff_race_148M --run 17

The race does not record objects (100 runs would need 100 times the data). A run is
deterministic from its seed and its actions (actions/gen_0000.parquet), so this tool plays the
run again in the emulator and records every OAM entry that is not the Kong. Before it writes,
it checks that the replay follows the recorded run (positions at every replay row).

Writes data/runs/<race>/scene/:
  objects.parquet   frame, map_id, x, y (world px of the image's top-left), image_id, oam_index
  images.npz        image_id -> (h, w) shades + 1 (0 = transparent)
  scene.json        the run, its finish time and the check result
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from dkl_core import paths
from dkl_core.capture.sprites import read_object_sprites
from dkl_core.env.observer import EmulatorView, EpisodeContext, Observer
from dkl_core.env.state import GameState

from .route import load_or_build, route_path
from .route_config import RoutePPOConfig
from .route_env import make_route_env
from .route_train import EVAL_WORKER_BASE


class ObjectRecorder(Observer):
    """Every `record_every` frames: the player position (for the check) and the objects."""

    def __init__(self, record_every: int) -> None:
        self.record_every = record_every
        self.positions: dict[int, tuple[int, int, int]] = {}  # frame -> map, x, y
        self.rows: list[dict[str, Any]] = []
        self.images: dict[int, np.ndarray] = {}

    def on_episode_start(self, context: EpisodeContext, state: GameState) -> None:
        self.positions[state.frame] = (state.map_id, int(state.x), int(state.y))

    def on_frame(self, context: EpisodeContext, state: GameState, view: EmulatorView) -> None:
        if state.frame % self.record_every:
            return
        self.positions[state.frame] = (state.map_id, int(state.x), int(state.y))
        for sprite in read_object_sprites(view):
            key = sprite.image_id
            self.images.setdefault(key, sprite.image)
            self.rows.append(
                {
                    "frame": state.frame,
                    "map_id": state.map_id,
                    "x": sprite.screen_x + state.camera_x,
                    "y": sprite.screen_y + state.camera_y,
                    "image_id": key,
                    "oam_index": sprite.oam_index,
                    "behind": sprite.behind,
                }
            )


def pick_run(table: pl.DataFrame, run: int | None) -> dict[str, Any]:
    if run is not None:
        rows = table.filter(pl.col("individual_id") == run)
        if rows.is_empty():
            raise SystemExit(f"no run {run}")
        return rows.row(0, named=True)
    finished = table.filter(pl.col("target") & pl.col("frames").is_not_null())
    if finished.is_empty():
        finished = table.sort("progress", descending=True)
    else:
        finished = finished.sort("frames")
    return finished.row(0, named=True)


def recorded_positions(race: Path, individual: int) -> dict[int, tuple[int, int, int]]:
    files = sorted(p for p in (race / "replays").glob("*.parquet") if ".tmp" not in p.name)
    table = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    rows = table.filter(pl.col("individual_id") == individual).sort("frame")
    return {
        int(r["frame"]): (int(r["map_id"]), int(r["x"]), int(r["y"]))
        for r in rows.iter_rows(named=True)
    }


def record_scene(race_id: str, run: int | None = None) -> dict[str, Any]:
    """Play one run of a race again and write its objects to <race>/scene/ (see the module doc).
    dkl-ppo-race calls this after every race, so the race movie shows the fastest run's enemies."""
    race = paths.run_dir(race_id)
    summary = json.loads((race / "race.json").read_text())
    table = pl.read_parquet(race / "actions" / "gen_0000.parquet")
    if "actions" not in table.columns or "config" not in summary:
        raise SystemExit("this race has no actions: run dkl-ppo-race again (newer version)")
    chosen = pick_run(table, run)

    config = RoutePPOConfig.load(Path(summary["config"])).without_input_delay()
    if summary.get("level"):
        config = config.for_level(next(t for t in config.levels if t.name == summary["level"]))
    load_or_build(config)
    record_every = int(summary.get("record_every") or 2)

    env = make_route_env(EVAL_WORKER_BASE, config, str(route_path(config)), True)
    recorder = ObjectRecorder(record_every)
    env.begin_eval(str(race / "scene" / "tmp"), [], record_every)
    env._recorders = [recorder]
    spec = {"episode_id": 0, "generation": 0, "individual_id": chosen["individual_id"]}
    env._plan = [spec | {"seed": int(chosen["seed"])}]
    env.reset()
    stop = None
    for step, action in enumerate(chosen["actions"]):
        _, _, terminated, truncated, info = env.step(int(action))
        if terminated or truncated:
            stop = info.get("stop")
            if step != len(chosen["actions"]) - 1:
                raise SystemExit(f"the replay ended early at step {step} ({stop})")
            break
    env._recorders = []
    env.close()

    # The check: the replay must follow the recorded run, or the objects belong to another run.
    expected = recorded_positions(race, chosen["individual_id"])
    common = sorted(set(expected) & set(recorder.positions))
    mismatches = [f for f in common if expected[f] != recorder.positions[f]]
    check = {"rows": len(common), "mismatches": len(mismatches), "stop": stop}
    if not common or mismatches:
        detail = ""
        if mismatches:
            first = mismatches[0]
            detail = f"; frame {first}: {expected[first]} != {recorder.positions[first]}"
        raise SystemExit(f"replay does not match the race ({check}{detail})")

    out = race / "scene"
    out.mkdir(exist_ok=True)
    pl.DataFrame(recorder.rows).write_parquet(out / "objects.parquet")
    images: dict[str, Any] = {str(k): v for k, v in recorder.images.items()}
    np.savez_compressed(out / "images.npz", **images)
    frames = chosen["frames"]
    info = {
        "individual_id": chosen["individual_id"],
        "finish_seconds": frames / 60 if frames is not None else None,
        "objects": len(recorder.rows),
        "images": len(recorder.images),
        "check": check,
    }
    (out / "scene.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("race_id")
    parser.add_argument("--run", type=int, help="individual id (default: the fastest 100% run)")
    args = parser.parse_args()
    print(record_scene(args.race_id, args.run))


if __name__ == "__main__":
    main()
