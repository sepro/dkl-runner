"""Viewer data export (spec Phase 4, Section 12).

Usage: uv run dkl-export-viewer ga_jj_001 [--every 5] [--best-k 16] [--out data/viewer_exports/x]

Writes a static folder the browser viewer reads:
  background.png     level background, palette applied (full brightness)
  sprites.png        sprite atlas, color indices 0..3 as gray values 0, 85, 170, 255
  sprites.json       per sprite: x, y, w, h in the atlas
  runs.json          per run: key, generation, attributes, row offset and count
  frames.bin         per row: frame u16, x i16, y i16, sprite u16, dx i8, dy i8 (10 bytes)
  meta.json          map size, origin, experiment, format version
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dkl_movie.config import JUNGLE_JAUNT_PANELS, DataConfig, SelectionConfig
from dkl_movie.data import data_root, load_runs, load_scene, load_sprites

FORMAT_VERSION = 1
ROW = np.dtype(
    [("frame", "<u2"), ("x", "<i2"), ("y", "<i2"), ("sprite", "<u2"), ("dx", "i1"), ("dy", "i1")]
)


def export(data: DataConfig, selection: SelectionConfig, out: Path) -> dict:
    root = data_root(data)
    runs = load_runs(data, selection)
    scene = load_scene(root, data)  # with panels: main map + bonus rooms (composite px)
    background = scene.background
    sprites = load_sprites(root)
    out.mkdir(parents=True, exist_ok=True)

    Image.fromarray(scene.rgb()).save(out / "background.png")

    used = sorted({int(s) for run in runs for s in run.sprite_id if s and int(s) in sprites})
    index_of = {sprite_id: i + 1 for i, sprite_id in enumerate(used)}  # 0 = no sprite
    atlas_width, x, y, shelf, placements = 512, 0, 0, 0, []
    for sprite_id in used:
        h, w = sprites[sprite_id].shape
        if x + w > atlas_width:
            x, y, shelf = 0, y + shelf, 0
        placements.append({"x": x, "y": y, "w": w, "h": h})
        x, shelf = x + w, max(shelf, h)
    atlas = np.zeros((max(1, y + shelf), atlas_width), np.uint8)
    for sprite_id, place in zip(used, placements, strict=True):
        atlas[place["y"] : place["y"] + place["h"], place["x"] : place["x"] + place["w"]] = (
            sprites[sprite_id] * 85
        )
    Image.fromarray(atlas).save(out / "sprites.png")
    (out / "sprites.json").write_text(json.dumps(placements))

    blocks, run_entries, offset = [], [], 0
    for run in runs:
        rows = np.zeros(len(run.frames), ROW)
        rows["frame"] = np.clip(run.frames, 0, 65535)
        rows["x"] = np.clip(run.x, -32768, 32767)
        rows["y"] = np.clip(run.y, -32768, 32767)
        rows["sprite"] = [index_of.get(int(s), 0) for s in run.sprite_id]
        rows["dx"] = np.clip(run.sprite_dx, -128, 127)
        rows["dy"] = np.clip(run.sprite_dy, -128, 127)
        blocks.append(rows)
        run_entries.append(
            {
                "key": run.key,
                "generation": run.generation,
                "individual": run.individual_id,
                "fitness": run.attributes.get("fitness"),
                "max_x": run.attributes.get("max_x"),
                "stop": run.stop,
                "rank": run.attributes.get("rank"),
                "offset": offset,
                "count": len(rows),
                "last_frame": run.last_frame,
            }
        )
        offset += len(rows)
    np.concatenate(blocks).tofile(out / "frames.bin")
    (out / "runs.json").write_text(json.dumps(run_entries))
    h, w = background.indices.shape
    meta = {
        "format_version": FORMAT_VERSION,
        "experiment_id": data.experiment_id,
        "source": data.source,
        "map_id": data.map_id,
        "origin": list(background.origin),
        "size": [w, h],
        "runs": len(run_entries),
        "rows": offset,
        "sprites": len(used),
        "panels": [{"map_id": p.map_id, "rect": list(p.rect)} for p in scene.panels],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("experiment_id")
    parser.add_argument("--source", choices=["replays", "best"], default="replays")
    parser.add_argument("--every", type=int, help="every k-th generation")
    parser.add_argument("--best-k", type=int, help="best k runs of each generation")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--panels", action="store_true", help="show the Jungle Jaunt bonus rooms as panels"
    )
    args = parser.parse_args()
    panels = JUNGLE_JAUNT_PANELS if args.panels else []
    data = DataConfig(experiment_id=args.experiment_id, source=args.source, panels=panels)
    selection = SelectionConfig(every_kth_generation=args.every, best_k_per_generation=args.best_k)
    out = args.out or data_root(data) / "viewer_exports" / args.experiment_id
    meta = export(data, selection, out)
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    counts = f"{meta['runs']} runs, {meta['rows']} rows, {meta['sprites']} sprites"
    print(f"{counts}, {size:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
