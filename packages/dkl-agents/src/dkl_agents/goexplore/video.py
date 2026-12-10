"""Emulator video of the best Go-Explore route per bonus mask.

Usage: uv run dkl-goexplore-video goexplore_jj_001 [--mask 3] [--scale 3]

This plays the stored action list from the level start and records the real emulator screen,
with a small header (bonus mask, frame counter). The many-ghost movies of Phase 4 need replay
files; those come with the movie panels (SPEC.md 10).
"""

from __future__ import annotations

import argparse
import json
import subprocess

from PIL import Image, ImageDraw

from dkl_core import paths

from .archive import describe
from .config import GoExploreConfig
from .runner import Runner

HEADER = 12  # px at native scale


def render(experiment_id: str, mask: int, scale: int, out_name: str | None = None) -> str:
    folder = paths.run_dir(experiment_id)
    finishes = json.loads((folder / "finishes.json").read_text())
    route = finishes[str(mask)]
    genes = [(int(a), int(h)) for a, h in route["genes"]]
    config = GoExploreConfig(experiment_id=experiment_id)
    runner = Runner(config.level, config.cell, 1 << 30)
    runner.load(runner.start_state)

    name = paths.dated(out_name or f"route_mask{mask}.mp4")
    out = paths.movies_dir() / paths.dated(experiment_id) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = 160 * scale, (144 + HEADER) * scale
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", "60", "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    assert ffmpeg.stdin is not None
    label = f"{describe(mask)}  {route['frames']} fr ({route['frames'] / 60:.1f} s)"
    frame = 0
    for action, hold in genes:
        runner.hold(action)
        for _ in range(hold):
            runner.emulator.tick(1, render=True)
            frame += 1
            canvas = Image.new("RGB", (160, 144 + HEADER), (20, 20, 20))
            screen = runner.emulator.pyboy.screen.image
            assert screen is not None  # rendering is on (tick(render=True))
            canvas.paste(screen.convert("RGB"), (0, HEADER))
            draw = ImageDraw.Draw(canvas)
            draw.text((2, 1), f"{label}  t={frame / 60:4.1f}", fill=(255, 255, 255))
            ffmpeg.stdin.write(canvas.resize((width, height), Image.Resampling.NEAREST).tobytes())
            if runner.read("player_state") == 0x1E and frame >= route["frames"] + 60:
                break
    ffmpeg.stdin.close()
    ffmpeg.wait()
    runner.close()
    return str(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_id")
    parser.add_argument(
        "--mask",
        type=int,
        action="append",
        help="finish categories (keys in finishes.json); default all",
    )
    parser.add_argument("--scale", type=int, default=3)
    args = parser.parse_args()
    finishes = json.loads((paths.run_dir(args.experiment_id) / "finishes.json").read_text())
    for mask in args.mask or sorted(int(m) for m in finishes):
        print(render(args.experiment_id, mask, args.scale))


if __name__ == "__main__":
    main()
