"""Record a Go-Explore route in the emulator: the real screen, with the inputs and the objects.

Usage:
    uv run dkl-record-route configs/goexplore/level4_rooms.yaml --room 0x23
    uv run dkl-record-route configs/goexplore/level4_rooms.yaml --finish 63 --speed 0.5
    uv run dkl-record-route configs/goexplore/level4_rooms.yaml --cell 0x23,24,14 --before 4

Route sources (one of):
    --finish CATEGORY   a best finish (key in finishes.json)
    --room MAP          the archive's deepest attempt in a bonus room: the room cell furthest
                        right (ties: the latest found), so the hardest part of the room is shown
    --cell MAP,COL,ROW  the fastest archive entry in that cell (any bonus mask and letters)

The route is replayed from the level start (the same frames as in training). Frames before
`--before` seconds ahead of the interesting part are played without recording: the room entry
for --room and --cell, the level start for --finish. After the route's last input the Kong gets
`--after` idle frames, so a fall or a hit that follows is visible.

Each video frame shows the Game Boy screen (scaled) with:
- a header: time, map, position, player state, buttons held, KONG letters, completed rooms,
- a box and a label on every object in the object table (enemies, items, letters, barrels).

Writes data/movies/YYYYMMDD_<experiment_id>/records/YYYYMMDD_<name>.mp4 (or --out).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dkl_core import paths
from dkl_core.env.actions import EXTENDED_ACTIONS, TAPPED_A
from dkl_core.tools.explore import list_objects

from .archive import Archive, Entry, with_archive_maps
from .config import GoExploreConfig
from .runner import CellKey, Gene, Runner

HEADER = 46  # px at native scale (3 text lines and an event line)
PLAYER_STATES = {
    0x15: "map",
    0x16: "Expresso",
    0x17: "Rambi",
    0x1B: "blast",
    0x1E: "exit",
    0x22: "swim",
    0x23: "rope",
    0x24: "carry",
    0x25: "hit",
    0x28: "stand",
    0x29: "air",
}
# Object kinds that are a danger get a red box; everything else yellow. Unknown kinds are drawn
# too (with their update function), so a new enemy type is never hidden.
DANGER = {"Kritter", "Slippa (snake)"}


def pick_route(config: GoExploreConfig, args: argparse.Namespace) -> tuple[list[Gene], str, int]:
    """(genes, name, frame of interest) for the chosen source."""
    folder = paths.run_dir(config.experiment_id)
    if args.finish is not None:
        route = json.loads((folder / "finishes.json").read_text())[str(args.finish)]
        genes = [(int(a), int(h)) for a, h in route["genes"]]
        return genes, f"finish{args.finish}", 0
    archive = Archive.load(folder / "archive.pkl")
    if args.room is not None:
        room = int(args.room, 16)
        entries = [e for e in archive.entries.values() if e.key.map_id == room]
        if not entries:
            raise SystemExit(f"no archive cell in map 0x{room:02X}")
        entry = max(entries, key=lambda e: (e.key.column, e.found_iteration))
        return entry.genes, f"room{room:02x}_deepest", room_entry_frame(archive, entry)
    map_text, column, row = args.cell.split(",")
    keys = [
        k
        for k in archive.entries
        if (k.map_id, k.column, k.row) == (int(map_text, 16), int(column), int(row))
    ]
    if not keys:
        raise SystemExit(f"no archive cell at {args.cell}")
    entry = min((archive.entries[k] for k in keys), key=lambda e: e.frames)
    return entry.genes, f"cell_{map_text}_{column}_{row}", room_entry_frame(archive, entry)


def room_entry_frame(archive: Archive, entry: Entry) -> int:
    """Frame at which the entry's line of exploration entered the entry's map (0 = main map)."""
    frame = entry.frames
    key: CellKey | None = entry.key
    while key is not None and key in archive.entries and key.map_id == entry.key.map_id:
        frame = archive.entries[key].frames
        key = archive.entries[key].parent
    return frame


def header_lines(runner: Runner, frame: int, action: int, mask: int) -> list[str]:
    x, y = runner.position()
    state = runner.read("player_state")
    letters = runner.letters()
    kong = "".join(c if letters & (8 >> i) else "-" for i, c in enumerate("KONG"))
    buttons = "+".join(EXTENDED_ACTIONS[action]) or "none"
    if action in TAPPED_A:
        buttons = buttons.replace("a", "tap-a")
    return [
        f"t {frame / 60:6.2f}s  frame {frame}  map 0x{runner.read('location'):02X}",
        f"x {x:6.1f} y {y:6.1f}  {PLAYER_STATES.get(state, hex(state))}  KONG {kong}",
        f"keys {buttons}  rooms {mask:b}",
    ]


def draw_frame(runner: Runner, lines: list[str], scale: int, font) -> Image.Image:
    screen = runner.emulator.pyboy.screen.image
    assert screen is not None  # rendering is on
    width, height = 160 * scale, (144 + HEADER) * scale
    canvas = Image.new("RGB", (width, height), (16, 16, 16))
    canvas.paste(
        screen.convert("RGB").resize((160 * scale, 144 * scale), Image.Resampling.NEAREST),
        (0, HEADER * scale),
    )
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        color = (255, 120, 90) if i == 3 else (240, 240, 240)  # the event line stands out
        draw.text((4, 2 + i * 11 * scale), line, fill=color, font=font)
    cam_x, cam_y = runner.read("camera_x"), runner.read("camera_y")
    for obj in list_objects(runner.emulator):
        sx, sy = (obj.x - cam_x) * scale, (obj.y - cam_y + HEADER) * scale
        if not (
            -16 * scale < sx < width + 16 * scale and HEADER * scale - 16 * scale < sy < height
        ):
            continue
        color = (235, 72, 72) if obj.kind in DANGER else (240, 200, 40)
        half = 8 * scale
        draw.rectangle([sx - half, sy - 2 * half, sx + half, sy], outline=color, width=2)
        draw.text((sx - half, sy - 2 * half - 12), obj.kind, fill=color, font=font)
    return canvas


def record(
    config: GoExploreConfig,
    genes: list[Gene],
    out: Path,
    start_frame: int,
    after: int,
    scale: int,
    speed: float,
) -> Path:
    runner = Runner(config.level, config.cell, 1 << 30)
    runner.load(runner.start_state)
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = 160 * scale, (144 + HEADER) * scale
    fps = max(1, round(60 * speed))
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    assert ffmpeg.stdin is not None
    font = ImageFont.load_default(size=8 * scale)
    mask, previous_map, frame = 0, runner.read("location"), 0
    main = config.level.main_map
    room_y, event, event_until = 0.0, "", 0
    tail = [(0, after)] if after else []
    for index, (action, hold) in enumerate([*genes, *tail]):
        runner.hold(action)
        for step in range(hold):
            if step and action in TAPPED_A:
                runner.hold(action, step)  # the same tapping as in training
            recording = frame + 1 >= start_frame
            runner.emulator.tick(1, render=recording)
            frame += 1
            location = runner.read("location")
            if location != main:
                room_y = runner.position()[1]
                runner.room_floor(location)  # the same floor rule as training (fall_fails_room)
            elif previous_map != main and previous_map in runner.bonus_maps:
                floor = runner.room_floors.get(previous_map, float("inf"))
                if room_y >= floor:
                    event = f"FELL OUT OF ROOM 0x{previous_map:02X}: room failed"
                else:
                    mask |= 1 << runner.bonus_maps[previous_map]
                    event = f"ROOM 0x{previous_map:02X} COMPLETED"
                event_until = frame + 180
            previous_map = location
            if recording:
                lines = header_lines(runner, frame, action, mask)
                if index >= len(genes):
                    lines[2] += "  (route end)"
                if frame < event_until:
                    lines.append(event)
                ffmpeg.stdin.write(draw_frame(runner, lines, scale, font).tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    runner.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--finish", type=int, help="finish category (key in finishes.json)")
    source.add_argument("--room", help="bonus map ID, e.g. 0x23: the deepest attempt in it")
    source.add_argument("--cell", help="MAP,COL,ROW, e.g. 0x23,24,14")
    parser.add_argument("--before", type=float, default=3.0, help="seconds before the room entry")
    parser.add_argument("--after", type=int, default=180, help="idle frames after the route")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--speed", type=float, default=1.0, help="0.5 = half speed")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = with_archive_maps(GoExploreConfig.load(args.config))
    genes, name, focus = pick_route(config, args)
    start = max(0, focus - round(args.before * 60)) if focus else 0
    folder = paths.movies_dir() / paths.dated(config.experiment_id) / "records"
    out = args.out or folder / paths.dated(f"{name}.mp4")
    print(record(config, genes, out, start, args.after, args.scale, args.speed))


if __name__ == "__main__":
    main()
