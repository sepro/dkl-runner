"""Movie assets for a level whose bonus rooms were found by Go-Explore (discover mode).

Usage: uv run dkl-goexplore-assets configs/goexplore/freezing_fun.yaml

For each bonus map in the archive:
- render its background (data/backgrounds/map_XX) from an archive save state inside the room,
- find the entrance on the main map: the main-map cell that is the parent of the first cell in
  the room (the cell the run left the main map from).
Then write data/runs/<experiment_id>/level.json: {"main_map": .., "panels": [{map_id, entry}]}.
The movie presets read it, so no level data is typed in by hand.
"""

from __future__ import annotations

import argparse
import io
import json
import zlib
from pathlib import Path

from dkl_core import paths
from dkl_core.capture.render import render_level
from dkl_core.emu import DKLEmulator

from .archive import Archive, Entry
from .config import GoExploreConfig
from .runner import Runner

# The first frame in a room can still be dark (fade-in), and the renderer matches the
# metatile table against the tiles on screen. Play this many idle frames before the render.
SETTLE_FRAMES = 20


def entrance(config: GoExploreConfig, archive: Archive, bonus_map: int) -> tuple[float, float]:
    """Main-map world px where the Kong was on the last frame before it entered `bonus_map`.

    Replays the fastest archive route into the room from the level start. (An entry's parent
    is only the cell its exploration run started from, which can be far from the entrance.)
    """
    first = min(
        (e for e in archive.entries.values() if e.key.map_id == bonus_map), key=lambda e: e.frames
    )
    runner = Runner(config.level, config.cell, 1 << 30)
    runner.bonus_maps = dict(archive.bonus_maps)
    last = (0.0, 0.0)

    def on_frame(_frame: int) -> None:
        nonlocal last
        if runner.read("location") == config.level.main_map:
            last = runner.position()

    runner.run(None, [], 0, 0, first.genes, {}, stop_at_budget=False, on_frame=on_frame,
               record_arrivals=False)  # fmt: skip
    runner.close()
    return last


def render_room(entries: list[Entry], map_id: int, out_state: Path) -> bool:
    """Render one bonus map from an archive state that is still in the room after settling.

    The deepest state can be at the exit edge: after the settle frames the Kong is back on the
    main map (seen on Freezing Fun), so states are tried from the middle of the room outward.
    """
    ordered = sorted(entries, key=lambda e: e.frames)
    middle = len(ordered) // 2
    for entry in sorted(ordered, key=lambda e: abs(ordered.index(e) - middle)):
        emulator = DKLEmulator(window="null")
        emulator.pyboy.load_state(io.BytesIO(zlib.decompress(entry.state)))
        for button in ("a", "b", "down", "left", "right", "select", "start", "up"):
            emulator.pyboy.button_release(button)
        emulator.tick(SETTLE_FRAMES, render=True)
        if emulator.read("location") != map_id:
            emulator.close()
            continue
        buffer = io.BytesIO()
        emulator.pyboy.save_state(buffer)
        out_state.write_bytes(buffer.getvalue())
        try:
            canvas = render_level(emulator)
        except LookupError:
            emulator.close()
            continue
        folder = paths.backgrounds_dir(map_id)
        canvas.save(folder)
        print(f"map 0x{map_id:02X}: rendered -> {folder}")
        emulator.close()
        return True
    print(f"map 0x{map_id:02X}: no archive state stays in the room; not rendered")
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--no-render", action="store_true", help="only write level.json")
    args = parser.parse_args()
    config = GoExploreConfig.load(args.config)
    folder = paths.run_dir(config.experiment_id)
    archive = Archive.load(folder / "archive.pkl")
    main_map = config.level.main_map
    bonus_maps = archive.bonus_maps or config.level.bonus_maps
    panels = []
    for map_id, bit in sorted(bonus_maps.items(), key=lambda item: item[1]):
        entries = [e for e in archive.entries.values() if e.key.map_id == map_id]
        if not entries:
            continue
        if not args.no_render:
            state = paths.states_dir() / f"{config.experiment_id}_bonus_{map_id:02x}.state"
            render_room(entries, map_id, state)
        panels.append({"map_id": map_id, "bit": bit, "entry": entrance(config, archive, map_id)})
    level = {"main_map": main_map, "panels": panels}
    (folder / "level.json").write_text(json.dumps(level, indent=2))
    print(json.dumps(level))


if __name__ == "__main__":
    main()
