"""Render a full level background ahead of time (Phase 2 addition, "Phase 1b").

Sources, all read while the map is loaded:

- the decompressed metatile map in RAM at 0xCC00 (one byte per 32 x 32 px metatile),
- the map width from the ROM table at 0x31DD4 (indexed by map ID),
- the MetatileIndexTable in ROM (16 lists of 256 bytes: tile ID per position per metatile),
- the tile patterns in VRAM.

The table address is found by matching it against the tile IDs on screen, so it is
verified for every map instead of trusting a decoded pointer. Measured on Jungle Jaunt:
the render agrees 100% with a slow gameplay capture.

Limits: the height is not stored; the map ends at the first all-zero row. Animated
tiles show their VRAM state at render time. Hidden caves show their closed state.
"""

from __future__ import annotations

import argparse

import numpy as np

from dkl_core import paths
from dkl_core.capture.canvas import TILE, Canvas
from dkl_core.capture.reader import decode_patterns, pattern_index
from dkl_core.emu import DKLEmulator, rom_sha1

LEVEL_MAP = 0xCC00
LEVEL_MAP_END = 0xE000
WIDTH_TABLE = 0x31DD4
TABLE_MSB = 0x31D8A
TABLE_LSB = 0x31EFC
ORIGIN_PX = 32  # metatile map origin in world pixels (Data Crystal notes)
METATILE = 32


def level_rows(level: np.ndarray, width: int) -> int:
    """Number of map rows: up to the first row after the map content that is not full.

    Every map row seen so far has a non-zero metatile in every column (maps 0x00, 0x01, 0x28,
    0x33). After the map, RAM can hold other data with some non-zero bytes: on Freezing Fun
    (0x00) rows 11 to 17 are 4 to 30% non-zero, and an "any non-zero" rule rendered them as
    junk. Bonus room 0x28 starts with an all-zero row (empty space above the room), so leading
    zero rows are part of the map and do not end it.
    """
    rows = len(level) // width
    seen_content = False
    for r in range(rows):
        row = level[r * width : (r + 1) * width]
        if row.all():
            seen_content = True
        elif not seen_content and not row.any():
            continue
        elif seen_content:
            return r
    return rows


def screen_observations(
    emulator: DKLEmulator, level: np.ndarray, width: int
) -> list[tuple[int, int, int]]:
    """(position 0..15, metatile ID, tile ID) for every complete tile on screen."""
    memory = emulator.pyboy.memory
    lcdc = memory[0xFF40]
    map_base = 0x9C00 if lcdc & 0x08 else 0x9800
    tilemap = np.array(memory[map_base : map_base + 0x400], np.uint8).reshape(32, 32)
    cam_x, cam_y = emulator.read("camera_x"), emulator.read("camera_y")
    observations = set()
    for ty in range((cam_y + 7) // 8, (cam_y + 120) // 8):
        for tx in range((cam_x + 7) // 8, (cam_x + 152) // 8):
            wx, wy = tx * TILE - ORIGIN_PX, ty * TILE - ORIGIN_PX
            if wx < 0 or wy < 0:
                continue
            column, row = wx // METATILE, wy // METATILE
            position = (wx % METATILE) // TILE + 4 * ((wy % METATILE) // TILE)
            metatile = int(level[row * width + column])
            observations.add((position, metatile, int(tilemap[ty % 32, tx % 32])))
    return sorted(observations)


def find_metatile_table(rom: np.ndarray, map_id: int, observations: list) -> int:
    """ROM offset of the MetatileIndexTable that explains every on-screen tile."""
    positions = np.array([o[0] for o in observations])
    metatiles = np.array([o[1] for o in observations])
    tile_ids = np.array([o[2] for o in observations], dtype=np.uint8)
    offsets = positions * 256 + metatiles

    def fits(base: int) -> bool:
        return base + 4096 <= len(rom) and bool((rom[base + offsets] == tile_ids).all())

    # First guess from the per-map pointer tables (Data Crystal notes).
    address = ((int(rom[TABLE_MSB + map_id]) | 0x40) << 8) | int(rom[TABLE_LSB + map_id])
    for bank in range(1, len(rom) // 0x4000):
        base = bank * 0x4000 + (address - 0x4000)
        if fits(base):
            return base
    for base in range(len(rom) - 4096):  # fall back to a full scan
        if fits(base):
            return base
    raise LookupError("no metatile table matches the screen")


def render_level(emulator: DKLEmulator) -> Canvas:
    """Render the loaded map into a canvas (world tile coordinates)."""
    memory = emulator.pyboy.memory
    map_id = emulator.read("location")
    rom = np.frombuffer(emulator.rom.read_bytes(), np.uint8)
    width = int(rom[WIDTH_TABLE + map_id])
    level = np.array(memory[LEVEL_MAP:LEVEL_MAP_END], np.uint8)
    rows = level_rows(level, width)
    table_base = find_metatile_table(rom, map_id, screen_observations(emulator, level, width))
    table = rom[table_base : table_base + 4096].reshape(16, 256)

    lcdc = memory[0xFF40]
    patterns = decode_patterns(bytes(memory[0x8000:0xA000]))
    metatiles = level[: rows * width].astype(np.int64).reshape(rows, width)
    tile_ids = table[:, metatiles]  # (16, rows, width)
    tiles = patterns[pattern_index(tile_ids, unsigned_mode=bool(lcdc & 0x10))]
    # (pos_y, pos_x, rows, width, 8, 8) -> (rows*4, width*4, 8, 8) in world tile order
    tiles = tiles.reshape(4, 4, rows, width, TILE, TILE).transpose(2, 0, 3, 1, 4, 5)
    tiles = tiles.reshape(rows * 4, width * 4, TILE, TILE)

    canvas = Canvas(map_id=map_id, rom_sha1=rom_sha1(emulator.rom))
    origin = ORIGIN_PX // TILE
    canvas.add_block(origin, origin, tiles, run_id="render", frame=0)
    canvas.bgp = memory[0xFF47]
    canvas.tiles_expected = rows * width * 16
    canvas.runs.append({"run_id": "render", "mode": "R", "table_offset": hex(table_base)})
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a level background from RAM/ROM/VRAM.")
    parser.add_argument("--state", default="jj_start_dk", help="save state inside the map")
    args = parser.parse_args()
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(paths.state_path(args.state))
        emulator.tick(2, render=False)
        canvas = render_level(emulator)
    folder = paths.backgrounds_dir(canvas.map_id)
    canvas.save(folder)
    print(
        f"map 0x{canvas.map_id:02x}: {canvas.shape[1] * TILE} x {canvas.shape[0] * TILE} px, "
        f"{int(canvas.covered.sum())} tiles -> {folder}"
    )


if __name__ == "__main__":
    main()
