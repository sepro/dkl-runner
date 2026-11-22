"""Read the visible background as world tiles (spec Phase 2, Section 5).

Source: the background tilemap and tile patterns in VRAM, never the screen image,
so sprites (Kongs, enemies, bananas) can never end up in the background.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dkl_core.env.observer import EmulatorView

LCDC, SCY, SCX, BGP, WY, WX = 0xFF40, 0xFF42, 0xFF43, 0xFF47, 0xFF4A, 0xFF4B
SCREEN_W, SCREEN_H = 160, 144
_BITS = (7 - np.arange(8)).astype(np.uint8)


@dataclass(frozen=True)
class VisibleTiles:
    tx0: int  # world tile of block[0, 0]
    ty0: int
    block: np.ndarray  # (rows, cols, 8, 8) color indices 0..3
    bgp: int
    camera: tuple[int, int]


def decode_patterns(vram: bytes) -> np.ndarray:
    """All 384 tile patterns (0x8000-0x97FF) as (384, 8, 8) color indices."""
    data = np.frombuffer(vram[:0x1800], dtype=np.uint8).reshape(384, 8, 2)
    low = (data[:, :, 0:1] >> _BITS) & 1
    high = (data[:, :, 1:2] >> _BITS) & 1
    return (low | (high << 1)).astype(np.uint8)


def pattern_index(tile_ids: np.ndarray, unsigned_mode: bool) -> np.ndarray:
    """Tilemap IDs to pattern numbers. In 0x8800 mode IDs are signed around 0x9000."""
    ids = tile_ids.astype(np.int32)
    if unsigned_mode:
        return ids
    return np.where(ids < 128, ids + 256, ids)


def visible_height(view: EmulatorView) -> int:
    """Rows above the window layer. The DKL HUD is the window (WY = 127 on Jungle Jaunt)."""
    lcdc = view.byte(LCDC)
    window_on = bool(lcdc & 0x20)
    wy, wx = view.byte(WY), view.byte(WX)
    if window_on and wy < SCREEN_H and wx <= 7:
        return wy
    return SCREEN_H


def read_visible_tiles(view: EmulatorView, edge_margin: int = 0) -> VisibleTiles | str:
    """The complete world tiles on screen, or a short reason why not to capture.

    `edge_margin` drops that many tiles at each screen edge: the game streams new rows and
    columns into the tilemap around the moment they scroll in, so edge tiles can be stale.
    """
    lcdc = view.byte(LCDC)
    if not lcdc & 0x80:
        return "lcd_off"
    if not lcdc & 0x01:
        return "bg_off"
    cam_x, cam_y = view.read("camera_x"), view.read("camera_y")
    if cam_x % 256 != view.byte(SCX) or cam_y % 256 != view.byte(SCY):
        return "camera_mismatch"

    height = visible_height(view)
    # Only tiles that are completely on screen (rule C03).
    tx0, ty0 = math.ceil(cam_x / 8) + edge_margin, math.ceil(cam_y / 8) + edge_margin
    tx1 = (cam_x + SCREEN_W) // 8 - 1 - edge_margin
    ty1 = (cam_y + height) // 8 - 1 - edge_margin
    if tx1 < tx0 or ty1 < ty0:
        return "empty"

    vram = view.block(0x8000, 0xA000)
    map_base = 0x1C00 if lcdc & 0x08 else 0x1800
    tilemap = np.frombuffer(vram[map_base : map_base + 0x400], dtype=np.uint8).reshape(32, 32)
    patterns = decode_patterns(vram)
    # World tile tx sits at background column tx mod 32, because camera_x mod 256 == SCX.
    rows = np.arange(ty0, ty1 + 1) % 32
    cols = np.arange(tx0, tx1 + 1) % 32
    ids = tilemap[np.ix_(rows, cols)]
    block = patterns[pattern_index(ids, unsigned_mode=bool(lcdc & 0x10))]
    return VisibleTiles(tx0, ty0, block, view.byte(BGP), (cam_x, cam_y))
