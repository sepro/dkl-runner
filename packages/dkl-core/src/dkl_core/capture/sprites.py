"""Player sprite capture and the shared sprite cache (spec Phase 3, Sections 9.4 and 9.5).

Rule found in Phase 3: the active Kong is the block of OAM entries that starts at
index 0 and uses tile 2 x index (8 x 16 mode: 0, 2, 4, ...), hidden entries included.
The block ends at the first entry whose tile breaks the sequence. Enemies and items
come after it; some of them also use low tile numbers, so "tile below 0x20" alone
mixed enemies into the Kong sprite. As a safety net an entry must also lie near the
player position.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from dkl_core.capture.canvas import _locked
from dkl_core.capture.reader import decode_patterns
from dkl_core.env.observer import EmulatorView

NEAR_X = 48  # px left/right of the player position (safety net only)
NEAR_ABOVE = 72  # px above the player position (the position is near the feet)
NEAR_BELOW = 24
OAM, OAM_END = 0xFE00, 0xFEA0
LCDC, OBP0, OBP1 = 0xFF40, 0xFF48, 0xFF49
ATLAS_WIDTH = 512


@dataclass(frozen=True)
class PlayerSprite:
    image: np.ndarray  # (h, w) color indices, 0 = transparent
    screen_x: int  # top-left of the image on screen
    screen_y: int
    flipped: bool  # True = facing left

    @property
    def sprite_id(self) -> int:
        return sprite_id(self.image)


def sprite_id(image: np.ndarray) -> int:
    digest = hashlib.sha1(image.tobytes() + bytes(image.shape)).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def read_player_sprite(
    view: EmulatorView, player_screen: tuple[float, float]
) -> PlayerSprite | None:
    """The active Kong's sprite. `player_screen` = player position minus camera."""
    px, py = player_screen
    lcdc = view.byte(LCDC)
    if not lcdc & 0x02:  # sprites off
        return None
    tall = bool(lcdc & 0x04)
    height = 16 if tall else 8
    oam = np.frombuffer(view.block(OAM, OAM_END), np.uint8).reshape(40, 4)
    patterns = decode_patterns(view.block(0x8000, 0xA000))
    step = 2 if tall else 1
    entries = []
    for index, (y, x, tile, attributes) in enumerate(oam):
        if tile != step * index:
            break  # end of the Kong's block
        sx, sy = int(x) - 8, int(y) - 16
        if not (-8 < sx < 160 and -height < sy < 144):
            continue  # hidden entry inside the block
        if abs(sx + 4 - px) > NEAR_X or not (-NEAR_ABOVE <= sy - py <= NEAR_BELOW):
            continue
        if tall:
            pixels = np.vstack([patterns[tile & 0xFE], patterns[tile | 0x01]])
        else:
            pixels = patterns[tile]
        if attributes & 0x20:
            pixels = pixels[:, ::-1]
        if attributes & 0x40:
            pixels = pixels[::-1, :]
        entries.append((index, sx, sy, pixels, bool(attributes & 0x20)))
    if not entries:
        return None
    x0 = min(e[1] for e in entries)
    y0 = min(e[2] for e in entries)
    x1 = max(e[1] + 8 for e in entries)
    y1 = max(e[2] + e[3].shape[0] for e in entries)
    image = np.zeros((y1 - y0, x1 - x0), np.uint8)
    # Lower OAM index wins on the DMG, so draw the highest index first.
    for _, sx, sy, pixels, _ in sorted(entries, key=lambda e: -e[0]):
        target = image[sy - y0 : sy - y0 + pixels.shape[0], sx - x0 : sx - x0 + 8]
        opaque = pixels != 0
        target[opaque] = pixels[opaque]
    rows, cols = np.nonzero(image)
    if rows.size == 0:
        return None  # every pixel transparent (seen on Freezing Fun); nothing to draw
    top, left = int(rows.min()), int(cols.min())
    image = image[top : rows.max() + 1, left : cols.max() + 1].copy()
    flipped = entries[0][4] if entries else False
    return PlayerSprite(image, x0 + left, y0 + top, flipped)


class SpriteCache:
    """Unique sprite images, stored once as an atlas plus an index (shared by all runs)."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.images: dict[int, np.ndarray] = {}
        self.meta: dict[int, dict] = {}

    def add(self, sprite: PlayerSprite, kong: int, player_state: int) -> int:
        key = sprite.sprite_id
        if key not in self.images:
            self.images[key] = sprite.image
            self.meta[key] = {"kong": kong, "player_state": player_state}
        return key

    @staticmethod
    def load(folder: Path) -> tuple[dict[int, np.ndarray], dict[int, dict]]:
        index_path = folder / "index.json"
        if not index_path.exists():
            return {}, {}
        index = json.loads(index_path.read_text())
        atlas = np.array(Image.open(folder / "atlas.png"))
        images, meta = {}, {}
        for key, entry in index.items():
            x, y, w, h = entry["x"], entry["y"], entry["w"], entry["h"]
            images[int(key)] = atlas[y : y + h, x : x + w].copy()
            meta[int(key)] = {k: entry[k] for k in ("kong", "player_state") if k in entry}
        return images, meta

    def save(self) -> int:
        """Merge with the cache on disk and rewrite atlas.png + index.json. Returns total."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with _locked(self.folder):
            images, meta = self.load(self.folder)
            for key, image in self.images.items():
                if key not in images:
                    images[key], meta[key] = image, self.meta[key]
            # Simple shelf packing, sorted by height so rows waste little space.
            order = sorted(images, key=lambda k: (-images[k].shape[0], k))
            placements, x, y, shelf = {}, 0, 0, 0
            for key in order:
                h, w = images[key].shape
                if x + w > ATLAS_WIDTH:
                    x, y, shelf = 0, y + shelf, 0
                placements[key] = (x, y, w, h)
                x, shelf = x + w, max(shelf, h)
            atlas = np.zeros((max(1, y + shelf), ATLAS_WIDTH), np.uint8)
            for key, (px, py, w, h) in placements.items():
                atlas[py : py + h, px : px + w] = images[key]
            index = {
                str(key): {"x": px, "y": py, "w": w, "h": h} | meta.get(key, {})
                for key, (px, py, w, h) in placements.items()
            }
            tmp_png, tmp_json = self.folder / "atlas.tmp.png", self.folder / "index.json.tmp"
            Image.fromarray(atlas).save(tmp_png)
            tmp_json.write_text(json.dumps(index))
            os.replace(tmp_png, self.folder / "atlas.png")
            os.replace(tmp_json, self.folder / "index.json")
            return len(index)


@dataclass(frozen=True)
class ObjectSprite:
    """One OAM entry that is not the Kong: an enemy, item, barrel, platform or effect part."""

    image: np.ndarray  # (h, w) shades + 1 after the object palette, 0 = transparent
    screen_x: int
    screen_y: int
    oam_index: int  # lower index is drawn on top (DMG rule)
    behind: bool  # OAM priority bit: behind background colors 1 to 3

    @property
    def image_id(self) -> int:
        return sprite_id(self.image)


def kong_block_end(oam: np.ndarray, tall: bool) -> int:
    """First OAM index after the Kong's block (see the module docstring)."""
    step = 2 if tall else 1
    for index, tile in enumerate(oam[:, 2]):
        if tile != step * index:
            return index
    return len(oam)


def read_object_sprites(view: EmulatorView) -> list[ObjectSprite]:
    """Every visible OAM entry after the Kong's block, with the palette applied.

    For movies: the objects around one replayed run (enemies, barrels, platforms). The shades
    are stored (not the color indices) because objects use both object palettes.
    """
    lcdc = view.byte(LCDC)
    if not lcdc & 0x02:
        return []
    tall = bool(lcdc & 0x04)
    height = 16 if tall else 8
    oam = np.frombuffer(view.block(OAM, OAM_END), np.uint8).reshape(40, 4)
    patterns = decode_patterns(view.block(0x8000, 0xA000))
    palettes = [
        np.array([0] + [((view.byte(reg) >> (2 * c)) & 3) + 1 for c in (1, 2, 3)], np.uint8)
        for reg in (OBP0, OBP1)
    ]
    sprites = []
    for index in range(kong_block_end(oam, tall), len(oam)):
        y, x, tile, attributes = (int(v) for v in oam[index])
        sx, sy = x - 8, y - 16
        if not (-8 < sx < 160 and -height < sy < 144):
            continue  # hidden entry
        if tall:
            pixels = np.vstack([patterns[tile & 0xFE], patterns[tile | 0x01]])
        else:
            pixels = patterns[tile]
        if attributes & 0x20:
            pixels = pixels[:, ::-1]
        if attributes & 0x40:
            pixels = pixels[::-1, :]
        image = palettes[(attributes >> 4) & 1][pixels]
        if not image.any():
            continue
        sprites.append(ObjectSprite(image.copy(), sx, sy, index, bool(attributes & 0x80)))
    return sprites
