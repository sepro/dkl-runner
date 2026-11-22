"""Background canvas for one map: tiles, coverage and conflicts (spec Phase 2, Sections 7 and 8).

The canvas works in world tiles (8 x 8 px). It grows in any direction when a new
tile lands outside it (rule M06) and never removes data (rule M05).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

TILE = 8
UNCOVERED = 255
MAGENTA = (255, 0, 255)
FORMAT_VERSION = 1

# DMG shades for palette colors 0..3 (white to black).
DMG_GRAY = np.array([[255, 255, 255], [170, 170, 170], [85, 85, 85], [0, 0, 0]], dtype=np.uint8)


def palette_lut(bgp: int) -> np.ndarray:
    """Map a tile color index (0..3) to a shade through the BGP register."""
    return np.array([(bgp >> (2 * i)) & 0b11 for i in range(4)], dtype=np.uint8)


@dataclass
class Canvas:
    map_id: int
    rom_sha1: str
    origin: tuple[int, int] = (0, 0)  # world tile of canvas tile (0, 0)
    tiles: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, TILE, TILE), np.uint8))
    covered: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    conflicts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.uint8))
    first_seen: dict[tuple[int, int], tuple[str, int]] = field(default_factory=dict)
    bgp: int | None = None
    runs: list[dict] = field(default_factory=list)
    tiles_expected: int | None = None
    new_since_save: int = 0

    # --- geometry --------------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return self.covered.shape  # (rows, cols)

    def _ensure(self, tx0: int, ty0: int, tx1: int, ty1: int) -> None:
        """Grow so that world tiles tx0..tx1 / ty0..ty1 (inclusive) fit."""
        ox, oy = self.origin
        rows, cols = self.shape
        if rows and tx0 >= ox and ty0 >= oy and tx1 < ox + cols and ty1 < oy + rows:
            return
        if not rows:
            nx0, ny0, nx1, ny1 = tx0, ty0, tx1, ty1
        else:
            nx0, ny0 = min(ox, tx0), min(oy, ty0)
            nx1, ny1 = max(ox + cols - 1, tx1), max(oy + rows - 1, ty1)
        new_rows, new_cols = ny1 - ny0 + 1, nx1 - nx0 + 1
        tiles = np.zeros((new_rows, new_cols, TILE, TILE), np.uint8)
        covered = np.zeros((new_rows, new_cols), bool)
        conflicts = np.zeros((new_rows, new_cols), np.uint8)
        if rows:
            r, c = oy - ny0, ox - nx0
            tiles[r : r + rows, c : c + cols] = self.tiles
            covered[r : r + rows, c : c + cols] = self.covered
            conflicts[r : r + rows, c : c + cols] = self.conflicts
        self.origin = (nx0, ny0)
        self.tiles, self.covered, self.conflicts = tiles, covered, conflicts

    # --- merge rules M01 to M04 ------------------------------------------------------------

    def add_block(
        self, tx0: int, ty0: int, block: np.ndarray, run_id: str = "", frame: int = 0
    ) -> int:
        """Add a (rows, cols, 8, 8) block of tiles at world tile (tx0, ty0). Returns new tiles."""
        rows, cols = block.shape[:2]
        if rows == 0 or cols == 0:
            return 0
        self._ensure(tx0, ty0, tx0 + cols - 1, ty0 + rows - 1)
        r0, c0 = ty0 - self.origin[1], tx0 - self.origin[0]
        region = (slice(r0, r0 + rows), slice(c0, c0 + cols))
        was_covered = self.covered[region]
        new = ~was_covered
        if new.any():
            self.tiles[region][new] = block[new]
            self.covered[region] = True
            for r, c in zip(*np.nonzero(new), strict=True):
                self.first_seen[(int(tx0 + c), int(ty0 + r))] = (run_id, frame)
        differs = was_covered & (self.tiles[region] != block).any(axis=(2, 3))
        if differs.any():
            counts = self.conflicts[region]
            counts[differs] = np.minimum(counts[differs].astype(int) + 1, 255)
        added = int(new.sum())
        self.new_since_save += added
        return added

    def merge(self, other: Canvas) -> int:
        """Merge another canvas of the same map with the same rules. Order does not matter
        for coverage; for a tile seen in both, the one already here is kept."""
        if other.map_id != self.map_id or other.rom_sha1 != self.rom_sha1:
            raise ValueError("cannot merge canvases of different maps or ROMs")
        if not other.covered.any():
            return 0
        added = 0
        ox, oy = other.origin
        rows, cols = other.shape
        self._ensure(ox, oy, ox + cols - 1, oy + rows - 1)
        r0, c0 = oy - self.origin[1], ox - self.origin[0]
        region = (slice(r0, r0 + rows), slice(c0, c0 + cols))
        mine = self.covered[region]
        take = other.covered & ~mine
        self.tiles[region][take] = other.tiles[take]
        self.covered[region] |= other.covered
        both = other.covered & mine
        differs = both & (self.tiles[region] != other.tiles).any(axis=(2, 3))
        merged = self.conflicts[region].astype(int) + other.conflicts + differs
        self.conflicts[region] = np.minimum(merged, 255)
        for key, value in other.first_seen.items():
            self.first_seen.setdefault(key, value)
        added = int(take.sum())
        if self.bgp is None:
            self.bgp = other.bgp
        self.runs.extend(r for r in other.runs if r not in self.runs)
        self.new_since_save += added
        return added

    # --- images ----------------------------------------------------------------------------

    def index_image(self) -> np.ndarray:
        rows, cols = self.shape
        pixels = self.tiles.transpose(0, 2, 1, 3).reshape(rows * TILE, cols * TILE).copy()
        mask = np.repeat(np.repeat(self.covered, TILE, axis=0), TILE, axis=1)
        pixels[~mask] = UNCOVERED
        return pixels

    def rgb_image(self) -> np.ndarray:
        indices = self.index_image()
        lut = palette_lut(self.bgp if self.bgp is not None else 0xE4)
        rgb = np.zeros((*indices.shape, 3), np.uint8)
        covered = indices != UNCOVERED
        rgb[covered] = DMG_GRAY[lut[indices[covered]]]
        rgb[~covered] = MAGENTA
        return rgb

    # --- files (Section 8) -----------------------------------------------------------------

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with _locked(folder):
            # Merge with what is on disk first: another run may have saved in the meantime.
            if (folder / "meta.json").exists():
                on_disk = Canvas.load(folder)
                on_disk.merge(self)
                source = on_disk
            else:
                source = self
            source._write(folder)
            self.new_since_save = 0

    def _write(self, folder: Path) -> None:
        _atomic_png(folder / "indices.png", self.index_image())
        _atomic_png(folder / "coverage.png", self.covered.astype(np.uint8) * 255)
        _atomic_png(folder / "conflicts.png", self.conflicts)
        _atomic_png(folder / "background.png", self.rgb_image())
        meta = {
            "format_version": FORMAT_VERSION,
            "map_id": self.map_id,
            "rom_sha1": self.rom_sha1,
            "origin_px": [self.origin[0] * TILE, self.origin[1] * TILE],
            "size_tiles": [self.shape[1], self.shape[0]],
            "bgp": self.bgp,
            "tiles_covered": int(self.covered.sum()),
            "tiles_expected": self.tiles_expected,
            "runs": self.runs,
            "first_seen": {f"{x},{y}": list(v) for (x, y), v in sorted(self.first_seen.items())},
        }
        tmp = folder / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, folder / "meta.json")

    @classmethod
    def load(cls, folder: Path) -> Canvas:
        meta = json.loads((folder / "meta.json").read_text())
        indices = np.array(Image.open(folder / "indices.png"))
        covered = np.array(Image.open(folder / "coverage.png")) > 0
        conflicts = np.array(Image.open(folder / "conflicts.png")).astype(np.uint8)
        rows, cols = covered.shape
        tiles = indices.reshape(rows, TILE, cols, TILE).transpose(0, 2, 1, 3).copy()
        tiles[tiles == UNCOVERED] = 0
        first_seen = {
            tuple(int(v) for v in key.split(",")): (run, frame)
            for key, (run, frame) in meta.get("first_seen", {}).items()
        }
        ox, oy = meta["origin_px"]
        return cls(
            map_id=meta["map_id"],
            rom_sha1=meta["rom_sha1"],
            origin=(ox // TILE, oy // TILE),
            tiles=tiles,
            covered=covered,
            conflicts=conflicts,
            first_seen=first_seen,  # type: ignore[arg-type]
            bgp=meta.get("bgp"),
            runs=meta.get("runs", []),
            tiles_expected=meta.get("tiles_expected"),
        )

    def coverage_ratio(self) -> float | None:
        if not self.tiles_expected:
            return None
        return float(self.covered.sum()) / self.tiles_expected


def _atomic_png(path: Path, array: np.ndarray) -> None:
    # Write to a temporary file and rename (rule W03): a stopped process never leaves a
    # half-written image behind.
    tmp = path.with_suffix(".tmp.png")
    Image.fromarray(array).save(tmp)
    os.replace(tmp, path)


@contextlib.contextmanager
def _locked(folder: Path) -> Iterator[None]:
    # One writer at a time for a map folder (rule W04).
    with (folder / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
