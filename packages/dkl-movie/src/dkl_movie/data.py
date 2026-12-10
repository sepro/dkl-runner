"""Load runs, background and sprites for a movie (spec Phase 4, Sections 4 and 5)."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image, ImageDraw

from dkl_movie.config import DataConfig, PanelConfig, SelectionConfig

UNCOVERED = 255
FRAME_COLOR = (230, 150, 0)  # panel frames and links: amber, visible on white and on black
DMG_GRAY = np.array([[255, 255, 255], [170, 170, 170], [85, 85, 85], [0, 0, 0]], np.uint8)
DMG_GREEN = np.array([[155, 188, 15], [139, 172, 15], [48, 98, 48], [15, 56, 15]], np.uint8)


def data_root(config: DataConfig) -> Path:
    if config.data_root is not None:
        return config.data_root
    return Path(os.environ.get("DKL_DATA", Path.cwd() / "data"))


@dataclass
class Run:
    key: int  # unique in the movie (episode id or generation for best runs)
    generation: int | None
    individual_id: int | None
    frames: np.ndarray  # emulator frame of each replay row
    x: np.ndarray  # world px (player position)
    y: np.ndarray
    sprite_id: np.ndarray  # int64, 0 = none
    sprite_dx: np.ndarray
    sprite_dy: np.ndarray
    stop: str | None
    attributes: dict[str, float | str | None] = field(default_factory=dict)
    start_offset: int = 0  # movie frame at which this run starts (progression)
    map_ids: np.ndarray | None = None  # per row, only with panels (no interpolation across maps)

    @property
    def last_frame(self) -> int:
        return int(self.frames[-1])

    @property
    def success(self) -> bool:
        return self.stop == "S05"


@dataclass
class Background:
    indices: np.ndarray  # (h, w) palette indices, 255 = uncovered
    origin: tuple[int, int]  # world px of pixel (0, 0)
    bgp: int

    def rgb(self, palette: str = "gray", brightness: float = 1.0) -> np.ndarray:
        lut = np.array([(self.bgp >> (2 * i)) & 3 for i in range(4)], np.uint8)
        shades = DMG_GREEN if palette == "green" else DMG_GRAY
        rgb = np.zeros((*self.indices.shape, 3), np.uint8)
        covered = self.indices != UNCOVERED
        rgb[covered] = shades[lut[self.indices[covered]]]
        rgb[~covered] = (40, 40, 40)
        return (rgb.astype(np.float32) * brightness).astype(np.uint8)

    @property
    def world_bounds(self) -> tuple[int, int, int, int]:
        h, w = self.indices.shape
        return self.origin[0], self.origin[1], self.origin[0] + w, self.origin[1] + h


def load_background(root: Path, map_id: int) -> Background:
    folder = root / "backgrounds" / f"map_{map_id:02x}"
    meta = json.loads((folder / "meta.json").read_text())
    indices = np.array(Image.open(folder / "indices.png"))
    return Background(indices, tuple(meta["origin_px"]), meta.get("bgp") or 0xE4)  # type: ignore[arg-type]


@dataclass
class Panel:
    map_id: int
    offset: tuple[int, int]  # composite px = map world px + offset
    rect: tuple[int, int, int, int]  # composite world px: x0, y0, x1, y1
    entry: tuple[float, float]  # main-map world px


@dataclass
class Scene:
    """The main map plus bonus-room panels in one world (Phase 5, Section 11.1).

    The renderer, the camera and the viewer export work on composite coordinates only, so
    they need no special case for panels: a run in a bonus room simply moves to the panel.
    """

    background: Background
    main_map: int
    panels: list[Panel] = field(default_factory=list)

    def offsets(self) -> dict[int, tuple[int, int]]:
        return {self.main_map: (0, 0)} | {p.map_id: p.offset for p in self.panels}

    def rgb(self, palette: str = "gray", brightness: float = 1.0) -> np.ndarray:
        """Background with the panel frames and the link lines drawn in."""
        image = Image.fromarray(self.background.rgb(palette, brightness))
        draw = ImageDraw.Draw(image)
        ox, oy = self.background.origin
        for panel in self.panels:
            x0, y0, x1, y1 = (v - o for v, o in zip(panel.rect, (ox, oy, ox, oy), strict=True))
            ex, ey = panel.entry[0] - ox, panel.entry[1] - oy
            # The link ends at the panel side that faces the map: the top for a panel under the
            # map, the left side for a panel beside it (tall levels).
            beside = x0 > ex and y0 < ey < y1 + 400
            end = (x0, (y0 + y1) / 2) if beside else ((x0 + x1) / 2, y0)
            draw.line((ex, ey, *end), fill=FRAME_COLOR, width=3)
            draw.ellipse((ex - 8, ey - 8, ex + 8, ey + 8), outline=FRAME_COLOR, width=3)
            draw.rectangle((x0 - 3, y0 - 3, x1 + 2, y1 + 2), outline=FRAME_COLOR, width=3)
        return np.asarray(image)


def load_scene(root: Path, config: DataConfig) -> Scene:
    main = load_background(root, config.map_id)
    if not config.panels:
        return Scene(main, config.map_id)
    mx0, my0, mx1, my1 = main.world_bounds
    gap = config.panel_gap
    rooms = [(panel, load_background(root, panel.map_id)) for panel in config.panels]
    # (panel, background, left, top) in composite world px, never overlapping.
    placed: list[tuple[PanelConfig, Background, int, int]] = []
    if (my1 - my0) > 2 * (mx1 - mx0):
        # A tall level (level 4, the masts): panels in a column right of the map, each at the
        # height of its entrance. Under a 512 px wide map, two rooms did not fit side by side.
        left = mx1 + gap
        bottom = my0
        for panel, background in sorted(rooms, key=lambda r: r[0].entry[1]):
            h = background.indices.shape[0]
            top = int(max(panel.entry[1] - h / 2, bottom, my0))
            placed.append((panel, background, left, top))
            bottom = top + h + gap
    else:
        # A wide level: panels in a row under the map, centred under their entrances. The
        # composite gets wider than the map when the panels do not fit under it.
        top = my1 + gap
        right_edge = mx0
        for panel, background in sorted(rooms, key=lambda r: r[0].entry[0]):
            width = background.indices.shape[1]
            left = int(max(min(panel.entry[0] - width / 2, mx1 - width), right_edge, mx0))
            placed.append((panel, background, left, top))
            right_edge = left + width + gap
    x1 = max([mx1] + [left + b.indices.shape[1] for _, b, left, _ in placed])
    y1 = max([my1] + [top + b.indices.shape[0] + 8 for _, b, _, top in placed])  # frame room
    indices = np.full((y1 - my0, x1 - mx0), UNCOVERED, np.uint8)
    indices[: main.indices.shape[0], : main.indices.shape[1]] = main.indices
    panels = []
    for panel, background, left, top in placed:
        h, w = background.indices.shape
        row, column = top - my0, left - mx0
        indices[row : row + h, column : column + w] = background.indices
        bx0, by0 = background.origin
        offset = (left - bx0, top - by0)
        panels.append(Panel(panel.map_id, offset, (left, top, left + w, top + h), panel.entry))
    return Scene(Background(indices, main.origin, main.bgp), config.map_id, panels)


def fix_transition_rows(map_ids: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Map IDs where the position is valid.

    V03 changes a few frames before the player position does, so the first rows on the new
    map still hold the old position. Give those rows the old map ID: the ghost then waits at
    the entrance and appears in the panel when the game moves the player.
    """
    fixed = map_ids.copy()
    for i in range(1, len(fixed)):
        if map_ids[i] != map_ids[i - 1] and fixed[i - 1] != map_ids[i]:
            j = i
            while j < len(fixed) and abs(x[j] - x[i - 1]) < 16 and abs(y[j] - y[i - 1]) < 16:
                fixed[j] = fixed[i - 1]
                j += 1
    return fixed


def load_sprites(root: Path) -> dict[int, np.ndarray]:
    folder = root / "sprites"
    if not (folder / "index.json").exists():
        return {}
    index = json.loads((folder / "index.json").read_text())
    atlas = np.array(Image.open(folder / "atlas.png"))
    return {
        int(k): atlas[v["y"] : v["y"] + v["h"], v["x"] : v["x"] + v["w"]].copy()
        for k, v in index.items()
    }


def _attributes(run_folder: Path) -> dict[tuple[int, int], dict]:
    """GA genome results by (generation, individual_id)."""
    out: dict[tuple[int, int], dict] = {}
    for path in sorted((run_folder / "actions").glob("gen_*.parquet")):
        table = pl.read_parquet(path)
        wanted = [
            "generation", "individual_id", "fitness", "max_x", "stop", "bonus_mask", "frames",
            "letters", "target", "label", "progress",
        ]  # fmt: skip
        table = table.select([c for c in wanted if c in table.columns])
        for row in table.iter_rows(named=True):
            out[(row["generation"], row["individual_id"])] = row
    return out


def load_runs(config: DataConfig, selection: SelectionConfig) -> list[Run]:
    root = data_root(config)
    run_folder = root / "runs" / config.experiment_id
    replay_dir = run_folder / ("best/replays" if config.source == "best" else "replays")
    files = sorted(p for p in replay_dir.glob("*.parquet") if ".tmp" not in p.name)
    if not files:
        raise FileNotFoundError(f"no replay files in {replay_dir}")
    table = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    shown_maps = [config.map_id, *(p.map_id for p in config.panels)]
    if "map_id" in table.columns:
        table = table.filter(pl.col("map_id").is_in(shown_maps))
    offsets = load_scene(root, config).offsets() if config.panels else None

    generations = sorted(g for g in table["generation"].unique().to_list() if g is not None)
    wanted = set(generations)
    if selection.generations is not None:
        wanted &= set(selection.generations)
    if selection.generation_range is not None:
        lo, hi = selection.generation_range
        wanted = {g for g in wanted if lo <= g <= hi}
    if selection.every_kth_generation:
        wanted = {g for g in wanted if g % selection.every_kth_generation == 0}
    if generations:
        table = table.filter(pl.col("generation").is_in(sorted(wanted)))

    attributes = _attributes(run_folder)
    runs: list[Run] = []
    # GA best files hold one run per generation, keyed by generation. Go-Explore best files can
    # hold several routes found in the same iteration: then the episode id is the key.
    one_per_generation = (
        table.group_by("generation").agg(pl.col("episode_id").n_unique())["episode_id"].max() == 1
    )
    key_column = "generation" if config.source == "best" and one_per_generation else "episode_id"
    for (key,), rows in table.sort("frame").group_by([key_column], maintain_order=True):
        rows = rows.sort("frame")
        generation = rows["generation"][0]
        individual = rows["individual_id"][0]
        stops = [s for s in rows["stop"].to_list() if s is not None]
        attrs = attributes.get((generation, individual), {})
        x = rows["x"].to_numpy().astype(np.float32)
        y = rows["y"].to_numpy().astype(np.float32)
        map_ids = None
        if offsets is not None:
            map_ids = fix_transition_rows(rows["map_id"].to_numpy(), x, y)
            for map_id, (dx, dy) in offsets.items():
                on_map = map_ids == map_id
                x[on_map] += dx
                y[on_map] += dy
        runs.append(
            Run(
                key=int(key),  # type: ignore[arg-type]
                generation=generation,
                individual_id=individual,
                frames=rows["frame"].to_numpy(),
                x=x,
                y=y,
                map_ids=map_ids,
                sprite_id=rows["sprite_id"].fill_null(0).to_numpy(),
                sprite_dx=rows["sprite_dx"].fill_null(0).to_numpy(),
                sprite_dy=rows["sprite_dy"].fill_null(0).to_numpy(),
                stop=stops[-1] if stops else None,
                attributes={
                    "generation": generation,
                    "fitness": attrs.get("fitness"),
                    "max_x": float(rows["x"].max()),  # type: ignore[arg-type]
                    "stop": stops[-1] if stops else None,
                    "bonus_mask": attrs.get("bonus_mask"),
                    "letters": attrs.get("letters"),  # PPO races: KONG letters (bits K, O, N, G)
                    "target": attrs.get("target"),  # PPO races: 100% finish
                    "label": attrs.get("label"),  # name in the standings
                    "progress": attrs.get("progress"),  # PPO races: share of the route
                    "finish_seconds": (
                        attrs["frames"] / 60 if attrs.get("frames") is not None else None
                    ),
                },
            )
        )

    runs = _filter(runs, selection)
    return runs


def score(run: Run) -> float:
    """Fitness when known (GA), otherwise the furthest X."""
    value = run.attributes.get("fitness")
    if value is None:
        value = run.attributes.get("max_x")
    return float(value) if isinstance(value, int | float) else 0.0


def _filter(runs: list[Run], selection: SelectionConfig) -> list[Run]:
    if selection.stops is not None:
        runs = [r for r in runs if r.stop in selection.stops]
    if selection.episode_ids is not None:
        runs = [r for r in runs if r.key in set(selection.episode_ids)]
    by_generation: dict[int | None, list[Run]] = {}
    for run in runs:
        by_generation.setdefault(run.generation, []).append(run)
    for group in by_generation.values():
        group.sort(key=lambda r: -score(r))
        for rank, run in enumerate(group):
            run.attributes["rank"] = rank
    if selection.best_k_per_generation:
        limit = selection.best_k_per_generation
        runs = [r for r in runs if int(r.attributes["rank"] or 0) < limit]
    if selection.only_new_records:
        kept, best = [], float("-inf")
        for run in sorted(runs, key=lambda r: r.generation or 0):
            if score(run) > best + max(selection.record_min_gain, 1e-9):
                kept.append(run)
                best = score(run)
        runs = kept
    if selection.sample and len(runs) > selection.sample:
        runs = random.Random(selection.seed).sample(runs, selection.sample)
    if len(runs) > 1000:
        print(f"warning: {len(runs)} runs selected (more than 1000)")
    return runs


@dataclass
class SceneObjects:
    """The objects around one run (enemies, barrels, platforms), from dkl-ppo-race-scene.

    The race records only the Kongs; one run is played again to record the objects, so the
    movie can show them around the run the camera follows.
    """

    run_key: int  # the run the objects belong to (they follow its timeline)
    frames: np.ndarray  # sorted unique recorded frames
    starts: np.ndarray  # row range of each frame in the arrays below
    ends: np.ndarray
    x: np.ndarray  # composite world px of the image's top-left (panel offsets applied)
    y: np.ndarray
    image_id: np.ndarray
    images: dict[int, np.ndarray]  # (h, w) shades + 1, 0 = transparent

    def at(self, frame: float) -> range:
        """Rows of the last recorded frame at or before `frame` (empty after the run)."""
        i = int(np.searchsorted(self.frames, frame, side="right")) - 1
        if i < 0 or frame > self.frames[-1] + 4:
            return range(0)
        return range(int(self.starts[i]), int(self.ends[i]))


def load_scene_objects(
    run_folder: Path, offsets: dict[int, tuple[int, int]]
) -> SceneObjects | None:
    """scene/ of a race folder, or None. `offsets`: map id -> composite offset (shown maps)."""
    folder = run_folder / "scene"
    if not (folder / "objects.parquet").exists():
        return None
    info = json.loads((folder / "scene.json").read_text())
    table = pl.read_parquet(folder / "objects.parquet").filter(
        pl.col("map_id").is_in(list(offsets))
    )
    # Lower OAM index is drawn on top: within a frame, draw the highest index first.
    table = table.sort(["frame", "oam_index"], descending=[False, True])
    frames, starts = np.unique(table["frame"].to_numpy(), return_index=True)
    ends = np.append(starts[1:], len(table))
    x = table["x"].to_numpy().astype(np.float32)
    y = table["y"].to_numpy().astype(np.float32)
    map_ids = table["map_id"].to_numpy()
    for map_id, (dx, dy) in offsets.items():
        on_map = map_ids == map_id
        x[on_map] += dx
        y[on_map] += dy
    with np.load(folder / "images.npz") as archive:
        images = {int(k): archive[k] for k in archive.files}
    return SceneObjects(
        int(info["individual_id"]),
        frames,
        starts,
        ends,
        x,
        y,
        table["image_id"].to_numpy(),
        images,
    )
