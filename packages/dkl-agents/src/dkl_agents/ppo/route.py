"""The reference route for PPO: waypoints, start states and inputs from a Go-Explore archive.

The route is the fastest archive finish that meets the target (default 100%). It is replayed once
with the Go-Explore runner, so its waypoints get the same cells, bonus mask and letters as in the
archive, and a save state at the first frame in each cell.

A waypoint is a cell key without the carry and animal fields, plus a rope flag: (map, column,
row, bonus mask, letters, climbing). With the mask and the letters in the key, a run that skipped
a room or a letter cannot match the later waypoints, so the progress reward itself steers to 100%.

The rope flag: on Jungle Jaunt the hidden rope into bonus room 0x28 pulls the Kong up through the
cells it fell through, for 166 frames. Without the flag those cells were already visited, so the
whole rope ride had no waypoint and the agent never learned to take it (ppo_route_jj_002 stalled
at the rope for 750 k steps). The waypoints are traced frame by frame for the same reason: the
runner's arrivals only see its own cell key.
"""

from __future__ import annotations

import pickle
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dkl_core import paths

from ..goexplore.archive import Archive, describe, split_category
from ..goexplore.config import CellConfig
from ..goexplore.runner import FINISHING, Gene, Runner, compress
from .route_config import RoutePPOConfig

WaypointKey = tuple[int, int, int, int, int, int]  # map, column, row, mask, letters, climbing
CLIMBING_ROPE = 0x23  # player_state value (memory_map.yaml, V06)


@dataclass(frozen=True)
class Waypoint:
    map_id: int
    column: int
    row: int
    bonus_mask: int
    letters: int
    climbing: int  # 1 while on a rope (player_state CLIMBING_ROPE)
    frames: int  # level frames at which the reference route enters the cell
    state: bytes  # zlib-compressed save state at that frame

    @property
    def key(self) -> WaypointKey:
        return (
            self.map_id, self.column, self.row, self.bonus_mask, self.letters, self.climbing
        )  # fmt: skip


@dataclass(frozen=True)
class ArchiveStart:
    """An archive state next to the route: another way into (or past) a waypoint."""

    waypoint: int  # index the tracker starts at (the next waypoint gives progress)
    frames: int
    bonus_mask: int
    letters: int
    state: bytes  # zlib-compressed


@dataclass
class Route:
    source_run: str
    category: int
    frames: int
    genes: list[Gene]
    bonus_maps: dict[int, int]
    target_mask: int
    target_letters: int
    cell_width: int
    cell_height: int
    waypoints: list[Waypoint]
    archive_starts: list[ArchiveStart] = field(default_factory=list)
    # Per frame of the reference route: (level frame, map, x, y). For path shaping near hard
    # spots. None in route files written before it existed (load_or_build adds it).
    path: np.ndarray | None = None

    def index(self) -> dict[WaypointKey, list[int]]:
        result: dict[WaypointKey, list[int]] = {}
        for i, waypoint in enumerate(self.waypoints):
            result.setdefault(waypoint.key, []).append(i)
        return result

    def meets_target(self, bonus_mask: int, letters: int) -> bool:
        return (
            bonus_mask & self.target_mask == self.target_mask
            and letters & self.target_letters == self.target_letters
        )

    def save(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)

    @staticmethod
    def load(path: Path) -> Route:
        with path.open("rb") as file:
            return pickle.load(file)


def route_path(config: RoutePPOConfig) -> Path:
    name = f"route_{config.level_name}.pkl" if config.level_name else "route.pkl"
    return paths.run_dir(config.experiment_id) / name


def build_route(config: RoutePPOConfig, log=print) -> Route:
    archive = Archive.load(paths.run_dir(config.route.archive_run) / "archive.pkl")
    # Archives pickled before map discovery have no `bonus_maps`: the config lists the maps.
    bonus_maps = dict(getattr(archive, "bonus_maps", None) or config.level.bonus_maps)
    target_mask = (1 << len(bonus_maps)) - 1 if config.target.all_rooms else 0
    target_letters = 0b1111 if config.target.all_letters else 0

    category = config.route.category
    if category is None:
        meeting = [
            (finish.frames, cat)
            for cat, finish in archive.finishes.items()
            if _meets(*split_category(cat), target_mask, target_letters)
        ]
        if not meeting:
            raise SystemExit(
                f"{config.route.archive_run}: no finish meets the target "
                f"(mask {target_mask:b}, letters {target_letters:04b})"
            )
        category = min(meeting)[1]
    finish = archive.finishes[category]
    log(f"reference route: {describe(category)}, {finish.frames} frames, {len(finish.genes)} genes")

    level = config.level.model_copy(update={"bonus_maps": bonus_maps})
    cell = CellConfig(width=config.route.cell_width, height=config.route.cell_height)
    runner = Runner(level, cell, no_new_cell_frames=1 << 30)
    trace = _Trace(runner, level.main_map, bonus_maps, cell)
    try:
        result = runner.run(
            None, [], 0, 0, finish.genes, best_frames={}, stop_at_budget=False,
            on_frame=trace, record_arrivals=False,
        )  # fmt: skip
    finally:
        runner.close()
    if not (
        result.finished and _meets(result.bonus_mask, result.letters, target_mask, target_letters)
    ):
        raise SystemExit(
            f"the reference route does not replay to the target under this level config: stop "
            f"{result.stop}, mask {result.bonus_mask:b}, letters {result.letters:04b}. Check "
            f"fall_fails_room and the bonus maps."
        )

    waypoints = trace.waypoints
    path = np.asarray(trace.path, np.float64)

    route = Route(
        source_run=config.route.archive_run,
        category=category,
        frames=result.frames,
        genes=list(finish.genes),
        bonus_maps=bonus_maps,
        target_mask=target_mask,
        target_letters=target_letters,
        cell_width=cell.width,
        cell_height=cell.height,
        waypoints=waypoints,
        path=path,
    )
    route.archive_starts = _archive_starts(archive, route, config.route.max_archive_starts)
    log(
        f"  {len(waypoints)} waypoints, {len(route.archive_starts)} archive starts, "
        f"replay {result.frames} frames"
    )
    return route


class _Trace:
    """Runner on_frame callback: a waypoint (with a save state) at the first frame in each key."""

    def __init__(self, runner: Runner, main_map: int, bonus_maps: dict[int, int], cell: CellConfig):
        self.runner = runner
        self.main_map = main_map
        self.bonus_maps = bonus_maps
        self.cell = cell
        self.mask = 0
        self.letters = 0
        self.previous_map = main_map
        self.seen: set[WaypointKey] = set()
        self.waypoints: list[Waypoint] = []
        self.path: list[tuple[int, int, float, float]] = []

    def __call__(self, frames: int) -> None:
        runner = self.runner
        map_id = runner.read("location")
        # The runner's rule (the reference route never falls out of a room, checked above).
        if map_id == self.main_map and self.previous_map in self.bonus_maps:
            self.mask |= 1 << self.bonus_maps[self.previous_map]
        self.previous_map = map_id
        # The letter byte reads 0 for some frames at a bonus room transition (measured on Jungle
        # Jaunt). Letters are never lost in a level: keep them.
        self.letters |= runner.letters()
        player_state = runner.read("player_state")
        if player_state == FINISHING:
            return  # the run stops on this frame; the env never counts a waypoint here
        x, y = runner.position()
        self.path.append((frames, map_id, x, y))
        climbing = int(player_state == CLIMBING_ROPE)
        key = (
            map_id, int(x) // self.cell.width, int(y) // self.cell.height, self.mask,
            self.letters, climbing,
        )  # fmt: skip
        if key not in self.seen:
            self.seen.add(key)
            self.waypoints.append(Waypoint(*key, frames=frames, state=compress(runner.save())))


def _meets(mask: int, letters: int, target_mask: int, target_letters: int) -> bool:
    return mask & target_mask == target_mask and letters & target_letters == target_letters


def _archive_starts(archive: Archive, route: Route, limit: int) -> list[ArchiveStart]:
    """Archive cells on the route or next to it (same map, mask and letters)."""
    index = route.index()
    starts: list[ArchiveStart] = []
    for key, entry in archive.entries.items():
        base = (key.map_id, key.column, key.row, key.bonus_mask, key.letters, 0)
        rope = base[:5] + (1,)
        if base in index or rope in index:
            waypoint = index[base if base in index else rope][0]
        else:
            # A neighbour cell: start one waypoint before the nearest route cell, so reaching
            # the route again is progress.
            around = [
                (key.map_id, key.column + dc, key.row + dr, key.bonus_mask, key.letters, 0)
                for dc in (-1, 0, 1)
                for dr in (-1, 0, 1)
            ]
            near = [index[k][0] for k in around if k in index]
            if not near:
                continue
            waypoint = max(min(near) - 1, -1)
        starts.append(
            ArchiveStart(waypoint, entry.frames, key.bonus_mask, key.letters, entry.state)
        )
    if len(starts) > limit:
        # Seeded: the same archive and config give the same starts (determinism rule).
        starts = random.Random(0).sample(starts, limit)
    starts.sort(key=lambda s: s.waypoint)
    return starts


def load_or_build(config: RoutePPOConfig, log=print) -> Route:
    path = route_path(config)
    if path.exists():
        route = Route.load(path)
        if getattr(route, "path", None) is None:
            # Written before the per-frame path existed: rebuild it (same route, same waypoints).
            fresh = build_route(config, log)
            if [w.key for w in fresh.waypoints] != [w.key for w in route.waypoints]:
                raise SystemExit("rebuilt route has other waypoints; start a new experiment")
            route.path = fresh.path
            route.save(path)
        return route
    route = build_route(config, log)
    path.parent.mkdir(parents=True, exist_ok=True)
    route.save(path)
    return route
