"""Go-Explore configuration (spec Phase 5, Section 7)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field

from dkl_core.config import StrictModel


class CellConfig(StrictModel):
    width: int = 32  # px, one metatile
    height: int = 32


class LevelConfig(StrictModel):
    save_state: str = "jj_start_dk"
    main_map: int = 0x01
    # Bonus map ID -> bit in the bonus mask. A return from that map to the main map sets the bit.
    bonus_maps: dict[int, int] = {0x28: 0, 0x33: 1}
    # True: the bonus maps are not known in advance. Any other map is allowed; the trainer gives
    # each new map the next free bit (Archive.bonus_maps). Nobody needs to research the secrets
    # by hand, and the agents get no hint where they are.
    discover_bonus_maps: bool = False
    # True: a room left by falling below its floor is failed, and its bit is not set. In this
    # game a fall out of a bonus room returns the Kong to the main map like a real exit. Found on
    # levels 3 and 4: the best routes fell out of rooms 0x26 and 0x23 and still got the bit.
    fall_fails_room: bool = False
    # True (needs fall_fails_room): a fall out of a bonus room ends the run (S13), like a death.
    # Once a room is entered, completing it is the only way on; a run that failed the room only
    # explores routes that cannot reach 100%. (User suggestion, level 4.)
    room_fall_ends_run: bool = False
    # True: a finish counts only if every known bonus room was completed. Once a room is known,
    # a route that skips it (or fails it) is not a result. (User rule, level 4: the goal is 100%.)
    require_all_rooms: bool = False
    # True: the same for the KONG letters: a finish counts only if it has every letter seen in
    # any archive cell so far. (User rule, level 4.)
    require_all_letters: bool = False
    # Main-map areas a run must not enter (x0, y0, x1, y1 in level px, inclusive): entering one
    # ends the run (S14). For shortcuts that PPO cannot learn. Level 7 (user, 18 Dec 2026): the
    # barrel cannon above the start post needs an enemy pulled in and a frame-exact bounce;
    # 100% does not need it. An optional fifth value is a bonus bit: the area is a roadblock only
    # while that room is not taken yet. Level 6 (user, 19 Dec 2026): drop from the cliff and go
    # left into room 0x38 first, not past it to the right and back later.
    forbidden_areas: list[tuple[int, int, int, int] | tuple[int, int, int, int, int]] = []
    # Rules for a level that goes up (climb.py; user, 23 Dec 2026, level 4). no_bounce_on: a
    # bounce on one of these object types ends a Go-Explore run (S15). max_descent: standing this
    # many px below the highest place so far ends the run (S16, Go-Explore and route PPO).
    no_bounce_on: list[int] = []
    # Bonus map ID -> KONG letters (bits 3 to 0 = K, O, N, G) that a run must have when it leaves
    # that room; without them it ends (S17). For letters that cannot be fetched later: on level 4
    # K and O are below or in the first room, and max_descent allows no way back.
    room_needs_letters: dict[int, int] = {}
    max_descent: int | None = Field(default=None, ge=1)


class ExploreConfig(StrictModel):
    actions: list[int] = [0, 1, 2, 3, 4, 5, 6, 7]  # IDs in the default action set
    budget_genes: int = 50  # S11: genes per exploration run
    hold_min: int = Field(default=2, ge=1)
    hold_max: int = Field(default=16, ge=1)
    # Random play that changes the action every gene only shakes in place; repeating the
    # previous action most of the time gives runs that actually travel.
    repeat_probability: float = 0.9
    no_new_cell_frames: int = 300  # S06 (Phase 5 form)


class SelectionConfig(StrictModel):
    front_bonus: float = 3.0  # weight factor for cells that recently found new cells
    front_window: int = 5  # iterations
    # Extra weight for cells with more bonus bits: those routes are rare and slower, so
    # without help they get few runs compared to the many plain cells around them.
    bonus_bit_weight: float = 2.0
    # The same for each KONG letter in the cell key. 1.0 = letters get no extra exploration.
    letter_weight: float = 1.0
    # The same for cells inside a bonus room (any map but the main map). 1.0 = off.
    room_weight: float = 1.0
    # Weight factor (times_seen + 1) ** -seen_power: favour cells that runs rarely pass through.
    # Added on level 4: the whole map was covered but one KONG letter was never touched.
    seen_power: float = 0.0
    # Share of each iteration's runs that start in a bonus room: in rooms no cell has completed
    # yet, or in all rooms once every room is completed. 0.0 = off (weights only).
    room_share: float = 0.0
    # The share once every room has been completed by some cell (None = room_share). Then the
    # runs are needed for speed along the whole route, most of which is outside the rooms.
    room_share_done: float | None = None
    # Weight factor for cells where the Kong rides an animal buddy. Buddies are often needed for
    # bonus rooms (Rambi wall on Jungle Jaunt, Expresso in level 4 room 0x23). 1.0 = off.
    animal_weight: float = 1.0


class SeedConfig(StrictModel):
    # Action list (genes) that seeds the archive, e.g. the best GA genome. Empty: one random run.
    ga_population: str | None = "ga_jj_001"  # run folder with population.json (elite 0 = best)
    # Or: a Go-Explore run whose best finish seeds the archive. Its discovered bonus maps are
    # copied too, so the seed route replays through the rooms (e.g. a re-run with other cells).
    route_from: str | None = None


class PolishConfig(StrictModel):
    """GA polish of a finished route (spec Phase 5, Section 7.5)."""

    population: int = Field(default=56, ge=2)  # a multiple of the worker count fills the pool
    elite: int = Field(default=4, ge=1)
    tournament: int = Field(default=3, ge=1)
    # Each child gets 1 to max_edits small edits in one window at a random point. A route is
    # open-loop, so an edit changes everything after it; few, local edits keep most children
    # on a route that still finishes (Phase 3: spread-out mutations broke most finished runs).
    max_edits: int = Field(default=3, ge=1)
    window: int = Field(default=12, ge=1)  # genes
    hold_delta: int = Field(default=4, ge=1)
    # Edit weights: shorter holds and deleted genes save frames directly.
    weights: dict[str, float] = {
        "shorten": 0.35,
        "hold": 0.2,
        "action": 0.2,
        "delete": 0.15,
        "insert": 0.1,
    }
    max_generations: int = 1000
    stall_generations: int = 50  # SPEC.md 7.2
    record_top: int = Field(default=5, ge=0)  # best runs per generation kept for movies


class GoExploreConfig(StrictModel):
    experiment_id: str
    level: LevelConfig = LevelConfig()
    cell: CellConfig = CellConfig()
    explore: ExploreConfig = ExploreConfig()
    selection: SelectionConfig = SelectionConfig()
    seed_route: SeedConfig = SeedConfig()
    polish: PolishConfig = PolishConfig()
    runs_per_iteration: int = 64
    workers: int = 2
    max_iterations: int = 1000
    checkpoint_every: int = 10  # iterations
    seed: int = 0

    @classmethod
    def load(cls, path: Path, overrides: list[str] | None = None) -> GoExploreConfig:
        data = yaml.safe_load(path.read_text()) or {}
        for override in overrides or []:
            key, _, raw = override.partition("=")
            target = data
            *parents, leaf = key.split(".")
            for part in parents:
                target = target.setdefault(part, {})
            target[leaf] = yaml.safe_load(raw)
        return cls.model_validate(data)


def in_forbidden_area(
    areas: list[tuple[int, int, int, int] | tuple[int, int, int, int, int]],
    x: float,
    y: float,
    bonus_mask: int,
) -> bool:
    """True when (x, y) is in an area of LevelConfig.forbidden_areas that applies now."""
    for area in areas:
        x0, y0, x1, y1 = area[:4]
        if len(area) == 5 and bonus_mask >> area[4] & 1:
            continue  # its room is taken: the roadblock is open
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False
