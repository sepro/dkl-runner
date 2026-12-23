"""PPO environment on a reference route: Go-Explore's 100% rules inside DKLEnv.

Three plug-ins share one `RouteTracker`:

- RouteTracker (DKLEnv stops): the Go-Explore runner's stop rules, bonus mask with the room
  fall rule, KONG letters, and the waypoint index along the reference route.
- RouteReward: waypoints, rooms, letters, finish with time, damage, time per step.
- RouteObservation: the screen (space-to-depth plus sprite mask, 4 frames) and a vector of
  game facts and route features.

The tracker's rules are ported from `goexplore.runner.Runner.run`. The test
`test_route_env_replays_reference` replays the reference route through this env and checks that
it gives the same finish, frames, mask and letters as the runner.
"""

from __future__ import annotations

import io
import zlib
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from dkl_core.capture.render import (
    LEVEL_MAP,
    LEVEL_MAP_END,
    METATILE,
    ORIGIN_PX,
    WIDTH_TABLE,
    level_rows,
)
from dkl_core.capture.sprites import OAM, OAM_END
from dkl_core.emu import DKLEmulator
from dkl_core.env import DKLEnv, EnvConfig, EpisodeContext, GameState, Observer
from dkl_core.env.actions import EXTENDED_ACTION_SET
from dkl_core.env.interfaces import ObservationBuilder, RewardFunction
from dkl_core.env.stop import TERMINATING
from dkl_core.observers import EpisodeLog, ReplayRecorder
from dkl_core.tools.explore import list_objects

from ..goexplore.climb import ClimbRules
from ..goexplore.config import LevelConfig, in_forbidden_area
from ..goexplore.runner import (
    CARRYING,
    DYING,
    FINISHING,
    RIDING_EXPRESSO,
    RIDING_RAMBI,
)
from .route import CLIMBING_ROPE, Route
from .route_config import RewardSettings, RouteEnvSettings, RoutePPOConfig
from .screen_pack import pack_screen

# player_state values (memory_map.yaml, V06)
SWIMMING, CROUCHING, ROLLING, ON_GROUND = 0x22, 0x26, 0x27, 0x28
LCDC, WY = 0xFF40, 0xFF4A  # hardware registers: LCD control, window (HUD) top line
DAMAGE_STOPS = frozenset({"S01", "S02", "S03", "S04", "S08", "S13", "S14", "S16"})
VECTOR_SIZE = 30
BUTTON_INPUTS = 5  # extra values with env.button_inputs, after the others (a teacher cuts them off)
JUMPING = 0x29  # player_state value
WALK_SPEED, FULL_SPEED = 1.34, 2.25  # px per frame (measured)
ROLL_FRAMES = 35  # a roll from standing turns into a run after this many frames with B held
RUN_SPEED = 2.0  # px per frame: running is 2.25, a roll from standing 1.66, walking 1.34 (measured)

# Screen shade -> darkness. PyBoy draws the 4 DMG shades as 255, 153, 85, 0 (measured). Darker =
# higher, so the empty (white) background is 0.
SHADE_LUT = np.zeros(256, np.uint8)
SHADE_LUT[[255, 153, 85, 0]] = [0, 85, 170, 255]


@dataclass(frozen=True)
class StartInfo:
    mode: str  # "level", "curriculum", "archive"
    waypoint: int  # last waypoint already reached (-1 at the level start)
    frames: int  # level frames at the start state
    bonus_mask: int
    letters: int = 0  # letters known at the start (the RAM byte can read 0 at a room transition)


# Object types that are not enemies (dkl_core.tools.explore.KNOWN_OBJECT_TYPES): no defeat there.
NOT_ENEMIES = frozenset(
    {0x616E, 0xE16E, 0x3904, 0x65BE, 0x4A66, 0x4478, 0x513F, 0x0D25, 0x55B7, 0x37F5, 0x4547}
)
DEFEAT_REACH_X = 24  # px: an enemy this close under a bounce counts as the bounce's target
DEFEAT_REACH_Y = 48
DEFEAT_ROLL_Y = 24  # px: a roll hits an enemy at about the Kong's height
DEFEAT_FALL = 48  # px below its place at the bounce: a stomped enemy falls off the screen
DEFEAT_WINDOW = 90  # frames to see that fall


class DefeatWatch:
    """Counts enemies the Kong defeats by a bounce or a roll (user, 19 Dec 2026: reward taking
    enemies out).

    Found on level 6 with a Slippa: after a drop onto it the Kong bounces (falling, then rising,
    still in the jump state) with the enemy just below; after a roll into it (rolling state, same
    height, about 20 px apart) the Kong rolls on. In both cases the enemy keeps its object type,
    rises a little and falls about 100 px off the screen. Tires also make the Kong bounce but do not
    fall, so a contact counts only when the object then falls DEFEAT_FALL px.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.pending: list[tuple[int, int, float, int]] = []  # slot, type, y at contact, frame
        self.defeats = 0

    def update(self, objects, frame: int, x: float, y: float, bounce: bool, rolling: bool) -> int:
        """Call on main-map frames with a bounce, a roll or pending contacts. Returns the enemies
        defeated on this frame."""
        by_slot = {o.slot: o for o in objects}
        for o in objects:
            if o.update_function in NOT_ENEMIES or any(p[0] == o.slot for p in self.pending):
                continue
            near_x = abs(o.x - x) <= DEFEAT_REACH_X
            under = bounce and near_x and -8 <= o.y - y <= DEFEAT_REACH_Y
            beside = rolling and near_x and abs(o.y - y) <= DEFEAT_ROLL_Y
            if under or beside:
                self.pending.append((o.slot, o.update_function, o.y, frame))
        defeated, keep = 0, []
        for slot, kind, y0, f0 in self.pending:
            o = by_slot.get(slot)
            if o is None or o.update_function != kind or frame - f0 > DEFEAT_WINDOW:
                continue
            if o.y - y0 >= DEFEAT_FALL:
                defeated += 1
            else:
                keep.append((slot, kind, y0, f0))
        self.pending = keep
        self.defeats += defeated
        return defeated


class RouteTracker:
    """Stop rules, bonus mask, letters and route progress (DKLEnv `stops` plug-in)."""

    def __init__(self, route: Route, level: LevelConfig, settings: RouteEnvSettings) -> None:
        self.route = route
        self.level = level
        self.settings = settings
        self.index = route.index()
        self.allowed = {level.main_map, *route.bonus_maps}
        self.room_floors: dict[int, float] = {}
        self.start_info = StartInfo("level", -1, 0, 0)
        self.emulator: DKLEmulator | None = None
        self.max_x = 0.0
        self.max_x_frame = 0
        self.defeat_watch = DefeatWatch()
        self.previous_dy = 0.0
        self.new_defeats = 0
        self.new_useless_jumps = 0
        self.useless_jumps = 0
        self.jump_from: tuple[int, int, int, int] | None = None
        self.jump_rose = False
        # Only the descent rule: a bounce on an enemy is allowed (and rewarded) in PPO.
        self.climb = ClimbRules([], level.max_descent, list)

    def bind(self, emulator: DKLEmulator) -> None:
        self.emulator = emulator
        self.rom = np.frombuffer(emulator.rom.read_bytes(), np.uint8)

    def prepare(self, start: StartInfo) -> None:
        self.start_info = start

    # --- DKLEnv stop interface -------------------------------------------------------------

    def reset(self, start: GameState) -> None:
        info = self.start_info
        self.waypoint = self.start_waypoint = info.waypoint
        self.frame_offset = info.frames
        self.mask = info.bonus_mask
        self.letters = self._letters() | info.letters
        self.lives, self.kong, self.partner = start.lives, start.kong, start.partner
        self.previous_map, self.previous_state = start.map_id, start.player_state
        self.room_y = 0.0
        if start.map_id != self.level.main_map:
            # A saved state can be a room's last frame (see Runner.run).
            self.room_y = start.y
            if self.level.fall_fails_room:
                self._room_floor(start.map_id)
        self.last_progress_frame = 0
        self.frames = self.run_frames = self.jump_frames = 0
        self.previous_x = start.x
        self.speed = 0.0  # px per frame, either direction, on the last frame
        self.roll_frames = 0  # length of the current roll
        self.ground_momentum = 0.0  # on the last frame on the ground
        self.fall_momentum = 0.0  # kept from the ground while falling off a ledge
        self.previous_y = start.y
        self.waypoint_momentum = 0.0  # since the last reward: waypoints gained x momentum
        self.ahead = 0.0  # frames ahead of the reference at the last waypoint
        self.max_x, self.max_x_frame = start.x, 0
        self.defeat_watch.reset()
        self.climb.reset()
        self.previous_dy = 0.0
        self.useless_jumps = 0
        self.jump_from = None
        self.stop: str | None = None
        self.clear_events()

    def check(self, state: GameState, step: int) -> str | None:
        map_id, player_state = state.map_id, state.player_state
        stop = self._stop(state)
        if self.climb.active and not stop:
            on_main = map_id == self.level.main_map
            stop = self.climb.check(player_state, state.x, state.y, on_main)
        if map_id != self.level.main_map:
            self.room_y = state.y
            if self.level.fall_fails_room and map_id not in self.room_floors:
                self._room_floor(map_id)
        if map_id == self.level.main_map and self.previous_map != map_id:
            fell = (
                self.level.fall_fails_room
                and self.previous_map in self.room_floors
                and self.room_y >= self.room_floors[self.previous_map]
            )
            bit = self.route.bonus_maps.get(self.previous_map)
            if bit is not None and not fell:
                if not self.mask >> bit & 1:
                    self.new_bits += 1
                self.mask |= 1 << bit
            elif bit is not None and self.level.room_fall_ends_run and not stop:
                stop = "S13"
        self.frames += 1
        speed = abs(state.x - self.previous_x)
        # 8 and more: a map change moves the Kong across the world in one frame.
        self.speed = speed if speed < 8 else 0.0
        dy = state.y - self.previous_y
        if map_id == self.level.main_map and self.emulator is not None:
            bounce = (
                player_state == JUMPING
                and self.previous_state == JUMPING
                and self.previous_dy > 0
                and dy < 0
            )
            rolling = player_state == ROLLING
            if bounce or rolling or self.defeat_watch.pending:
                objects = list_objects(self.emulator)
                self.new_defeats += self.defeat_watch.update(
                    objects, self.frames, state.x, state.y, bounce, rolling
                )
        self.previous_dy = dy if abs(dy) < 32 else 0.0  # a map change moves the Kong far
        self._check_jump(state, dy)  # before previous_state is set to this frame's state
        if player_state != JUMPING or state.y < self.previous_y:
            self.fall_momentum = 0.0  # on the ground, or rising: a jump or a bounce
        elif self.previous_state in (ROLLING, ON_GROUND):
            self.fall_momentum = self.ground_momentum  # ran or rolled off a ledge
        self.previous_y = state.y
        self.roll_frames = self.roll_frames + 1 if player_state == ROLLING else 0
        if player_state in (ROLLING, ON_GROUND):
            self.ground_momentum = self.momentum()
        self.run_frames += self.speed >= RUN_SPEED
        self.jump_frames += player_state == JUMPING
        self.previous_x = state.x
        self.previous_map, self.previous_state = map_id, player_state

        # OR: the letter byte reads 0 for some frames at a room transition, and letters are never
        # lost in a level. Without it every room transition paid the letter reward again.
        letters = self._letters() | self.letters
        if letters != self.letters:
            self.new_letters += bin(letters & ~self.letters).count("1")
            self.letters = letters

        if not stop:
            self._advance(state)
            if state.frame - self.last_progress_frame >= self.settings.no_progress_frames:
                stop = "S06"
            elif step >= self.settings.max_steps:
                stop = "S07"
        if state.x > self.max_x + 1:
            self.max_x, self.max_x_frame = state.x, state.frame
        self.stop = stop
        return stop

    # --- helpers ---------------------------------------------------------------------------

    def clear_events(self) -> None:
        self.waypoints_gained = 0
        self.waypoint_momentum = 0.0
        self.new_bits = 0
        self.new_letters = 0
        self.new_defeats = 0
        self.new_useless_jumps = 0

    def level_frames(self, state: GameState) -> int:
        return self.frame_offset + state.frame

    def momentum(self) -> float:
        """0 at walking speed or less, 1 at running speed. A roll counts as a run in the making.

        A fall off a ledge keeps the momentum of the ground: it is as slow as a jump (1.62) but half
        as long, and it lands in a full run.
        """
        speed = (self.speed - WALK_SPEED) / (FULL_SPEED - WALK_SPEED)
        # A roll whose B was released stops dead: the potential then drops to 0 at once.
        roll = min(self.roll_frames / ROLL_FRAMES, 1.0) if self.speed > WALK_SPEED else 0.0
        fall = self.fall_momentum if self.speed > WALK_SPEED else 0.0
        return float(np.clip(max(speed, roll, fall), 0.0, 1.0))

    def target_met(self) -> bool:
        return self.route.meets_target(self.mask, self.letters)

    def progress(self) -> float:
        return (self.waypoint + 1) / len(self.route.waypoints)

    def summary(self, state: GameState) -> dict[str, Any]:
        finished = self.stop == "S05"
        return {
            "start_mode": self.start_info.mode,
            "start_waypoint": self.start_waypoint,
            "waypoint": self.waypoint,
            "progress": self.progress(),
            "level_frames": self.level_frames(state),
            "bonus_mask": self.mask,
            "letters": self.letters,
            "defeats": self.defeat_watch.defeats,
            "useless_jumps": self.useless_jumps,
            "stop": self.stop,
            "finished": finished,
            "target": finished and self.target_met(),
            "run_share": self.run_frames / max(self.frames, 1),
            "jump_share": self.jump_frames / max(self.frames, 1),
        }

    def _check_jump(self, state: GameState, dy: float) -> None:
        """A jump that lands with nothing gained is useless (user, 19 Dec 2026: penalise jumping
        for no reason). Gained: a new waypoint, an enemy defeated, a room bit or a letter since
        the take-off. Airtime without a rise is a fall off a ledge, not a jump. (The Kong does not
        rise on the take-off frame itself, so the rise is looked for during the whole airtime.)"""
        ps, before = state.player_state, self.previous_state
        if ps == JUMPING and before in (ON_GROUND, ROLLING, CROUCHING):
            self.jump_from = (self.waypoint, self.defeat_watch.defeats, self.mask, self.letters)
            self.jump_rose = False
        elif state.map_id != self.previous_map:
            self.jump_from = None
        elif ps == JUMPING and dy < 0:
            self.jump_rose = True
        elif before == JUMPING and ps in (ON_GROUND, ROLLING) and self.jump_from is not None:
            gained = self.jump_from != (
                self.waypoint,
                self.defeat_watch.defeats,
                self.mask,
                self.letters,
            )
            useless = self.jump_rose and not gained
            self.new_useless_jumps += useless
            self.useless_jumps += useless
            self.jump_from = None

    def _advance(self, state: GameState) -> None:
        key = (
            state.map_id,
            int(state.x) // self.route.cell_width,
            int(state.y) // self.route.cell_height,
            self.mask,
            self.letters,
            int(state.player_state == CLIMBING_ROPE),
        )
        indices = self.index.get(key)
        if not indices:
            return
        limit = self.waypoint + self.settings.lookahead
        fall_skip = self.settings.fall_skip
        if fall_skip is not None and state.player_state == JUMPING and self.previous_dy > 0:
            limit = min(limit, self.waypoint + fall_skip)
        ahead = [i for i in indices if self.waypoint < i <= limit]
        if not ahead:
            return
        best = max(ahead)  # the furthest match: a shortcut is worth its skipped waypoints
        self.waypoints_gained += best - self.waypoint
        self.waypoint_momentum += (best - self.waypoint) * self.momentum()
        self.waypoint = best
        self.last_progress_frame = state.frame
        self.ahead = float(self.route.waypoints[best].frames - self.level_frames(state))

    def _stop(self, state: GameState) -> str | None:
        """Runner._stop, on the frame's GameState."""
        if state.player_state == FINISHING:
            return "S05"
        if state.player_state == DYING:
            return "S03"
        if state.lives < self.lives:
            return "S04"
        if state.kong != self.kong:
            return "S01"
        if self.partner and not state.partner:
            return "S02"
        if state.map_id not in self.allowed:
            return "S08"
        # As Runner._stop: an area the run must not enter ends it as a failure (level 7, 19 Dec:
        # the corner left of the start, where the policy stood for 10 s in every test).
        if state.map_id == self.level.main_map and in_forbidden_area(
            self.level.forbidden_areas, state.x, state.y, self.mask
        ):
            return "S14"
        if (
            self.previous_state == RIDING_RAMBI
            and state.player_state != RIDING_RAMBI
            and state.map_id == self.previous_map == self.level.main_map
        ):
            return "S03"  # spec O04: losing Rambi on the main map counts as a hit
        return None

    def _letters(self) -> int:
        assert self.emulator is not None
        return self.emulator.read("kong_letters") >> 4  # bits 7 to 4 = K, O, N, G

    def _room_floor(self, map_id: int) -> float:
        """Runner.room_floor: world y of the bottom of the loaded room (cached once loaded)."""
        if map_id not in self.room_floors:
            assert self.emulator is not None
            width = int(self.rom[WIDTH_TABLE + map_id])
            memory = self.emulator.pyboy.memory
            level = np.array(memory[LEVEL_MAP:LEVEL_MAP_END], np.uint8)
            rows = level_rows(level, width)
            if rows > 32:  # not loaded yet
                return float("inf")
            self.room_floors[map_id] = ORIGIN_PX + rows * METATILE
        return self.room_floors[map_id]


class RouteReward(RewardFunction):
    def __init__(self, tracker: RouteTracker, settings: RewardSettings, gamma: float = 1.0) -> None:
        self.tracker = tracker
        self.settings = settings
        self.gamma = gamma
        self._momentum = 0.0
        self.hard_spots: list[int] = []  # set by RouteEnv.set_hard_spots
        self._segments: dict[int, np.ndarray] = {}  # hard spot -> (n, 3) map, x, y of the path
        self._potential = 0.0
        # Per waypoint: centre y of the last main-map waypoint at or before it (NaN before the first
        # one).
        # A room waypoint keeps the height of the main-map waypoint before the room.
        route, main_map = tracker.route, tracker.level.main_map
        self._route_y = np.full(len(route.waypoints), np.nan)
        last = np.nan
        for i, w in enumerate(route.waypoints):
            if w.map_id == main_map:
                last = w.row * route.cell_height + route.cell_height / 2
            self._route_y[i] = last
        self._fall = 0.0

    def reset(self, state: GameState) -> None:
        self._potential = self.potential(state)
        self._momentum = self.tracker.momentum()
        self._fall = self.fall_potential(state)

    def fall_potential(self, state: GameState) -> float:
        """Minus the height below the route (32 px units, past the tolerance); 0 in a room."""
        s, t = self.settings, self.tracker
        if s.fall_shaping <= 0 or t.waypoint < 0 or state.map_id != t.level.main_map:
            return 0.0
        route_y = self._route_y[t.waypoint]
        if np.isnan(route_y):
            return 0.0
        below = (state.y - route_y - s.fall_tolerance) / 32  # y grows downwards
        return -min(max(below, 0.0), s.fall_cap)

    def potential(self, state: GameState) -> float:
        """Minus the distance to the reference path (32 px units) before a hard spot, else 0."""
        s, t = self.settings, self.tracker
        path = t.route.path
        if s.path_shaping <= 0 or path is None:
            return 0.0
        for spot in self.hard_spots:
            if not spot - s.path_back <= t.waypoint < spot:
                continue
            segment = self._segments.get(spot)
            if segment is None:
                waypoints = t.route.waypoints
                first = waypoints[max(spot - s.path_back, 0)].frames
                last = waypoints[spot].frames + 40  # through the hard spot itself
                rows = path[(path[:, 0] >= first) & (path[:, 0] <= last)]
                segment = self._segments[spot] = rows[:, 1:]
            same = segment[segment[:, 0] == state.map_id]
            if len(same) == 0:
                return 0.0
            distance = np.hypot(same[:, 1] - state.x, same[:, 2] - state.y).min()
            return -float(distance) / 32
        return 0.0

    def __call__(self, previous: GameState, current: GameState, stop: str | None) -> float:
        t, s = self.tracker, self.settings
        reward = s.step + s.waypoint * t.waypoints_gained
        reward += s.momentum_waypoint * t.waypoint_momentum
        if s.path_shaping > 0:
            potential = self.potential(current)
            reward += s.path_shaping * (potential - self._potential)
            self._potential = potential
        if s.fall_shaping > 0:
            fall = self.fall_potential(current)  # kept at the end: a run that ends low pays for it
            reward += s.fall_shaping * (fall - self._fall)
            self._fall = fall
        if s.momentum > 0:
            # 0 at the end of an episode: the potential then never changes which policy is best.
            momentum = 0.0 if stop else t.momentum()
            reward += s.momentum * (self.gamma * momentum - self._momentum)
            self._momentum = momentum
        reward += s.bonus_room * t.new_bits + s.letter * t.new_letters
        reward += s.enemy_defeat * t.new_defeats - s.useless_jump * t.new_useless_jumps
        t.clear_events()
        if stop == "S05" and t.target_met():
            reward += s.finish + s.finish_time_scale * (
                s.finish_time_base - t.level_frames(current)
            )
        elif stop in DAMAGE_STOPS:
            reward += s.damage
        elif stop == "S06" and s.stall is not None:
            reward += s.stall
        return reward


class RouteObservation(ObservationBuilder):
    """Dict observation: "screen" (H/2, W/2, 5 x stack) uint8 and "vector" (VECTOR_SIZE,) float.

    Screen: the level area at full resolution, packed without loss by space-to-depth (each 2 x 2
    pixel block becomes 4 channels), plus one sprite-mask channel from OAM (sprites and background
    can have the same shade). A bilinear resize to 84 x 84 blurred 1 to 2 px objects.
    """

    needs_screen = True

    def __init__(self, tracker: RouteTracker, settings: RouteEnvSettings) -> None:
        self.tracker = tracker
        self.rows = settings.screen_rows - settings.screen_rows % 2
        self.stack = settings.stack
        self.frames: deque[np.ndarray] = deque(maxlen=self.stack)
        self.last_xy = (0.0, 0.0)
        self.button_inputs = settings.button_inputs
        self.pressed: set[str] = set()  # buttons held at the observation, set by RouteEnv
        self.a_steps = 0  # observations in a row with A held

    def space(self) -> gym.spaces.Dict:
        h, w = self.rows // 2, 80
        return gym.spaces.Dict(
            {
                "screen": gym.spaces.Box(0, 255, (h, w, 5 * self.stack), np.uint8),
                "vector": gym.spaces.Box(
                    -10.0,
                    10.0,
                    (VECTOR_SIZE + BUTTON_INPUTS * self.button_inputs,),
                    np.float32,
                ),
            }
        )

    def build(self, state: GameState, view: Any) -> dict[str, np.ndarray]:
        frame = self._screen(view)
        if state.frame == 0 or not self.frames:  # new episode: fill the stack
            self.frames.clear()
            self.frames.extend([frame] * self.stack)
            self.last_xy = (state.x, state.y)
            self.a_steps = 0
        else:
            self.frames.append(frame)
        vector = self._vector(state)
        self.last_xy = (state.x, state.y)
        return {"screen": np.concatenate(self.frames, axis=-1), "vector": vector}

    def _screen(self, view: Any) -> np.ndarray:
        rows = self.rows
        shades = SHADE_LUT[view.screen_array()[:rows, :, 0]]
        lcdc = view.byte(LCDC)
        hud = rows
        if lcdc & 0x20:  # window layer (the HUD) on: blank it, its top line is WY
            hud = min(rows, view.byte(WY))
            shades[hud:] = 0
        mask = np.zeros((rows, 160), np.uint8)
        if lcdc & 0x02:  # sprites on
            height = 16 if lcdc & 0x04 else 8
            oam = np.frombuffer(view.block(OAM, OAM_END), np.uint8).reshape(40, 4)
            for y, x in oam[:, :2].astype(int):
                sy, sx = y - 16, x - 8
                if -height < sy < hud and -8 < sx < 160:
                    mask[max(sy, 0) : min(sy + height, hud), max(sx, 0) : sx + 8] = 255
        h, w = rows // 2, 80
        packed = shades.reshape(h, 2, w, 2).transpose(0, 2, 1, 3).reshape(h, w, 4)
        pooled = mask.reshape(h, 2, w, 2).max(axis=(1, 3))
        return np.concatenate([packed, pooled[..., None]], axis=-1)

    def _vector(self, state: GameState) -> np.ndarray:
        t = self.tracker
        route = t.route
        ps = state.player_state
        dx, dy = state.x - self.last_xy[0], state.y - self.last_xy[1]
        values = [
            state.x / 4096,
            state.y / 4096,
            np.clip(dx / 8, -3, 3),
            np.clip(dy / 8, -3, 3),
            ps == CARRYING,
            ps == RIDING_RAMBI,
            ps == RIDING_EXPRESSO,
            ps == SWIMMING,
            ps == CLIMBING_ROPE,
            state.map_id != t.level.main_map,
            *[(t.mask >> bit) & 1 for bit in range(3)],
            *[(t.letters >> bit) & 1 for bit in range(4)],
            state.partner > 0,
            t.level_frames(state) / 10_000,
        ]
        # Route features: offset to the next 3 waypoints (zero when on another map).
        for k in range(1, 4):
            i = min(t.waypoint + k, len(route.waypoints) - 1)
            wp = route.waypoints[i]
            same = wp.map_id == state.map_id
            cx = wp.column * route.cell_width + route.cell_width / 2
            cy = wp.row * route.cell_height + route.cell_height / 2
            values += [
                np.clip((cx - state.x) / 256, -4, 4) if same else 0.0,
                np.clip((cy - state.y) / 256, -4, 4) if same else 0.0,
                float(same),
            ]
        values += [t.progress(), np.clip(t.ahead / 600, -3, 3)]
        if self.button_inputs:
            self.a_steps = self.a_steps + 1 if "a" in self.pressed else 0
            values += [
                "a" in self.pressed,
                min(self.a_steps / 8, 1.0),  # 32 frames: the longest hold that makes a jump higher
                "b" in self.pressed,
                ps == ROLLING,
                ps == JUMPING,
            ]
        return np.asarray(values, np.float32)


class RouteEnv(DKLEnv):
    """DKLEnv with route starts (level, reverse curriculum, archive) and the route plug-ins."""

    terminating_stops = frozenset(TERMINATING | {"S13", "S14", "S16"})

    def __init__(
        self,
        config: RoutePPOConfig,
        route: Route,
        worker_id: int = 0,
        eval_mode: bool = False,
    ) -> None:
        settings = config.env
        self.route_config = config
        self.route = route
        self.tracker = RouteTracker(route, config.level, settings)
        env_config = EnvConfig(
            save_state=config.level.save_state,
            frame_skip=settings.frame_skip,
            max_steps=settings.max_steps,
            start_delay_max=settings.start_delay_max,
        )
        super().__init__(
            env_config,
            observation=RouteObservation(self.tracker, settings),
            reward=RouteReward(self.tracker, config.reward, config.ppo.gamma),
            action_set=EXTENDED_ACTION_SET,
            experiment_id=config.experiment_id,
            worker_id=worker_id,
            stops=self.tracker,
        )
        if config.reward.stall is not None:
            self.terminating_stops = self.terminating_stops | {"S06"}
        self.tracker.bind(self.emulator)
        self.eval_mode = eval_mode
        self.frontier = max(len(route.waypoints) - 1 - config.curriculum.span, 0)
        self.curriculum_done = False
        self._archive_waypoints = np.array([s.waypoint for s in route.archive_starts], np.int64)
        mix = config.starts
        total = mix.level_start + mix.curriculum + mix.archive
        self._mix = (mix.level_start / total, (mix.level_start + mix.curriculum) / total)
        # Hard spots (waypoint, weight) from the trainer's HazardMap (set_hard_spots).
        self._hard_spots: list[tuple[int, float]] = []
        # Own states near hard spots (StartMix.own_hard_spot), newest kept.
        self._own_states: deque[tuple[StartInfo, bytes]] = deque(maxlen=config.starts.own_buffer)
        self._captured = False
        self._capture_offset = 1
        self._explore_action = 0
        self._explore_left = 0  # steps the current random action is still held
        # Own 100% finishes for cloning and SIL (OwnRunSettings, SILSettings): the steps of the
        # current episode, and finished 100% episodes waiting for the trainer (pop_successes).
        self._record_runs = not eval_mode and (
            config.own_runs.clone or config.sil.enabled or config.pace.enabled
        )
        self._episode: list[tuple[bytes, np.ndarray, int, int, float]] = []
        self._successes: list[dict[str, Any]] = []
        self._last_observation: dict[str, np.ndarray] | None = None
        # Evaluation plan: one spec per recorded episode; reset pops the next one.
        self._plan: list[dict[str, Any]] = []
        self._recording = False
        self._recorders: list[Observer] = []

    # --- control from the trainer (VecEnv.env_method) --------------------------------------

    def set_frontier(self, frontier: int, done: bool = False) -> None:
        self.frontier, self.curriculum_done = frontier, done

    def set_hard_spots(self, spots: list[tuple[int, float]]) -> None:
        self._hard_spots = [(int(w), float(weight)) for w, weight in spots if weight > 0]
        assert isinstance(self.reward_function, RouteReward)
        self.reward_function.hard_spots = [w for w, _ in self._hard_spots]

    def begin_eval(self, folder: str, plan: list[dict[str, Any]], record_every: int = 4) -> None:
        self._recorders = [
            ReplayRecorder(
                Path(folder),
                record_every=record_every,
                capture_sprites=True,
                worker_id=self.worker_id,
            ),  # fmt: skip
            EpisodeLog(Path(folder)),
        ]
        self._plan = list(plan)

    def end_eval(self) -> list[tuple[str, Any]]:
        parts = [(type(o).__name__, o.close()) for o in self._recorders]
        self._recorders, self._plan, self.observers = [], [], []
        return parts

    # --- episodes ----------------------------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        options = dict(options or {})
        spec = None
        if self.eval_mode:
            spec = self._plan.pop(0) if self._plan else None
            seed = spec["seed"] if spec else seed
        if seed is not None:
            gym.Env.reset(self, seed=seed)  # seed before the start is drawn
        self._recording = spec is not None
        self.observers = list(self._recorders) if self._recording else []
        if spec is not None:
            options["context"] = EpisodeContext(
                self.experiment_id,
                episode_id=spec["episode_id"],
                worker_id=self.worker_id,
                checkpoint=spec.get("checkpoint"),
                generation=spec.get("generation"),  # races: one group of runs (movie tool)
                individual_id=spec["individual_id"],
                save_state=self.config.save_state,
                seed=spec["seed"],
            )

        if self.eval_mode or options.pop("level_start", False):
            start, state = StartInfo("level", -1, 0, 0), None
        else:
            start, state = self._draw_start()
        if state is not None:
            options["state_bytes"] = zlib.decompress(state)
            delay = int(self.np_random.integers(0, self.route_config.env.mid_start_delay_max + 1))
            options["start_delay"] = delay
            # The delay frames are level frames too (the reference arrival times count them).
            start = replace(start, frames=start.frames + delay)
        self.tracker.prepare(start)
        self._explore_left = 0
        observation, info = super().reset(options=options)
        self._episode = []
        self._last_observation = observation
        return observation, info

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        waypoint = self.tracker.waypoint  # at the observation the policy acted on
        played = self._explore(int(action))
        result = self._play(played)
        if played != action:
            result[4]["executed_action"] = played  # the trainer stores this action (see M14)
        if not self.eval_mode and not self.done:
            self._capture_own_state()
        if self._record_runs:
            self._record_step(played, waypoint, float(result[1]))
            self._last_observation = result[0]
        return result

    def _explore(self, action: int) -> int:
        """The action to play: a held random one while stuck (RouteEnvSettings.explore_*)."""
        settings = self.route_config.env
        if self.eval_mode or settings.explore_after_frames is None:
            return action
        if self._explore_left > 0:
            self._explore_left -= 1
            return self._explore_action
        stuck = self.state.frame - self.tracker.last_progress_frame >= settings.explore_after_frames
        if stuck and self.np_random.random() < settings.explore_probability:
            self._explore_action = int(self.np_random.integers(len(self.action_set)))
            self._explore_left = settings.explore_hold - 1
            return self._explore_action
        return action

    def _play(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """One env step; a change of action can come some frames late (input_delay_*)."""
        settings = self.route_config.env
        previous = self._last_action
        if (
            settings.input_delay_probability > 0
            and previous is not None
            and action != previous
            and self.np_random.random() < settings.input_delay_probability
        ):
            late = int(self.np_random.integers(1, settings.input_delay_max + 1))
            return self.step_segments(
                [(previous, late, self._hold_phase), (action, settings.frame_skip - late, 0)]
            )
        return super().step(action)

    def _record_step(self, action: int, waypoint: int, reward: float) -> None:
        observation = self._last_observation
        if observation is None:
            return
        self._episode.append(
            (
                pack_screen(observation["screen"]),
                observation["vector"].copy(),
                action,
                waypoint,
                reward,
            )
        )
        if self.done:
            if self.tracker.stop == "S05" and self.tracker.target_met():
                gamma = self.route_config.ppo.gamma
                rewards = np.array([step[4] for step in self._episode], np.float64)
                returns = np.zeros_like(rewards)
                running = 0.0  # the finish ends the episode: no value after the last step
                for t in range(len(rewards) - 1, -1, -1):
                    running = rewards[t] + gamma * running
                    returns[t] = running
                self._successes.append(
                    {
                        "screens": [step[0] for step in self._episode],
                        "vectors": np.stack([step[1] for step in self._episode]),
                        "actions": np.array([step[2] for step in self._episode], np.int64),
                        "waypoints": np.array([step[3] for step in self._episode], np.int64),
                        "returns": returns.astype(np.float32),
                        "start_mode": self.tracker.start_info.mode,
                    }
                )
                del self._successes[:-8]  # the trainer pops every rollout; keep memory bounded
            self._episode = []

    def pop_successes(self) -> list[dict[str, Any]]:
        """100% finishes since the last call (VecEnv.env_method from the trainer)."""
        successes, self._successes = self._successes, []
        return successes

    def _capture_own_state(self) -> None:
        """Keep this state if the episode reached the run-up to a hard spot on its own path."""
        starts = self.route_config.starts
        if self._captured or starts.own_hard_spot <= 0 or not self._hard_spots:
            return
        t = self.tracker
        back = starts.own_back or starts.hard_spot_back
        for spot, _ in self._hard_spots:
            first = spot - back
            # Capture at this episode's random point of the window, not at its first waypoint.
            target = spot - self._capture_offset
            if target <= t.waypoint < spot and t.start_waypoint < first:
                self._captured = True  # at most one try per episode, near the first spot met
                if self.np_random.random() < starts.own_capture_probability:
                    buffer = io.BytesIO()
                    self.emulator.pyboy.save_state(buffer)
                    start = StartInfo(
                        "own_hard_spot", t.waypoint, t.level_frames(self.state), t.mask, t.letters
                    )
                    self._own_states.append((start, zlib.compress(buffer.getvalue(), 1)))
                return

    def _draw_start(self) -> tuple[StartInfo, bytes | None]:
        self._captured = False
        back = self.route_config.starts.own_back or self.route_config.starts.hard_spot_back
        self._capture_offset = int(self.np_random.integers(1, back + 1))
        n = len(self.route.waypoints)
        starts = self.route_config.starts
        if self._own_states and self.np_random.random() < starts.own_hard_spot:
            return self._own_states[int(self.np_random.integers(len(self._own_states)))]
        if self._hard_spots and self.np_random.random() < starts.hard_spot:
            weights = np.array([weight for _, weight in self._hard_spots])
            pick = int(self.np_random.choice(len(weights), p=weights / weights.sum()))
            spot = self._hard_spots[pick][0]
            back = int(self.np_random.integers(1, starts.hard_spot_back + 1))
            index = max(spot - back, 0)
            wp = self.route.waypoints[index]
            start = StartInfo("hard_spot", index, wp.frames, wp.bonus_mask, wp.letters)
            return start, wp.state
        r = float(self.np_random.random())
        span = self.route_config.curriculum.span
        if r < self._mix[0]:
            return StartInfo("level", -1, 0, 0), None
        if r >= self._mix[1] and len(self._archive_waypoints):
            if self.curriculum_done:
                choices = np.arange(len(self._archive_waypoints))
            else:
                near = (self._archive_waypoints >= self.frontier - span) & (
                    self._archive_waypoints <= self.frontier + 2 * span
                )
                choices = np.flatnonzero(near)
            if len(choices):
                s = self.route.archive_starts[int(self.np_random.choice(choices))]
                start = StartInfo("archive", s.waypoint, s.frames, s.bonus_mask, s.letters)
                return start, s.state
        review = self.np_random.random() < self.route_config.curriculum.review_share
        focus = starts.focus
        # The focus share applies during the curriculum too: a stretch below the frontier can be
        # the place where level-start runs fail while the backwards practice is stuck above it.
        focuses = [] if focus is None else focus if isinstance(focus, list) else [focus]
        draw, total, picked = self.np_random.random(), 0.0, None
        for f in focuses:  # several stretches: their shares add up
            total += f.share
            if draw < total:
                picked = f
                break
        if picked is not None:
            index = int(self.np_random.integers(picked.first, min(picked.last, n - 1) + 1))
        elif self.curriculum_done:
            index = int(self.np_random.integers(0, n))
        elif review:
            index = int(self.np_random.integers(self.frontier, n))
        else:
            index = int(
                self.np_random.integers(self.frontier, min(self.frontier + span, n - 1) + 1)
            )
        wp = self.route.waypoints[index]
        return StartInfo("curriculum", index, wp.frames, wp.bonus_mask, wp.letters), wp.state

    def _observation(self) -> Any:
        assert isinstance(self.observation_builder, RouteObservation)
        self.observation_builder.pressed = set(self._pressed)
        return super()._observation()

    def _info(self, stop: str | None) -> dict[str, Any]:
        info = super()._info(stop)
        if stop:
            info["route"] = self.tracker.summary(self.state)
            info["recorded"] = self._recording
        return info


def make_route_env(rank: int, config: RoutePPOConfig, route_file: str, eval_mode: bool = False):
    """Factory for SubprocVecEnv workers: each worker loads the route file itself."""
    env = RouteEnv(config, Route.load(Path(route_file)), worker_id=rank, eval_mode=eval_mode)
    env.reset(seed=config.ppo.seed + rank + (1000 if eval_mode else 0))
    return env
