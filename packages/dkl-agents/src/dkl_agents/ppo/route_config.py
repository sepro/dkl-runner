"""Configuration for PPO on a reference route (spec Phase 5, Track B, as chosen in the PPO plan).

The route comes from a Go-Explore archive. PPO uses it in three ways: save states along the
route (reverse curriculum), archive states near the route (recovery), and the route's own
inputs (behaviour cloning warm start). Its cells are the waypoints of the progress reward.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from dkl_core.config import StrictModel

from ..goexplore.config import LevelConfig
from .train import PPOSettings


class RouteSource(StrictModel):
    archive_run: str  # Go-Explore run folder with archive.pkl
    # Finish category to follow (archive.category). None: the fastest finish that meets the target.
    category: int | None = None
    cell_width: int = 32  # must match the archive's cell size
    cell_height: int = 32
    max_archive_starts: int = Field(default=4000, ge=0)


class TargetConfig(StrictModel):
    """What counts as a complete run. Default: 100% (every bonus room properly, KONG)."""

    all_rooms: bool = True
    all_letters: bool = True


class RouteEnvSettings(StrictModel):
    frame_skip: int = Field(default=4, ge=1)
    stack: int = Field(default=4, ge=1)  # frames in the observation
    screen_rows: int = 128  # level area; rows at and below the window layer (HUD) are blanked
    no_progress_frames: int = 300  # stop when no new waypoint for this long (5 s)
    max_steps: int = 5000
    start_delay_max: int = 30  # random no-op frames at a level start: forces reacting
    # The same for starts from route and archive states. Without it those starts are exact
    # copies of the demo, so a policy that memorised the demo passed the curriculum and then
    # failed from the level start (ppo_route_jj_002 at 4.25 M: all 33 eval runs hit at frame 100).
    mid_start_delay_max: int = 8
    # A waypoint counts if it is at most this many waypoints ahead: small shortcuts are allowed.
    lookahead: int = Field(default=20, ge=1)


class RewardSettings(StrictModel):
    waypoint: float = 1.0
    bonus_room: float = 20.0  # room completed properly (bit set by the 100% rule)
    letter: float = 5.0
    finish: float = 50.0  # only when the target is met
    finish_time_scale: float = 0.01  # + scale x (finish_time_base - level frames)
    finish_time_base: int = 10_000
    damage: float = -10.0  # hit, death, fall out of a bonus room, unknown map
    step: float = -0.01
    # Potential-based shaping in the run-up to measured hard spots: reward x (change of minus the
    # distance to the reference path, in 32 px units), within path_back waypoints before a spot.
    # Added because "caught or missed" told the policy nothing about how far off its jump into
    # the rope dip was (ppo_route_jj_002: rope failure rate flat at 0.6 over four steps).
    path_shaping: float = 0.0
    path_back: int = Field(default=12, ge=1)


class StartMix(StrictModel):
    """Share of episode starts. Normalised, so the values need not add up to 1."""

    level_start: float = 0.2
    curriculum: float = 0.5
    archive: float = 0.3
    # Starts 1 to hard_spot_back waypoints before a measured hard spot (HazardMap), the harder
    # spot drawn more often. Taken out of the other shares in proportion. Added after
    # ppo_route_jj_002 stayed at frontier 86 for 1.75 M steps: the rope catch (waypoint 109)
    # failed 65% of the time, and uniform curriculum starts gave it few direct tries.
    hard_spot: float = 0.0
    hard_spot_back: int = Field(default=5, ge=1)
    # Starts from the policy's own states near a hard spot: each worker keeps the last
    # own_buffer states its episodes reached 1 to hard_spot_back waypoints before a hard spot
    # (episodes that started further back, so they arrived on their own path). Added because
    # cloning only teaches demo moves in demo states: on ppo_route_jj_002 the rope was caught
    # 15/16 from demo state 103 but 1/16 from 86, where the policy arrives with another position.
    own_hard_spot: float = 0.0
    # Capture window for own states: 1 to own_back waypoints before the spot (None: hard_spot_back).
    # Each episode captures at one random waypoint of the window. Measured on ppo_route_jj_002: a
    # wrong landing in the rope dip cannot be fixed (the rope is only caught while falling through
    # it), so states from the last 5 waypoints were mostly lost causes; the approach decides.
    own_back: int | None = None
    own_buffer: int = Field(default=32, ge=1)
    own_capture_probability: float = 0.3


class CurriculumSettings(StrictModel):
    # Curriculum starts are drawn from waypoints [frontier, frontier + span].
    span: int = Field(default=12, ge=1)
    step: int = Field(default=6, ge=1)  # waypoints the frontier moves back after a success
    threshold: float = 0.6  # success rate of frontier starts needed to move back
    window: int = Field(default=40, ge=1)  # frontier episodes in the success rate
    # A frontier start succeeds if it gets this many waypoints past its start (or meets the
    # target). None: only a target finish counts. Measured on ppo_route_jj_002: with full finishes
    # only, the bar rose with each move back (109 waypoints and a room from waypoint 134), and the
    # frontier slowed to 12 waypoints per million steps.
    success_waypoints: int | None = 36
    # Share of curriculum starts drawn from anywhere between the frontier and the end, so the
    # part already learned stays trained.
    review_share: float = 0.3


class BCSettings(StrictModel):
    enabled: bool = True
    epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 3e-4
    # Cloning loss during PPO: before each PPO update, this many minibatches of cross-entropy on
    # the route's actions. Keeps demo behaviour that PPO alone drifts away from (ppo_route_jj_002:
    # PPO unlearned the hidden rope into room 0x28 because "go right" pays everywhere else).
    interleave_batches: int = 0
    interleave_weight: float = 0.3
    interleave_until: int = 20_000_000  # the weight falls linearly to 0 at this step
    # "hard_spots": clone only demo samples just before waypoints where training episodes fail
    # (HazardMap); no hard spot, no cloning. "all": every sample. Measured: "all" memorised the
    # 732 demo samples (entropy -2.1 to -0.3; every level-start run hit at frame 100).
    interleave_mode: Literal["hard_spots", "all"] = "hard_spots"
    hazard_threshold: float = 0.3  # failure rate above which a waypoint is a hard spot
    hazard_min_visits: float = 30.0  # (decayed) episodes needed before a waypoint is judged
    hazard_decay: float = 0.9995  # per episode; half-life about 1400 episodes
    hazard_lead: int = 3  # demo samples up to this many waypoints before a hard spot are cloned


class OwnRunSettings(StrictModel):
    """The agent's own 100% finishes, recorded by the workers (for cloning and SIL).

    Added at 30.5 M on ppo_route_jj_002 (user idea): many slightly different successful runs from
    the agent's own state distribution, instead of one frame-perfect Go-Explore route. Against
    memorisation (one route, 732 samples) and covariate shift (demo states the policy never
    reaches).
    """

    # Cloning (BCSettings.interleave_*) also draws from the own finishes, with the same hard-spot
    # weighting as the demo samples. own_share: share of each cloning batch from own finishes.
    clone: bool = False
    own_share: float = Field(default=0.5, ge=0, le=1)
    buffer_samples: int = Field(default=40_000, ge=1000)  # newest samples kept (FIFO)


class SILSettings(StrictModel):
    """Self-imitation learning (Oh et al. 2018) on the own 100% finishes.

    Before each PPO update: batches of (state, action, return) from the own-run buffer. Where the
    return beats the critic's value, the policy is pushed towards the action and the critic
    towards the return; elsewhere the sample does nothing.
    """

    enabled: bool = False
    batches: int = Field(default=4, ge=1)
    batch_size: int = Field(default=128, ge=8)
    weight: float = 0.1
    value_weight: float = 0.01


class EvalSettings(StrictModel):
    interval: int = 250_000  # env steps
    stochastic: int = 32
    deterministic: int = 1
    envs: int = Field(default=8, ge=1)  # parallel eval workers (training pauses during eval)


class NetworkSettings(StrictModel):
    cnn_features: int = 512
    vector_features: int = 64
    policy_layers: list[int] = [256]
    value_layers: list[int] = [256]


class RoutePPOConfig(StrictModel):
    experiment_id: str
    level: LevelConfig = LevelConfig()
    route: RouteSource
    target: TargetConfig = TargetConfig()
    env: RouteEnvSettings = RouteEnvSettings()
    reward: RewardSettings = RewardSettings()
    starts: StartMix = StartMix()
    curriculum: CurriculumSettings = CurriculumSettings()
    bc: BCSettings = BCSettings()
    own_runs: OwnRunSettings = OwnRunSettings()
    sil: SILSettings = SILSettings()
    eval: EvalSettings = EvalSettings()
    network: NetworkSettings = NetworkSettings()
    ppo: PPOSettings = PPOSettings(n_envs=14, gamma=0.995)

    @model_validator(mode="after")
    def _check(self) -> RoutePPOConfig:
        if self.starts.level_start + self.starts.curriculum + self.starts.archive <= 0:
            raise ValueError("starts: at least one share must be positive")
        return self

    @classmethod
    def load(cls, path: Path, overrides: list[str] | None = None) -> RoutePPOConfig:
        data = yaml.safe_load(path.read_text()) or {}
        for override in overrides or []:
            key, _, raw = override.partition("=")
            target = data
            *parents, leaf = key.split(".")
            for part in parents:
                target = target.setdefault(part, {})
            target[leaf] = yaml.safe_load(raw)
        return cls.model_validate(data)
