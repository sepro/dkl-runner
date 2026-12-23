"""Configuration for PPO on a reference route (spec Phase 5, Track B, as chosen in the PPO plan).

The route comes from a Go-Explore archive. PPO uses it in three ways: save states along the
route (reverse curriculum), archive states near the route (recovery), and the route's own
inputs (behaviour cloning warm start). Its cells are the waypoints of the progress reward.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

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


class TeacherSettings(StrictModel):
    """A frozen policy that keeps a learned level from being forgotten (teacher.Teacher)."""

    run: str  # run folder with the teacher's checkpoint
    checkpoint: str  # file name in <run>/checkpoints/
    weight: float = 1.0
    batches: int = Field(default=8, ge=1)  # before every PPO update
    batch_size: int = Field(default=256, ge=8)


class LevelTask(StrictModel):
    """One level of a multi-level run: its own route, workers, curriculum and evals."""

    name: str = Field(pattern=r"^[a-z0-9]+$")  # short, e.g. "jj": in file names and charts
    level: LevelConfig
    route: RouteSource
    envs: int = Field(ge=1)  # training workers that play this level
    # True: the policy already plays this level (starts over the whole route, no curriculum).
    learned: bool = False
    teacher: TeacherSettings | None = None
    # Until this training step the whole route of the level is cloned at every PPO update: the
    # warm start of a fresh run (bc.epochs), for a level that joins a trained policy. Measured on
    # ppo_multi_002: without it the frontiers of levels 2 and 3 stood still after 500 k steps.
    warm_start_until: int = 0
    # False: no momentum rewards and no cloning of fast passes on this level. A level is first
    # learned, then made fast, as level 1 was: on ppo_multi_002 most runs on levels 2 and 3 ended
    # in a pit, and the speed rewards pay for running at it.
    speed: bool = True
    # Replaces starts.level_start for this level (a weight next to curriculum and archive). On
    # ppo_multi_002 level 3 got worse from the level start (31% to 20% of the route) while its
    # practice finishes rose from 22% to 30%: only 14% of the episodes began at the level start.
    level_start: float | None = Field(default=None, ge=0)
    # Replaces starts.targeted.mode for this level. Learned levels never switch (no hard spots to
    # find: they are held by the teacher).
    targeted: Literal["off", "on", "after_stall"] | None = None
    # Replaces bc.hazard_threshold for this level. On ppo_multi_002 the mark 0.12 brought back the
    # practice on level 2 (no spot above 0.2), but level 3 fell from 8% to 0 to 3% at 100%.
    hazard_threshold: float | None = Field(default=None, gt=0, lt=1)
    # More practice at this level's hard spots: replace starts.hard_spot, starts.own_hard_spot and
    # bc.interleave_batches (cloning near the hard spots) for this level only.
    hard_spot: float | None = Field(default=None, ge=0, le=1)
    own_hard_spot: float | None = Field(default=None, ge=0, le=1)
    interleave_batches: int | None = Field(default=None, ge=0)
    # Cloning from the own best runs (SIL, interleaved cloning near the hard spots). Default (None):
    # only levels without a teacher. True: also a level with a teacher (M15c, level 2).
    imitate: bool | None = None
    # More route starts at one stretch of the route (after the backwards practice), and the fall
    # cost
    # (reward.fall_shaping) for this level only. Level 4 (14 Dec, user): the mast climb at 196-345.
    # One stretch, or several (shares add up; level 7, 19 Dec: the start and a stretch at the end).
    practice_focus: PracticeFocus | list[PracticeFocus] | None = None
    fall_shaping: float | None = Field(default=None, ge=0)
    # A race whose full runs fill the own-run store at the start (examples.py), the share of the
    # cloning drawn from the store instead of the route (own_runs.own_share), and the part of the
    # route a finish must cover to enter it (own_runs.min_cover). Level 6 (21 Dec 2026).
    examples: str | None = None
    own_share: float | None = Field(default=None, ge=0, le=1)
    own_min_cover: float | None = Field(default=None, ge=0, le=1)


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
    # While the Kong falls, a waypoint counts only if it is at most this many ahead; a longer skip
    # counts after the landing. Level 4 (23 Dec 2026): the route jumps left over a gap and comes
    # back below the ledge, so a fall into the gap touched waypoint 19 from waypoint 10. That paid
    # 9 of the 10 points a death costs, and the policy learned to walk off the ledge. None: off.
    fall_skip: int | None = Field(default=None, ge=1)
    # Random late inputs during play (user idea): with this probability a change of buttons comes 1
    # to input_delay_max frames late, and the old buttons stay held until then (1 frame: 16.7 ms).
    # Against memorised timing: a start delay only disturbs the beginning of a run. Training
    # only: evals and races play without it (RoutePPOConfig.without_input_delay).
    input_delay_probability: float = Field(default=0.0, ge=0, le=1)
    input_delay_max: int = Field(default=3, ge=1)
    # Adds the held buttons to the observation (A, how long A is held, B, rolling, in the air). The
    # game jumps only on a new press of A, and the policy could not know that A was still held from
    # the last jump: on level 3, 10 of 11 failed runs ran off a treetop with A held
    # (ppo_multi_002 at 57.25 M). Older checkpoints are widened on a resume (widen.py).
    button_inputs: bool = False
    # Exploration when stuck (user idea, M14): after explore_after_frames without a new waypoint,
    # each step a random action replaces the policy's action with explore_probability, held for
    # explore_hold steps. Training only (evals and races never explore). The trainer stores the
    # played action (use_executed_actions), so PPO learns from what really happened. Added because
    # on level 3 (ppo_multi_002 at 183 M) 41 of 128 race runs held "run right" (99% of their
    # actions) against a low ledge until the stall stop, and never tried a jump.
    # None: off. 120 frames (2 s): a short wait, e.g. for an enemy, is not stuck.
    explore_after_frames: int | None = Field(default=None, ge=1)
    explore_probability: float = Field(default=0.2, ge=0, le=1)
    explore_hold: int = Field(default=4, ge=1)


class RewardSettings(StrictModel):
    waypoint: float = 1.0
    bonus_room: float = 20.0  # room completed properly (bit set by the 100% rule)
    letter: float = 5.0
    # Per enemy defeated by a bounce (route_env.DefeatWatch). User, 19 Dec 2026: on level 6 the
    # policy jumped over a Slippa instead of on it, and was worse off for it. 0: off.
    enemy_defeat: float = Field(default=0.0, ge=0)
    # Cost per useless jump: one that lands with no new waypoint, enemy, room or letter since the
    # take-off (route_env.RouteTracker._check_jump). User, 19 Dec 2026. 0: off.
    useless_jump: float = Field(default=0.0, ge=0)
    finish: float = 50.0  # only when the target is met
    finish_time_scale: float = 0.01  # + scale x (finish_time_base - level frames)
    finish_time_base: int = 10_000
    damage: float = -10.0  # hit, death, fall out of a bonus room, unknown map
    step: float = -0.01
    # No new waypoint for no_progress_frames (S06). None: the episode is only cut off, and PPO
    # counts the value of going on from there, so to hang on a vine over a pit looked better than
    # to try the jump (half of the level 3 test runs ended that way). A number: the run has failed
    # like by a fall, with this reward and no value after it.
    stall: float | None = None
    # Potential-based shaping in the run-up to measured hard spots: reward x (change of minus the
    # distance to the reference path, in 32 px units), within path_back waypoints before a spot.
    # Added because "caught or missed" told the policy nothing about how far off its jump into
    # the rope dip was (ppo_route_jj_002: rope failure rate flat at 0.6 over four steps).
    path_shaping: float = 0.0
    path_back: int = Field(default=12, ge=1)
    # Potential-based reward for speed: momentum x (gamma x new potential - old potential), where
    # the potential goes from 0 (walking) to 1 (running) and also grows through the roll that
    # leads to a run. Breaking a roll or run with a hop costs at once, and running to and fro
    # earns nothing (user idea; nothing paid for velocity before).
    momentum: float = Field(default=0.0, ge=0)
    # Sustained speed: extra reward per new waypoint x the momentum (0 to 1) at that moment. Every
    # waypoint pays once, so running or bouncing in circles earns nothing. Pays for a kept run, and
    # for a bounce off an enemy, which gives running speed in the air (a jump gives 1.34 to 1.62).
    momentum_waypoint: float = Field(default=0.0, ge=0)
    # Potential-based cost of falling below the route: reward x minus the height (32 px units) below
    # the
    # last main-map waypoint reached, beyond fall_tolerance px, at most fall_cap units. A fall to a
    # lower
    # deck costs at once; climbing back up earns it back. Not set to 0 at the end of an episode, so
    # a run
    # that ends low keeps the cost. Added for level 4 (a climb up masts, 14 Dec, user): practice
    # runs fell
    # off the small mast platforms and paid nothing until the stall stop 10 s later.
    fall_shaping: float = Field(default=0.0, ge=0)
    fall_tolerance: float = Field(default=48.0, ge=0)
    fall_cap: float = Field(default=10.0, gt=0)


class TargetedPractice(StrictModel):
    """Which runs measure the hard spots for the hard-spot starts (hard_spot, own_hard_spot).

    "all" episodes: most start from route states, which pass spots that runs from the level start
    fail. On ppo_multi_002 level 2 lost 22 of 60 level-start runs at two Kritters (waypoints 46 and
    56), but 7 of 7 runs from the route state at waypoint 44 passed: the failure rate over all
    episodes stayed below the threshold, no spot was marked and the hard-spot starts never ran.
    Targeted practice measures the spots from level-start episodes only.
    """

    # "off": all episodes; "on": level-start episodes; "after_stall": "off" until the level-start
    # 100% rate of the evals stalls (then "on" for the rest of the run). Default after_stall: on
    # ppo_multi_002 "on" lifted level 2 from 10.1% to 24.2% at 100% (360 level-start runs, M10).
    mode: Literal["off", "on", "after_stall"] = "after_stall"
    window: int = Field(default=8, ge=1)  # evals per rolling mean of the eval 100% rate
    patience: int = Field(default=16, ge=1)  # evals without a new best rolling mean
    min_gain: float = Field(default=0.02, ge=0)  # a new best must beat the old one by this much


class PracticeFocus(StrictModel):
    """After the backwards practice: the share of route starts drawn from waypoints first..last."""

    first: int = Field(ge=0)
    last: int = Field(ge=0)
    share: float = Field(ge=0, le=1)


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
    targeted: TargetedPractice = TargetedPractice()
    # Route starts after the backwards practice: this share from a stretch of the route, the rest
    # uniform.
    focus: PracticeFocus | list[PracticeFocus] | None = None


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
    warm_batches: int = Field(default=8, ge=1)  # per PPO update (LevelTask.warm_start_until)
    # True: during a warm start the hard-spot cloning (interleave_batches) runs too, after the
    # whole-route batches (InterleavedBC.step).
    warm_keeps_hard_spots: bool = False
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
    buffer_samples: int = Field(default=40_000, ge=1000)
    # Which finishes stay when the buffer is full. "newest": FIFO. "fastest": the slowest goes, by
    # pace = frames of the run / frames of the reference route over the same stretch (practice runs
    # start partway, so their length alone says nothing). User, 11 Dec 2026: always teach from the
    # fastest runs, not only in the speed stage. Default since 11 Dec 2026 (M15d on ppo_multi_002).
    # "mixed" (user, 12 Dec 2026, level 3 specialist, where reliability is the goal): half the
    # newest finishes at any speed, half the fastest (OwnRunBuffer).
    keep: Literal["newest", "fastest", "mixed"] = "fastest"
    # Part of the route a finish must cover to enter the store. Practice finishes that start near
    # the exit only teach the last seconds of the level. 0: every finish.
    min_cover: float = Field(default=0.0, ge=0, le=1)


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


class PaceSettings(StrictModel):
    """Cloning for speed (pace.PaceMap): route samples where the agent is slower than the route,
    and own samples from the fastest passes. Both only from 100% finishes."""

    enabled: bool = False
    batches: int = Field(default=4, ge=1)  # per PPO update, next to the hard-spot cloning
    batch_size: int = Field(default=128, ge=8)
    weight: float = 0.3
    own_share: float = Field(default=0.5, ge=0, le=1)
    window: int = Field(default=8, ge=2)  # waypoints per measured pass
    min_excess: float = 8.0  # frames lost per window above which the route is cloned
    quantile: float = Field(default=0.25, gt=0, lt=1)  # own passes this fast are cloned
    min_passes: int = Field(default=20, ge=2)


class EvalSettings(StrictModel):
    interval: int = 250_000  # env steps
    stochastic: int = 32
    deterministic: int = 1
    # Runs at a lower temperature (sharp.py): how well the policy plays without its rare slips.
    sharp: int = 0
    sharp_temperature: float = Field(default=0.5, ge=0, le=1)
    envs: int = Field(default=8, ge=1)  # parallel eval workers (training pauses during eval)
    # Stall watchdog (user, 18 Dec 2026: a stuck level 7 specialist cost a night). When no
    # level improved for this many steps (test progress_mean or target_rate up by stall_gain, or
    # the backwards-practice frontier one waypoint nearer the start), the trainer writes STALLED
    # and STOP in its run folder and ends; the run script then resumes the generalist. None: off.
    stall_stop_steps: int | None = None
    stall_gain: float = Field(default=0.02, ge=0)


class NetworkSettings(StrictModel):
    cnn_features: int = 512
    vector_features: int = 64
    policy_layers: list[int] = [256]
    value_layers: list[int] = [256]


class RoutePPOConfig(StrictModel):
    experiment_id: str
    level: LevelConfig = LevelConfig()
    route: RouteSource
    # Several levels with one policy (route_train: every worker plays one level). The level and
    # route above are then those of the first task (set by load); ppo.n_envs is the sum of envs.
    levels: list[LevelTask] = []
    level_name: str | None = None  # set by for_level: this config describes one level of many
    target: TargetConfig = TargetConfig()
    env: RouteEnvSettings = RouteEnvSettings()
    reward: RewardSettings = RewardSettings()
    starts: StartMix = StartMix()
    curriculum: CurriculumSettings = CurriculumSettings()
    bc: BCSettings = BCSettings()
    own_runs: OwnRunSettings = OwnRunSettings()
    sil: SILSettings = SILSettings()
    pace: PaceSettings = PaceSettings()
    # Multi-level runs: False (default) = the imitating levels take turns, one per PPO update, so
    # the cloning per update stays as tuned for one level. True = each imitating level clones at
    # every update (more cloning, more KL brake).
    imitate_every_update: bool = False
    eval: EvalSettings = EvalSettings()
    network: NetworkSettings = NetworkSettings()
    ppo: PPOSettings = PPOSettings(n_envs=14, gamma=0.995)

    @model_validator(mode="after")
    def _check(self) -> RoutePPOConfig:
        names = [task.name for task in self.levels]
        if len(set(names)) != len(names):
            raise ValueError(f"levels: names must differ ({names})")
        if self.levels and sum(task.envs for task in self.levels) != self.ppo.n_envs:
            raise ValueError("levels: the envs must add up to ppo.n_envs")
        if self.starts.level_start + self.starts.curriculum + self.starts.archive <= 0:
            raise ValueError("starts: at least one share must be positive")
        if self.env.input_delay_max >= self.env.frame_skip and self.env.input_delay_probability > 0:
            raise ValueError("env: input_delay_max must be smaller than frame_skip")
        if self.pace.enabled and not self.bc.enabled:
            raise ValueError("pace: needs the route samples (bc.enabled)")
        return self

    def for_level(self, task: LevelTask) -> RoutePPOConfig:
        """The single-level config of one task (workers, curriculum, evals)."""
        update: dict[str, Any] = {
            "level": task.level,
            "route": task.route,
            "levels": [],
            "level_name": task.name,
        }
        reward: dict[str, Any] = {}
        if not task.speed:
            reward.update(momentum=0.0, momentum_waypoint=0.0)
            update["pace"] = self.pace.model_copy(update={"enabled": False})
        if task.fall_shaping is not None:
            reward["fall_shaping"] = task.fall_shaping
        if reward:
            update["reward"] = self.reward.model_copy(update=reward)
        starts: dict[str, Any] = {}
        if task.level_start is not None:
            starts["level_start"] = task.level_start
        if task.targeted is not None:
            starts["targeted"] = self.starts.targeted.model_copy(update={"mode": task.targeted})
        if task.learned:
            starts["targeted"] = self.starts.targeted.model_copy(update={"mode": "off"})
        if task.hard_spot is not None:
            starts["hard_spot"] = task.hard_spot
        if task.own_hard_spot is not None:
            starts["own_hard_spot"] = task.own_hard_spot
        if task.practice_focus is not None:
            starts["focus"] = task.practice_focus
        if starts:
            update["starts"] = self.starts.model_copy(update=starts)
        bc: dict[str, Any] = {}
        if task.hazard_threshold is not None:
            bc["hazard_threshold"] = task.hazard_threshold
        if task.interleave_batches is not None:
            bc["interleave_batches"] = task.interleave_batches
        own: dict[str, Any] = {}
        if task.own_share is not None:
            own["own_share"] = task.own_share
        if task.own_min_cover is not None:
            own["min_cover"] = task.own_min_cover
        if own:
            update["own_runs"] = self.own_runs.model_copy(update=own)
        if bc:
            update["bc"] = self.bc.model_copy(update=bc)
        return self.model_copy(update=update)

    def without_input_delay(self) -> RoutePPOConfig:
        """For evals and races: the same conditions as before input delays existed."""
        env = self.env.model_copy(update={"input_delay_probability": 0.0})
        return self.model_copy(update={"env": env})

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
        if data.get("levels") and "route" not in data:
            data["level"], data["route"] = data["levels"][0]["level"], data["levels"][0]["route"]
        return cls.model_validate(data)
