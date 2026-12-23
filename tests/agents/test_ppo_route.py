"""PPO on a reference route: action taps, curriculum, and the route env against the runner."""

from pathlib import Path

import numpy as np
import pytest

from dkl_agents.ppo.route_config import RoutePPOConfig
from dkl_agents.ppo.route_train import Curriculum
from dkl_core import paths
from dkl_core.env.actions import EXTENDED_ACTION_SET, TAPPED_A, buttons_at

CONFIG = Path(__file__).parents[2] / "configs" / "ppo" / "jj_route.yaml"


def config() -> RoutePPOConfig:
    return RoutePPOConfig.load(CONFIG, ["experiment_id=ppo_route_test"])


LEVEL_3 = {
    "name": "l3",
    "envs": 1,
    "level_start": 1.0,
    "speed": False,
    "level": {
        "save_state": "l3_start_dk_partner",
        "main_map": 0x09,
        "bonus_maps": {0x38: 0, 0x26: 1},
        "fall_fails_room": True,
        "room_fall_ends_run": True,
    },
    "route": {"archive_run": "goexplore_l3_002", "max_archive_starts": 4000},
}


def multi_data() -> dict:
    """multi.yaml with levels 1 to 3 (level 3 may be paused, commented out, in the live run)."""
    import yaml

    data = yaml.safe_load(CONFIG.with_name("multi.yaml").read_text())
    if not any(level["name"] == "l3" for level in data["levels"]):
        data["levels"].append(LEVEL_3)
    data["ppo"]["n_envs"] = sum(level["envs"] for level in data["levels"])
    data["level"], data["route"] = data["levels"][0]["level"], data["levels"][0]["route"]  # as load
    return data


def test_action_set_taps_like_the_runner():
    for action in TAPPED_A:
        for phase in range(20):
            assert EXTENDED_ACTION_SET.buttons_at(action, phase) == buttons_at(action, phase)
    assert EXTENDED_ACTION_SET.buttons_at(2, 7) == ("right", "b")


def test_curriculum_moves_back_on_success():
    cfg = config()
    curriculum = Curriculum(cfg, waypoints=100)
    start = curriculum.frontier
    assert start == 100 - 1 - cfg.curriculum.span
    episode = {
        "start_mode": "curriculum",
        "start_waypoint": start,
        "waypoint": start,
        "target": True,
    }
    moved = [curriculum.add(episode) for _ in range(cfg.curriculum.window)]
    assert moved[-1] and curriculum.frontier == start - cfg.curriculum.step
    # Episodes drawn before the move (behind the new window) and other starts do not count.
    assert not curriculum.add(episode | {"start_waypoint": 99})
    assert not curriculum.add(episode | {"start_mode": "level"})
    assert len(curriculum.results) == 0
    # Progress of success_waypoints counts as a success without a finish.
    reach = cfg.curriculum.success_waypoints
    assert reach is not None
    far = episode | {"start_waypoint": curriculum.frontier, "target": False}
    curriculum.add(far | {"waypoint": curriculum.frontier + reach})
    curriculum.add(far | {"waypoint": curriculum.frontier + reach - 1})
    assert list(curriculum.results) == [True, False]


def test_eval_seeds_differ_per_checkpoint():
    from dkl_agents.ppo.route_train import eval_plan

    def seeds(checkpoint: int) -> list[int]:
        plans = eval_plan(config(), checkpoint, 32, False, 8)
        return sorted(spec["seed"] for plan in plans for spec in plan)

    assert seeds(250_000) == seeds(250_000)  # reproducible for one checkpoint
    assert not set(seeds(250_000)) & set(seeds(500_000))  # new seeds for the next eval
    assert len(set(seeds(250_000))) == 32


def test_own_run_buffer_keeps_newest_samples():
    from dkl_agents.ppo.own_runs import OwnRunBuffer
    from dkl_agents.ppo.screen_pack import pack_screen

    def episode(n: int, value: int) -> dict:
        screen = np.full((4, 5, 2), value, np.uint8)
        return {
            "screens": [pack_screen(screen)] * n,
            "vectors": np.zeros((n, 3), np.float32),
            "actions": np.full(n, value, np.int64),
            "waypoints": np.arange(n),
            "returns": np.arange(n, dtype=np.float32),
        }

    buffer = OwnRunBuffer(max_samples=25, screen_shape=(4, 5, 2))
    for value in (1, 2, 3):
        buffer.add(episode(10, value))
    assert len(buffer) == 20 and len(buffer.episodes) == 2  # the oldest episode was dropped
    observations, actions, returns = buffer.batch(np.array([0, 19]))
    assert actions.tolist() == [2, 3] and returns.tolist() == [0.0, 9.0]
    assert (observations["screen"][1] == 3).all()
    assert buffer.column("waypoints").shape == (20,)


def test_own_run_buffer_keeps_the_fastest_runs():
    from dkl_agents.ppo.own_runs import OwnRunBuffer
    from dkl_agents.ppo.screen_pack import pack_screen

    def episode(n: int, value: int) -> dict:
        return {
            "screens": [pack_screen(np.full((4, 5, 2), value, np.uint8))] * n,
            "vectors": np.zeros((n, 3), np.float32),
            "actions": np.full(n, value, np.int64),
            "waypoints": np.arange(n),
            "returns": np.zeros(n, np.float32),
        }

    # Pace = length here: the 12-step run is the slowest and goes, although it is not the oldest.
    buffer = OwnRunBuffer(
        max_samples=25, screen_shape=(4, 5, 2), keep="fastest", pace_of=lambda e: len(e["actions"])
    )
    for n, value in ((8, 1), (12, 2), (9, 3), (7, 4)):
        buffer.add(episode(n, value))
    assert sorted(int(e["actions"][0]) for e in buffer.episodes) == [1, 3, 4]
    assert len(buffer) == 24 and sorted(buffer.paces().tolist()) == [7, 8, 9]
    # A run slower than all kept runs does not stay.
    buffer.add(episode(10, 5))
    assert 5 not in {int(e["actions"][0]) for e in buffer.episodes}
    with pytest.raises(ValueError):
        OwnRunBuffer(25, (4, 5, 2), keep="fastest")


def test_hazard_map_finds_the_hard_spot():
    from dkl_agents.ppo.hard_spots import HazardMap

    hazard = HazardMap(waypoints=50, decay=1.0, threshold=0.3, min_visits=10, lead=3)
    for i in range(40):
        # Most episodes from 0 die at waypoint 20; a few get through and finish.
        through = i % 5 == 0
        hazard.add({"start_waypoint": 0, "waypoint": 49 if through else 20,
                    "stop": "S05" if through else "S06"})  # fmt: skip
    hazard.add({"start_waypoint": 30, "waypoint": 35, "stop": "S07"})  # truncation: no failure
    assert hazard.hard().tolist() == [20]
    # Hysteresis: the spot stays hard at a rate between 0.2 and 0.3, and is released below 0.2.
    hazard.failures[20] = 0.25 * hazard.visits[20]
    assert hazard.hard().tolist() == [20]
    hazard.failures[20] = 0.15 * hazard.visits[20]
    assert hazard.hard().tolist() == []
    hazard.failures[20] = 0.8 * hazard.visits[20]
    assert hazard.hard().tolist() == [20]
    weights = hazard.sample_weights(np.array([10, 16, 17, 18, 20, 21, 40]))
    # Samples 0 to 3 waypoints before the spot (17 to 20) are cloned, the others are not.
    assert (weights[[2, 3, 4]] > 0).all() and weights[[0, 1, 5, 6]].sum() == 0
    assert hazard.rates()[35] == 0  # too few visits to judge
    # Behind the curriculum frontier the spot gets no cloning and no practice starts.
    assert [w for w, _ in hazard.spot_weights()] == [20]
    hazard.first = 21
    assert hazard.spot_weights() == [] and hazard.sample_weights(np.array([18, 20])).sum() == 0


def test_multi_level_config_gives_each_level_its_own_route_file():
    from pydantic import ValidationError

    from dkl_agents.ppo.route import route_path

    cfg = RoutePPOConfig.model_validate(multi_data())
    single = [cfg.for_level(task) for task in cfg.levels]
    assert [c.level_name for c in single] == ["jj", "ff", "l3", "l5", "l6"]
    assert [c.level.main_map for c in single] == [0x01, 0x00, 0x09, 0x0A, 0x0D]
    assert len({route_path(c) for c in single}) == 5
    # Level 1 is fast already; levels 2 to 4 are first learned without the speed rewards.
    assert [c.reward.momentum > 0 for c in single] == [True, False, False, False, False]
    assert [c.pace.enabled for c in single] == [True, False, False, False, False]
    assert [c.starts.level_start for c in single] == [0.2, 1.0, 1.0, 1.0, 1.0]
    assert not any(c.levels for c in single)
    assert cfg.levels[0].learned and cfg.levels[0].teacher is not None  # level 1 is protected
    assert route_path(config()).name == "route.pkl"  # single-level runs keep their file
    with pytest.raises(ValidationError, match="add up"):
        RoutePPOConfig.model_validate(multi_data() | {"ppo": multi_data()["ppo"] | {"n_envs": 13}})


def test_scoped_logger_groups_the_charts_of_a_level():
    from dkl_agents.ppo.route_train import ScopedLogger

    class Sink(dict):
        record = dict.__setitem__

    sink = Sink()
    ScopedLogger(sink, "ff").record("eval/target_rate", 0.5)
    ScopedLogger(sink, None).record("eval/target_rate", 0.9)
    assert sink == {"ff/eval/target_rate": 0.5, "eval/target_rate": 0.9}


def test_pace_map_finds_slow_waypoints_and_fast_passes():
    from dkl_agents.ppo.pace import PaceMap, arrival_frames

    # Waypoints skipped by a shortcut count from the next one reached; the start is unknown.
    arrival = arrival_frames(np.array([1, 1, 2, 4]), count=6, frame_skip=4)
    assert np.isnan(arrival[:2]).all() and arrival[2:].tolist() == [8, 12, 12, 16, 16]

    def episode(steps_at_10: int) -> np.ndarray:
        steps = np.ones(20, int)
        steps[10] = steps_at_10  # env steps spent at waypoint 10
        return np.concatenate([[-1], np.repeat(np.arange(20), steps)])

    reference = np.arange(21) * 4  # the route takes one step per waypoint
    pace = PaceMap(reference, 4, window=4, min_excess=8, quantile=0.25, min_passes=4)
    episodes = [episode(n) for n in (2, 11, 11, 11, 11, 11, 11, 11)]
    pace.update(episodes)
    assert pace.slow().tolist() == [9, 10, 11, 12]  # windows [w - 2, w + 2) over waypoint 10
    assert pace.demo_weights(np.array([-1, 5, 10])).tolist() == [0.0, 0.0, 40.0]
    weights = pace.own_weights(episodes)
    assert len(weights) == sum(map(len, episodes))
    assert weights[: len(episodes[0])].max() == 36.0  # 9 steps faster than the median
    assert weights[len(episodes[0]) :].sum() == 0  # the slow passes are not cloned


def test_route_env_replays_reference(rom):
    """The route env (ported 100% rules) must agree with the Go-Explore runner on the route."""
    cfg = config()
    if not (paths.run_dir(cfg.route.archive_run) / "archive.pkl").exists():
        pytest.skip(f"no archive for {cfg.route.archive_run}")
    from dkl_agents.ppo.imitation import demo_dataset
    from dkl_agents.ppo.route import build_route
    from dkl_agents.ppo.route_env import BUTTON_INPUTS, VECTOR_SIZE, RouteEnv, RouteReward

    route = build_route(
        cfg.model_copy(update={"route": cfg.route.model_copy(update={"max_archive_starts": 50})}),
        log=lambda *_: None,
    )
    # Letters never drop along the route (the RAM byte reads 0 at room transitions).
    letters = [w.letters for w in route.waypoints]
    assert all(b & a == a for a, b in zip(letters, letters[1:], strict=False))
    env = RouteEnv(cfg, route)
    try:
        data, actions, sample_waypoints, end = demo_dataset(env)
        assert end["target"] and end["level_frames"] == route.frames
        assert end["waypoint"] == len(route.waypoints) - 1
        assert data["screen"].shape[1:] == (64, 80, 20)
        assert data["vector"].shape[1:] == (VECTOR_SIZE,)
        assert len(actions) == -(-route.frames // cfg.env.frame_skip)
        assert len(sample_waypoints) == len(actions)
        assert (np.diff(sample_waypoints) >= 0).all()  # the replay never goes back
        # Every start mode loads a state from which the game runs on.
        modes = set()
        for seed in range(30):  # enough seeds to draw every mode (20% level starts)
            observation, _ = env.reset(seed=seed)
            modes.add(env.tracker.start_info.mode)
            assert np.isfinite(observation["vector"]).all()
            env.step(0)
        assert modes == {"level", "curriculum", "archive"}
        # Hard-spot starts: 1 to hard_spot_back waypoints before the spot.
        env.route_config = cfg.model_copy(
            update={"starts": cfg.starts.model_copy(update={"hard_spot": 1.0})}
        )
        env.set_hard_spots([(60, 1.0)])
        for seed in range(5):
            env.reset(seed=seed)
            info = env.tracker.start_info
            assert info.mode == "hard_spot"
            assert 60 - cfg.starts.hard_spot_back <= info.waypoint < 60
        # Path shaping: a demo state just before the spot lies on the reference path.
        assert route.path is not None and len(route.path) >= route.frames - 1
        reward = env.reward_function
        assert isinstance(reward, RouteReward)
        reward.settings = cfg.reward.model_copy(update={"path_shaping": 1.0})
        env.reset(seed=7)
        assert -1.0 < reward.potential(env.state) <= 0.0  # within 32 px of the path
        # Along the route (frames measured): a jump loses momentum, a run off a ledge keeps it, and
        # a bounce off an enemy gives full momentum in the air.
        env.reset(options={"level_start": True, "start_delay": 0})
        momentum = [0.0]
        for action, hold in route.genes:
            for phase in range(hold):
                if not env.done:
                    env.step_segments([(action, 1, phase)])
                    momentum.append(env.tracker.momentum())
        assert max(momentum[100:125]) < 0.5  # jump at frame 95
        assert min(momentum[294:308]) == 1.0  # ledge at frame 292
        assert max(momentum[2750:2765]) < 0.5 and min(momentum[2776:2815]) == 1.0  # Kritter at 2771
        # Momentum: grows through a held roll to 1 at running speed, and a hop loses part of it.
        env.reset(options={"level_start": True, "start_delay": 0})
        held = []
        for _ in range(11):
            env.step(2)  # right + B
            held.append(env.tracker.momentum())
        assert held == sorted(held) and held[-1] == 1.0
        for _ in range(3):
            env.step(3)  # right + A
        assert env.tracker.momentum() < 0.5
        # A stall is cut off (PPO counts the value of going on), or a failure with reward.stall.
        for stall, expected in ((None, (False, True)), (-10.0, (True, False))):
            strict = RouteEnv(
                cfg.model_copy(update={"reward": cfg.reward.model_copy(update={"stall": stall})}),
                route,
                worker_id=1,
            )
            strict.reset(options={"level_start": True, "start_delay": 0})
            total, ended, cut = 0.0, False, False
            while not (ended or cut):
                _, total, ended, cut, _ = strict.step(0)  # stands still
            assert strict.tracker.stop == "S06" and (ended, cut) == expected
            assert (total < -9) == (stall is not None)
            strict.close()
        # Button inputs: the held buttons come after the other values.
        seen = RouteEnv(
            cfg.model_copy(update={"env": cfg.env.model_copy(update={"button_inputs": True})}),
            route,
            worker_id=2,
        )
        observation, _ = seen.reset(options={"level_start": True, "start_delay": 0})
        assert observation["vector"].shape == (VECTOR_SIZE + BUTTON_INPUTS,)
        assert observation["vector"][VECTOR_SIZE:].tolist() == [0, 0, 0, 0, 0]
        for step in (1, 2):
            observation, *_ = seen.step(4)  # right + B + A
            buttons = observation["vector"][VECTOR_SIZE:]
            assert buttons[:3].tolist() == [1, step / 8, 1]
        observation, *_ = seen.step(2)  # right + B: A is released
        assert observation["vector"][VECTOR_SIZE : VECTOR_SIZE + 3].tolist() == [0, 0, 1]
        seen.close()
        # Late inputs: seeded, every step still takes frame_skip frames, off by default.
        delayed = cfg.model_copy(
            update={"env": cfg.env.model_copy(update={"input_delay_probability": 1.0})}
        )
        assert delayed.without_input_delay().env.input_delay_probability == 0

        def play(seed: int, with_delay: bool) -> tuple[list[float], int]:
            env.route_config = delayed if with_delay else cfg
            env.reset(seed=seed, options={"level_start": True, "start_delay": 0})
            xs = []
            for action in [2, 2, 1, 2, 5, 2, 0, 2]:
                env.step(action)
                xs.append(env.state.x)
            return xs, env.frame

        assert play(3, True) == play(3, True)
        assert play(3, True)[0] != play(4, True)[0]
        assert play(3, False)[0] == play(4, False)[0] != play(3, True)[0]
        assert play(3, True)[1] == play(3, False)[1] == 8 * cfg.env.frame_skip
        env.route_config = cfg.model_copy(
            update={"starts": cfg.starts.model_copy(update={"hard_spot": 1.0})}
        )
        # Own-state starts: a state captured on the way to a hard spot is used as a start.
        hard = env.route_config  # hard-spot starts at 100%, from the step above
        env.route_config = hard.model_copy(
            update={
                "starts": hard.starts.model_copy(
                    update={"own_hard_spot": 1.0, "own_capture_probability": 1.0}
                )
            }
        )
        env.reset(seed=0)  # a hard-spot start before 60 (no own states yet)
        env.tracker.start_waypoint = 0  # as if it had arrived from further back
        env._capture_offset = cfg.starts.hard_spot_back  # capture anywhere in the window
        env.step(0)
        assert len(env._own_states) == 1
        env.reset(seed=1)
        assert env.tracker.start_info.mode == "own_hard_spot"
        env.step(0)
    finally:
        env.close()


def test_stall_needs_a_long_wait_without_a_new_best():
    from dkl_agents.ppo.hard_spots import stalled

    rising = [i / 40 for i in range(30)]
    assert not stalled(rising, window=4, patience=8, min_gain=0.02)
    flat = rising[:10] + [0.25] * 20
    assert stalled(flat, window=4, patience=8, min_gain=0.02)
    assert not stalled(flat[:14], window=4, patience=8, min_gain=0.02)  # too short to judge
    lucky = flat[:-1] + [0.9]  # one lucky test lifts the rolling mean by more than min_gain
    assert not stalled(lucky, window=4, patience=8, min_gain=0.02)


def test_targeted_practice_per_level():
    from dkl_agents.ppo.route_config import RoutePPOConfig

    data = RoutePPOConfig.model_validate(multi_data()).model_dump()
    data["starts"]["targeted"]["mode"] = "after_stall"
    data["levels"][1]["targeted"] = "on"
    data["levels"][1]["learned"] = False  # the live run marks level 2 learned since 147.5 M
    config = RoutePPOConfig.model_validate(data)
    modes = [config.for_level(task).starts.targeted.mode for task in config.levels]
    # Level 1 is learned: never targeted. Level 3 "on" (M16) and level 4 "off" (M21) in multi.yaml.
    assert modes == ["off", "on", "on", "on", "on"]


def test_hard_spot_mark_per_level():
    from dkl_agents.ppo.route_config import RoutePPOConfig

    data = RoutePPOConfig.model_validate(multi_data()).model_dump()
    data["bc"]["hazard_threshold"] = 0.12
    data["levels"][2]["hazard_threshold"] = 0.2
    config = RoutePPOConfig.model_validate(data)
    marks = [config.for_level(task).bc.hazard_threshold for task in config.levels]
    assert marks == [0.12, 0.12, 0.2, 0.07, 0.07]  # levels 5, 6: multi.yaml


def test_hazard_span_counts_losses_soon_after_a_waypoint():
    from dkl_agents.ppo.hard_spots import HazardMap

    hazard = HazardMap(waypoints=50, decay=1.0, threshold=0.2, min_visits=10, lead=3, span=4)
    for i in range(100):  # 15% lost at 21 and at 23: no waypoint alone passes 0.2
        end = 21 if i < 15 else 23 if i < 30 else 49
        hazard.add({"start_waypoint": -1, "waypoint": end, "stop": "S03" if end < 49 else "S05"})
    assert hazard.rates()[20] == 0.3 and hazard.rates()[23] == 15 / 85
    assert hazard.hard().tolist() == [20, 21]


def test_more_practice_per_level():
    data = multi_data()
    data["levels"][2] |= {"hard_spot": 0.15, "own_hard_spot": 0.35, "interleave_batches": 8}
    multi = RoutePPOConfig.model_validate(data)
    level_1, level_3 = multi.for_level(multi.levels[0]), multi.for_level(multi.levels[2])
    assert level_3.starts.hard_spot == 0.15 and level_3.starts.own_hard_spot == 0.35
    assert level_3.bc.interleave_batches == 8
    assert level_1.starts.hard_spot == multi.starts.hard_spot
    assert level_1.bc.interleave_batches == multi.bc.interleave_batches


def explorer(after: int | None, probability: float, eval_mode: bool = False):
    """A RouteEnv stand-in with the attributes RouteEnv._explore reads."""
    from types import SimpleNamespace

    settings = config().env.model_copy(
        update={
            "explore_after_frames": after,
            "explore_probability": probability,
            "explore_hold": 3,
        }
    )
    return SimpleNamespace(
        route_config=SimpleNamespace(env=settings),
        eval_mode=eval_mode,
        state=SimpleNamespace(frame=0),
        tracker=SimpleNamespace(last_progress_frame=0),
        np_random=np.random.default_rng(1),
        action_set=EXTENDED_ACTION_SET,
        _explore_action=0,
        _explore_left=0,
    )


def test_exploration_starts_only_when_stuck_and_holds_its_action():
    from dkl_agents.ppo.route_env import RouteEnv

    env = explorer(after=120, probability=1.0)
    env.state.frame = 119  # 1.98 s without a new waypoint: a wait, not stuck
    assert RouteEnv._explore(env, 2) == 2  # type: ignore[arg-type]
    env.state.frame = 120
    first = RouteEnv._explore(env, 2)  # type: ignore[arg-type]
    env.np_random = np.random.default_rng(99)  # the held action does not draw again
    assert [RouteEnv._explore(env, 2) for _ in range(2)] == [first, first]  # type: ignore[arg-type]
    assert env._explore_left == 0

    for off in (explorer(None, 1.0), explorer(120, 1.0, eval_mode=True)):
        off.state.frame = 10_000
        assert RouteEnv._explore(off, 2) == 2  # type: ignore[arg-type]


def test_trainer_stores_the_played_action():
    import torch
    from gymnasium import spaces
    from stable_baselines3.common.policies import ActorCriticPolicy

    from dkl_agents.ppo.route_train import use_executed_actions

    policy = ActorCriticPolicy(spaces.Box(-1, 1, (3,)), spaces.Discrete(5), lambda _: 1e-3)
    obs = torch.tensor([[0.1, 0.2, 0.3], [0.5, -0.4, 0.0]])
    with torch.no_grad():
        sampled, _, log_probs = policy(obs)
    actions = sampled.cpu().numpy()
    played = (int(actions[1]) + 1) % 5
    rollout = {
        "infos": [{}, {"executed_action": played}],
        "actions": actions,
        "log_probs": log_probs,
        "obs_tensor": obs,
    }
    before = log_probs[0].item()
    assert use_executed_actions(rollout, policy) == 1
    assert actions[1] == played and log_probs[0].item() == before
    with torch.no_grad():
        expected = policy.get_distribution(obs).log_prob(torch.tensor([played, played]))[1]
    assert log_probs[1].item() == pytest.approx(expected.item())


def test_own_run_buffer_mixed_keeps_recent_and_fastest_halves():
    from dkl_agents.ppo.own_runs import OwnRunBuffer
    from dkl_agents.ppo.screen_pack import pack_screen

    def episode(n: int, value: int) -> dict:
        return {
            "screens": [pack_screen(np.full((4, 5, 2), value, np.uint8))] * n,
            "vectors": np.zeros((n, 3), np.float32),
            "actions": np.full(n, value, np.int64),
            "waypoints": np.arange(n),
            "returns": np.zeros(n, np.float32),
        }

    # Pace = the value here: a high value is a slow run. Halves of 20 samples, runs of 10.
    buffer = OwnRunBuffer(
        max_samples=40,
        screen_shape=(4, 5, 2),
        keep="mixed",
        pace_of=lambda e: float(e["actions"][0]),
    )
    for value in (5, 1, 9, 2, 8, 7):
        buffer.add(episode(10, value))
    kept = {e["half"]: [] for e in buffer.episodes}
    for e in buffer.episodes:
        kept[e["half"]].append(int(e["actions"][0]))
    # The two newest stay whatever their speed (8 and 7 are slow); the fast half keeps 1 and 2.
    assert sorted(kept["recent"]) == [7, 8] and sorted(kept["fast"]) == [1, 2]
    assert len(buffer) == 40 and buffer.half_sizes() == {"fast": 20, "recent": 20}


def test_warm_start_can_keep_the_hard_spot_cloning():
    from types import SimpleNamespace

    from dkl_agents.ppo.route_train import InterleavedBC

    def passes(keep: bool, warm_start: bool) -> list[bool]:
        bc = InterleavedBC.__new__(InterleavedBC)  # no model needed: only the pass order is tested
        bc.settings = SimpleNamespace(warm_keeps_hard_spots=keep)
        calls: list[bool] = []
        bc._clone = lambda steps, logger, warm_start: calls.append(warm_start)  # type: ignore[method-assign]
        bc.step(0, None, warm_start=warm_start)
        return calls

    assert passes(keep=False, warm_start=True) == [True]  # whole route only (the old behaviour)
    assert passes(keep=True, warm_start=True) == [True, False]  # whole route, then hard spots
    assert passes(keep=True, warm_start=False) == [False]  # no warm start: hard spots only


def test_monitor_blanks_the_14_hint_inputs():
    from dkl_agents.ppo.monitor import HINT_INDICES, LEVEL_5, blank_hints, dummy_route
    from dkl_agents.ppo.route_env import VECTOR_SIZE

    # SPEC.md 9.2: position (2), level time, 3 route points (9), progress, frames ahead.
    assert len(set(HINT_INDICES.tolist())) == 14
    vector = np.arange(VECTOR_SIZE + 5, dtype=np.float32) + 1  # with the 5 button inputs
    blank = blank_hints(vector)
    assert (blank[HINT_INDICES] == 0).all()
    kept = np.setdiff1d(np.arange(len(vector)), HINT_INDICES)
    assert (blank[kept] == vector[kept]).all() and vector[0] == 1  # the input is not changed
    route = dummy_route(LEVEL_5, start_y=LEVEL_5["start_y"])
    assert len(route.waypoints) == 1 and route.waypoints[0].map_id == LEVEL_5["main_map"]


def test_monitor_only_stops_on_a_lost_life_or_the_exit():
    from types import SimpleNamespace

    from dkl_agents.ppo.monitor import LenientTracker
    from dkl_agents.ppo.route_env import DYING, FINISHING

    tracker = LenientTracker.__new__(LenientTracker)  # only the stop rule is tested
    tracker.lives, tracker.kong, tracker.partner = 6, 0, True

    def state(**changes):
        values = {"player_state": 0, "lives": 6, "kong": 0, "partner": True, "map_id": 0x33}
        return SimpleNamespace(**{**values, **changes})

    assert tracker._stop(state(player_state=DYING)) is None  # a hit
    assert tracker._stop(state(kong=1, partner=False)) is None  # Diddy takes over
    assert (tracker.kong, tracker.partner) == (1, False)  # the new reference
    assert tracker._stop(state(kong=0, partner=True)) is None  # and back
    assert tracker._stop(state(lives=5)) == "S04"
    assert tracker._stop(state(player_state=FINISHING)) == "S05"


def test_fall_cost_follows_the_height_below_the_route():
    from types import SimpleNamespace

    from dkl_agents.ppo.route_config import RewardSettings
    from dkl_agents.ppo.route_env import RouteReward

    wp = lambda map_id, row: SimpleNamespace(map_id=map_id, row=row)  # noqa: E731
    route = SimpleNamespace(
        waypoints=[wp(0x0B, 10), wp(0x23, 2), wp(0x0B, 8)], cell_height=32, path=None
    )
    tracker = SimpleNamespace(
        route=route,
        level=SimpleNamespace(main_map=0x0B),
        waypoint=0,
        waypoints_gained=0,
        waypoint_momentum=0.0,
        new_bits=0,
        new_letters=0,
        new_defeats=0,
        new_useless_jumps=0,
        momentum=lambda: 0.0,
        clear_events=lambda: None,
    )
    settings = RewardSettings(fall_shaping=1.0, fall_tolerance=48, fall_cap=10, step=0.0)
    reward = RouteReward(tracker, settings)
    at = lambda y, map_id=0x0B: SimpleNamespace(map_id=map_id, x=0.0, y=y)  # noqa: E731
    centre = 10 * 32 + 16
    reward.reset(at(centre))
    assert reward(at(centre), at(centre + 40), None) == 0.0  # within the tolerance
    assert reward(at(centre), at(centre + 48 + 96), None) == pytest.approx(
        -3.0
    )  # fell 3 cells more
    assert reward(at(centre), at(centre + 48 + 32), None) == pytest.approx(2.0)  # climbed 2 back
    assert reward(at(centre), at(centre + 48 + 9999), None) == pytest.approx(-9.0)  # capped at 10
    tracker.waypoint = 1  # in a room: no cost, and the room keeps the height of waypoint 0
    assert reward.fall_potential(at(5000, map_id=0x23)) == 0.0
    assert reward.fall_potential(at(centre + 48 + 64)) == pytest.approx(-2.0)
    tracker.waypoint = -1  # a level start before the first waypoint
    assert reward.fall_potential(at(centre + 500)) == 0.0
    reward.settings = settings.model_copy(update={"fall_shaping": 0.0})
    tracker.waypoint = 0
    assert reward.fall_potential(at(centre + 500)) == 0.0  # off by default


def test_practice_focus_draws_route_starts_from_its_stretch():
    from types import SimpleNamespace

    from dkl_agents.ppo.route_config import PracticeFocus, StartMix
    from dkl_agents.ppo.route_env import RouteEnv

    starts = StartMix(
        level_start=0.0,
        curriculum=1.0,
        archive=0.0,
        focus=PracticeFocus(first=40, last=49, share=1.0),
    )
    env = SimpleNamespace(
        route=SimpleNamespace(
            waypoints=[
                SimpleNamespace(frames=i, bonus_mask=0, letters=0, state=b"") for i in range(100)
            ]
        ),
        route_config=SimpleNamespace(
            starts=starts, curriculum=SimpleNamespace(span=12, review_share=0.3)
        ),
        np_random=np.random.default_rng(0),
        _own_states=[],
        _hard_spots=[],
        _mix=(0.0, 1.0),
        _archive_waypoints=np.array([]),
        curriculum_done=True,
        frontier=0,
    )
    picks = {RouteEnv._draw_start(env)[0].waypoint for _ in range(200)}
    assert picks <= set(range(40, 50)) and len(picks) > 5
    env.route_config.starts = starts.model_copy(
        update={"focus": starts.focus.model_copy(update={"share": 0.0})}
    )
    picks = {RouteEnv._draw_start(env)[0].waypoint for _ in range(200)}
    assert max(picks) > 60 and min(picks) < 30  # the whole route
    # Before the curriculum is done, the focus still draws from its stretch (below the frontier).
    env.route_config.starts = starts
    env.curriculum_done, env.frontier = False, 70
    picks = {RouteEnv._draw_start(env)[0].waypoint for _ in range(200)}
    assert picks <= set(range(40, 50))


def test_several_focus_stretches_share_the_route_starts():
    from types import SimpleNamespace

    from dkl_agents.ppo.route_config import PracticeFocus, StartMix
    from dkl_agents.ppo.route_env import RouteEnv

    starts = StartMix(
        level_start=0.0,
        curriculum=1.0,
        archive=0.0,
        focus=[
            PracticeFocus(first=0, last=9, share=0.5),
            PracticeFocus(first=80, last=89, share=0.5),
        ],
    )
    env = SimpleNamespace(
        route=SimpleNamespace(
            waypoints=[
                SimpleNamespace(frames=i, bonus_mask=0, letters=0, state=b"") for i in range(100)
            ]
        ),
        route_config=SimpleNamespace(
            starts=starts, curriculum=SimpleNamespace(span=12, review_share=0.3)
        ),
        np_random=np.random.default_rng(0),
        _own_states=[],
        _hard_spots=[],
        _mix=(0.0, 1.0),
        _archive_waypoints=np.array([]),
        curriculum_done=True,
        frontier=0,
    )
    picks = [RouteEnv._draw_start(env)[0].waypoint for _ in range(400)]
    low = sum(p < 10 for p in picks)
    high = sum(80 <= p < 90 for p in picks)
    assert low + high == 400 and 150 < low < 250


def test_level_task_sets_the_fall_cost_and_focus_for_its_level_only():
    # Level 4 left multi.yaml (M29); its specialist config keeps the M26 settings.
    l4_cfg = RoutePPOConfig.load(Path("configs/ppo/l4_specialist.yaml"))
    l4 = next(t for t in l4_cfg.levels if t.name == "l4")
    assert l4_cfg.for_level(l4).reward.fall_shaping > 0
    assert l4_cfg.for_level(l4).starts.focus is not None
    cfg = RoutePPOConfig.load(Path("configs/ppo/multi.yaml"))
    for task in cfg.levels:
        assert cfg.for_level(task).reward.fall_shaping == 0
        assert cfg.for_level(task).starts.focus == task.practice_focus
    assert l4_cfg.for_level(l4).reward.momentum == 0  # speed: false still holds


def test_own_run_settings_of_one_level():
    cfg = RoutePPOConfig.load(Path("configs/ppo/multi.yaml"))
    own = {t.name: cfg.for_level(t).own_runs for t in cfg.levels}
    assert (own["l6"].own_share, own["l6"].min_cover) == (1.0, 0.5)
    assert (own["l3"].own_share, own["l3"].min_cover) == (0.5, 0.0)


def test_forbidden_area_ends_the_route_episode_as_a_failure():
    from types import SimpleNamespace

    from dkl_agents.goexplore.config import LevelConfig
    from dkl_agents.ppo.route_env import DAMAGE_STOPS, RouteTracker

    level = LevelConfig(save_state="x", main_map=5, forbidden_areas=[(0, 300, 70, 460)])
    tracker = SimpleNamespace(
        level=level,
        lives=3,
        kong=0,
        partner=False,
        allowed={5},
        previous_state=0,
        previous_map=5,
        mask=0,
    )

    def stop(x: float, y: float, map_id: int = 5) -> str | None:
        state = SimpleNamespace(
            player_state=0, lives=3, kong=0, partner=False, map_id=map_id, x=x, y=y
        )
        return RouteTracker._stop(tracker, state)  # type: ignore[arg-type]

    assert stop(59, 392) == "S14" and "S14" in DAMAGE_STOPS
    assert stop(87, 392) is None  # the start
    assert stop(59, 200) is None  # above the area


def test_a_fall_past_a_later_waypoint_does_not_count_until_the_landing():
    from types import SimpleNamespace

    from dkl_agents.ppo.route_env import JUMPING, ON_GROUND, RouteTracker

    def waypoint_after(fall_skip: int | None, player_state: int, dy: float, ahead: int) -> int:
        tracker = SimpleNamespace(
            route=SimpleNamespace(
                cell_width=32, cell_height=32, waypoints=[SimpleNamespace(frames=0)] * 40
            ),
            settings=SimpleNamespace(lookahead=20, fall_skip=fall_skip),
            index={(11, 4, 106, 0, 0, 0): [10 + ahead]},
            mask=0, letters=0, waypoint=10, waypoints_gained=0, waypoint_momentum=0.0,
            previous_dy=dy, momentum=lambda: 0.0, level_frames=lambda _: 0,
        )  # fmt: skip
        state = SimpleNamespace(map_id=11, x=130.0, y=3400.0, player_state=player_state, frame=1)
        RouteTracker._advance(tracker, state)  # type: ignore[arg-type]
        return tracker.waypoint

    assert waypoint_after(None, JUMPING, 4.0, 9) == 19  # level 4: paid for the fall
    assert waypoint_after(3, JUMPING, 4.0, 9) == 10
    assert waypoint_after(3, ON_GROUND, 0.0, 9) == 19  # landed: the shortcut counts
    assert waypoint_after(3, JUMPING, -4.0, 9) == 19  # rising, e.g. out of a barrel
    assert waypoint_after(3, JUMPING, 4.0, 2) == 12  # the next cells of a normal jump


def test_explored_action_log_prob_has_a_floor():
    import torch

    from dkl_agents.ppo.route_train import MIN_EXPLORED_LOG_PROB, use_executed_actions

    class Sure:  # a policy that is all but certain of action 0
        def get_distribution(self, obs):
            logits = torch.tensor([[0.0, -400.0, -400.0]] * len(obs))
            return SimpleNamespace(
                log_prob=lambda a: torch.distributions.Categorical(logits=logits).log_prob(a)
            )

    from types import SimpleNamespace

    rollout = {
        "infos": [{}, {"executed_action": 1}],
        "actions": np.array([0, 0]),
        "log_probs": torch.tensor([-0.1, -0.1]),
        "obs_tensor": [0, 0],
    }
    assert use_executed_actions(rollout, Sure()) == 1
    assert rollout["actions"][1] == 1
    assert float(rollout["log_probs"][1]) == MIN_EXPLORED_LOG_PROB
    assert abs(float(rollout["log_probs"][0]) + 0.1) < 1e-6


def test_a_roadblock_opens_when_its_bonus_room_is_taken():
    from dkl_agents.goexplore.config import in_forbidden_area

    areas = [(450, 0, 5000, 600, 2)]  # level 6: right of the cliff until room bit 2 (0x38)
    assert in_forbidden_area(areas, 600, 300, bonus_mask=0)
    assert in_forbidden_area(areas, 600, 300, bonus_mask=0b011)  # other rooms do not open it
    assert not in_forbidden_area(areas, 600, 300, bonus_mask=0b100)
    assert not in_forbidden_area(areas, 400, 300, bonus_mask=0)
    assert in_forbidden_area([(0, 300, 70, 460)], 59, 392, bonus_mask=0b111)  # no bit: always


def test_defeat_watch_counts_a_stomp_but_not_a_tire_bounce():
    from dkl_agents.ppo.route_env import DefeatWatch
    from dkl_core.tools.explore import GameObject

    snake, tire = 0x5480, 0x4B4E
    watch = DefeatWatch()
    # Bounce over a snake (10 px below the Kong) and a tire further away; then the snake falls.
    objects = [GameObject(3, 583, 298, snake), GameObject(0, 700, 392, tire)]
    assert watch.update(objects, 0, 590, 288, True, False) == 0
    assert watch.update([GameObject(3, 590, 320, snake)], 10, 600, 240, False, False) == 0
    assert watch.update([GameObject(3, 600, 360, snake)], 30, 610, 220, False, False) == 1
    assert watch.defeats == 1 and not watch.pending
    # A bounce on a tire: the tire stays where it is, so nothing is counted.
    watch = DefeatWatch()
    watch.update([GameObject(0, 428, 392, tire)], 0, 430, 380, True, False)
    for frame in range(1, 100):
        assert watch.update([GameObject(0, 428, 392, tire)], frame, 430, 300, False, False) == 0
    assert watch.defeats == 0 and not watch.pending


def test_defeat_watch_counts_a_roll_into_an_enemy():
    from dkl_agents.ppo.route_env import DefeatWatch
    from dkl_core.tools.explore import GameObject

    snake = 0x5480
    watch = DefeatWatch()
    # Level 6, measured: rolling at the snake's height, 20 px away; it rises, then falls 57 px.
    assert watch.update([GameObject(3, 588, 297, snake)], 27, 567, 305, False, True) == 0
    assert watch.update([GameObject(3, 600, 278, snake)], 39, 587, 305, False, True) == 0
    assert watch.update([GameObject(3, 624, 361, snake)], 63, 629, 305, False, False) == 1
    # Rolling past an enemy one floor lower is no contact.
    watch = DefeatWatch()
    watch.update([GameObject(3, 588, 392, snake)], 0, 580, 305, False, True)
    assert not watch.pending


def test_a_jump_that_gains_nothing_is_useless():
    from types import SimpleNamespace

    from dkl_agents.ppo.route_env import JUMPING, ON_GROUND, RouteTracker

    t = SimpleNamespace(
        previous_state=ON_GROUND, previous_map=13, waypoint=5, mask=0, letters=0,
        defeat_watch=SimpleNamespace(defeats=0), jump_from=None, jump_rose=False,
        new_useless_jumps=0, useless_jumps=0,
    )  # fmt: skip

    def frame(state: int, dy: float) -> None:
        RouteTracker._check_jump(t, SimpleNamespace(player_state=state, map_id=13), dy)  # type: ignore[arg-type]
        t.previous_state = state

    for state, dy in ((JUMPING, 0), (JUMPING, -6), (JUMPING, 5), (ON_GROUND, 0)):
        frame(state, dy)  # a jump in place
    assert t.useless_jumps == 1
    for state, dy in ((JUMPING, 0), (JUMPING, -6), (JUMPING, 5)):
        frame(state, dy)
    t.waypoint = 7  # a jump forward: two new waypoints
    frame(ON_GROUND, 0)
    assert t.useless_jumps == 1
    for state, dy in ((JUMPING, 2), (JUMPING, 5), (ON_GROUND, 0)):
        frame(state, dy)  # a fall off a ledge (no rise) is not a jump
    assert t.useless_jumps == 1
