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
    assert [c.level_name for c in single] == ["jj", "ff", "l3"]
    assert [c.level.main_map for c in single] == [0x01, 0x00, 0x09]
    assert len({route_path(c) for c in single}) == 3
    # Level 1 is fast already; levels 2 and 3 are first learned without the speed rewards.
    assert [c.reward.momentum > 0 for c in single] == [True, False, False]
    assert [c.pace.enabled for c in single] == [True, False, False]
    assert [c.starts.level_start for c in single] == [0.2, 1.0, 1.0]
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
    assert modes == ["off", "on", "after_stall"]  # level 1 is learned: never targeted


def test_hard_spot_mark_per_level():
    from dkl_agents.ppo.route_config import RoutePPOConfig

    data = RoutePPOConfig.model_validate(multi_data()).model_dump()
    data["bc"]["hazard_threshold"] = 0.12
    data["levels"][2]["hazard_threshold"] = 0.2
    config = RoutePPOConfig.model_validate(data)
    marks = [config.for_level(task).bc.hazard_threshold for task in config.levels]
    assert marks == [0.12, 0.12, 0.2]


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
