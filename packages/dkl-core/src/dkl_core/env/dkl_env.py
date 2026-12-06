"""DKLEnv: the single way for any agent to run the game (spec Phase 2, Section 14)."""

from __future__ import annotations

import copy
import io
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import gymnasium as gym

from dkl_core import paths
from dkl_core.emu import DKLEmulator
from dkl_core.env.actions import ALL_BUTTONS, ActionSet
from dkl_core.env.config import EnvConfig
from dkl_core.env.interfaces import MaxXProgress, ObservationBuilder, RamScalars, RewardFunction
from dkl_core.env.observer import EmulatorView, EpisodeContext, EpisodeResult, Observer
from dkl_core.env.state import GameState
from dkl_core.env.stop import TERMINATING, StopConditions, StopTracker


class DKLEnv(gym.Env):
    metadata = {"render_modes": []}
    # Stops that end the episode for real (no value bootstrap); all other stops truncate it.
    terminating_stops: frozenset[str] = frozenset(TERMINATING)

    def __init__(
        self,
        config: EnvConfig | None = None,
        observation: ObservationBuilder | None = None,
        reward: RewardFunction | None = None,
        observers: Sequence[Observer] = (),
        action_set: ActionSet | None = None,
        experiment_id: str = "default",
        worker_id: int = 0,
        stops: StopTracker | None = None,
    ) -> None:
        super().__init__()
        self.config = config or EnvConfig()
        self.observation_builder = observation or RamScalars()
        self.reward_function = reward or MaxXProgress()
        self.observers = list(observers)
        self.action_set = action_set or ActionSet()
        self.experiment_id = experiment_id
        self.worker_id = worker_id

        self.emulator = DKLEmulator(window="null")
        self.view = EmulatorView(self.emulator.pyboy, self.emulator.memory_map)
        self.render_screen = self.observation_builder.needs_screen or any(
            o.needs_screen for o in self.observers
        )
        self.stops: StopTracker = stops or StopConditions(
            no_progress_frames=self.config.no_progress_frames,
            max_steps=self.config.max_steps,
            enabled=frozenset(self.config.stop_conditions),
        )
        self.action_space = gym.spaces.Discrete(len(self.action_set))
        self.observation_space = self.observation_builder.space()
        self._pressed: set[str] = set()
        # The action held in the last step and its frame count: a tapped-A action that is held
        # over several steps continues its tap rhythm instead of starting it again each step.
        self._last_action: int | None = None
        self._hold_phase = 0
        self._episode_counter = 0
        self.context: EpisodeContext | None = None

    # --- Gymnasium API ---------------------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        save_state = options.get("save_state", self.config.save_state)
        state_bytes = options.get("state_bytes")
        if state_bytes is not None:
            # A start in the middle of a level (e.g. a Go-Explore archive state). Such a state
            # keeps the buttons that were held when it was made: release every button.
            self.emulator.pyboy.load_state(io.BytesIO(state_bytes))
            for button in ALL_BUTTONS:
                self.emulator.pyboy.button_release(button)
            self._pressed = set()
        else:
            self.emulator.load_state(paths.state_path(save_state))
            self._release_all()
        self._last_action = None
        self._hold_phase = 0
        self.frame = 0
        self.steps = 0
        self.total_reward = 0.0
        self.done = False

        delay = int(options.get("start_delay", self._random_delay()))
        for _ in range(delay):
            self.emulator.tick(1, render=False)

        self.state = GameState.read(self.emulator.memory_map, self.emulator.pyboy.memory, 0)
        self.start_state = self.state
        self.stops.reset(self.state)
        self.reward_function.reset(self.state)

        context = options.get("context") or EpisodeContext(
            experiment_id=self.experiment_id,
            episode_id=self._episode_counter,
            worker_id=self.worker_id,
            save_state=save_state,
            seed=seed,
        )
        self.context = context
        self._episode_counter += 1
        for observer in self.observers:
            observer.on_episode_start(context, self.state)
        # "episode_context", not "episode": Stable-Baselines3 reserves info["episode"] for its
        # own episode statistics (Monitor wrapper).
        return self._observation(), self._info(None) | {"episode_context": context}

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        return self.step_frames(action, self.config.frame_skip)

    def step_frames(
        self, action: int, frames: int
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Hold one action for `frames` frames. Open-loop genes use their own hold time."""
        action = int(action)
        phase = self._hold_phase if action == self._last_action else 0
        return self.step_segments([(action, frames, phase)])

    def step_segments(
        self, segments: Sequence[tuple[int, int, int]]
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """One env step made of several holds: (action, frames, tap phase at the first frame).

        Used to replay a route whose holds do not line up with the frame skip: the emulator
        plays the route exactly, and the agent still sees one observation per step.
        """
        if self.done:
            raise RuntimeError("episode is over: call reset()")
        assert self.context is not None
        previous = self.state
        stop: str | None = None
        for action, frames, phase in segments:
            action = int(action)
            played = 0
            for offset in range(frames):
                # _hold only sends changes, so a held button stays held (a held A is one jump).
                self._hold(self.action_set.buttons_at(action, phase + offset))
                self.emulator.tick(1, render=self.render_screen)
                self.frame += 1
                played += 1
                self.state = GameState.read(
                    self.emulator.memory_map, self.emulator.pyboy.memory, self.frame
                )
                for observer in self.observers:
                    observer.on_frame(self.context, self.state, self.view)
                stop = self.stops.check(self.state, self.steps + 1)
                if stop:
                    break
            self._last_action, self._hold_phase = action, phase + played
            if stop:
                break
        self.steps += 1
        for observer in self.observers:
            observer.on_step(self.context, self.state, self.view)

        reward = self.reward_function(previous, self.state, stop)
        self.total_reward += reward
        terminated = stop in self.terminating_stops
        truncated = stop is not None and not terminated
        if stop:
            self.done = True
            self._release_all()
            result = self.result(stop)
            for observer in self.observers:
                observer.on_episode_end(self.context, result)
        info = self._info(stop)
        if stop:
            # The context (with its running episode ID) only at the end: per-step info must be
            # identical for two episodes with the same seed and actions (Gymnasium checker).
            info["episode_context"] = self.context
        return self._observation(), reward, terminated, truncated, info

    def close(self) -> None:
        self.emulator.close()

    # --- prefix cache support (spec Phase 3, Section 7.5) ---------------------------------

    def snapshot(self) -> EnvSnapshot:
        buffer = io.BytesIO()
        self.emulator.pyboy.save_state(buffer)
        return EnvSnapshot(
            emulator=buffer.getvalue(),
            frame=self.frame,
            steps=self.steps,
            total_reward=self.total_reward,
            state=self.state,
            stops=copy.deepcopy(self.stops),
            reward=copy.deepcopy(self.reward_function),
            pressed=frozenset(self._pressed),
            observers=[o.snapshot() for o in self.observers],
        )

    def restore(self, snap: EnvSnapshot) -> None:
        """Continue the current episode (after reset) from a snapshot of another one."""
        assert self.context is not None
        self.emulator.pyboy.load_state(io.BytesIO(snap.emulator))
        self.frame, self.steps, self.total_reward = snap.frame, snap.steps, snap.total_reward
        self.state = snap.state
        self.stops = copy.deepcopy(snap.stops)
        self.reward_function = copy.deepcopy(snap.reward)
        # Press the snapshot's buttons on the emulator itself; only updating our own record
        # would make the next step think they are already held.
        self._release_all()
        self._hold(tuple(sorted(snap.pressed)))
        for observer, observer_snapshot in zip(self.observers, snap.observers, strict=True):
            if observer_snapshot is not None:
                observer.restore(observer_snapshot, self.context)

    # --- helpers ---------------------------------------------------------------------------

    def result(self, stop: str | None) -> EpisodeResult:
        return EpisodeResult(
            stop=stop,
            steps=self.steps,
            frames=self.frame,
            max_x=self.stops.max_x,
            max_x_frame=self.stops.max_x_frame,
            final_x=self.state.x,
            final_y=self.state.y,
            total_reward=self.total_reward,
        )

    def close_observers(self) -> list[tuple[type[Observer], Any]]:
        return [(type(o), o.close()) for o in self.observers]

    def _observation(self) -> Any:
        return self.observation_builder.build(self.state, self.view)

    def _info(self, stop: str | None) -> dict[str, Any]:
        return {"state": self.state, "stop": stop}

    def _random_delay(self) -> int:
        if self.config.start_delay_max <= 0:
            return 0
        return int(self.np_random.integers(0, self.config.start_delay_max + 1))

    def _hold(self, buttons: tuple[str, ...]) -> None:
        # Only send changes, so a held button stays held across steps (a held A is one jump).
        wanted = set(buttons)
        # Sorted: the order of presses in one frame changes the game, and set order changes
        # with the Python hash seed (PYTHONHASHSEED), so an unsorted loop is not reproducible.
        for button in sorted(self._pressed - wanted):
            self.emulator.pyboy.button_release(button)
        for button in sorted(wanted - self._pressed):
            self.emulator.pyboy.button_press(button)
        self._pressed = wanted

    def _release_all(self) -> None:
        self._hold(())


@dataclass(frozen=True)
class EnvSnapshot:
    emulator: bytes
    frame: int
    steps: int
    total_reward: float
    state: GameState
    stops: StopTracker
    reward: RewardFunction
    pressed: frozenset[str]
    observers: list[Any]


class PrefixCache:
    """Emulator snapshots at gene boundaries, keyed by the gene prefix (Section 7.5).

    Children of the same parent share most of their genes. With the cache a child starts
    from the parent's state at the longest shared prefix, instead of playing it again.
    The emulator is deterministic, so the result is identical (test T08).
    """

    def __init__(self, every: int = 25, capacity: int = 400) -> None:
        self.every = every
        self.capacity = capacity
        self.entries: OrderedDict[tuple, EnvSnapshot] = OrderedDict()
        self.hits = self.misses = 0
        self.frames_saved = 0

    def key(self, genes: Sequence[tuple[int, int]], count: int, save_state: str) -> tuple:
        return (save_state, tuple(genes[:count]))

    def longest(
        self, genes: Sequence[tuple[int, int]], save_state: str
    ) -> tuple[int, EnvSnapshot] | None:
        count = (len(genes) // self.every) * self.every
        while count > 0:
            snap = self.entries.get(self.key(genes, count, save_state))
            if snap is not None:
                self.entries.move_to_end(self.key(genes, count, save_state))
                self.hits += 1
                self.frames_saved += snap.frame
                return count, snap
            count -= self.every
        self.misses += 1
        return None

    def store(
        self, genes: Sequence[tuple[int, int]], count: int, save_state: str, snap: EnvSnapshot
    ) -> None:
        key = self.key(genes, count, save_state)
        if key in self.entries:
            return
        self.entries[key] = snap
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)


def run_sequence(
    env: DKLEnv,
    genes: Sequence[tuple[int, int]],
    context: EpisodeContext | None = None,
    tail_action: int = 0,
    cache: PrefixCache | None = None,
) -> EpisodeResult:
    """Run an open-loop action list: (action, hold_frames) genes.

    After the last gene the env keeps sending `tail_action`, so an episode always
    ends with a stop condition (S06 stops it if nothing happens). With a `cache`, the
    run starts from the longest cached gene prefix (Section 7.5).
    """
    options = {"context": context} if context else None
    env.reset(options=options)
    save_state = env.context.save_state if env.context else ""
    start = 0
    if cache is not None and env.config.start_delay_max == 0:
        found = cache.longest(genes, save_state)
        if found is not None:
            start, snap = found
            env.restore(snap)
    else:
        cache = None  # random start delays make prefixes differ
    stop: str | None = None
    for index in range(start, len(genes)):
        action, frames = genes[index]
        _, _, terminated, truncated, info = env.step_frames(action, frames)
        if terminated or truncated:
            return env.result(info["stop"])
        done_genes = index + 1
        if cache is not None and done_genes % cache.every == 0:
            cache.store(genes, done_genes, save_state, env.snapshot())
    while stop is None:
        _, _, _, _, info = env.step(tail_action)
        stop = info["stop"]
    return env.result(stop)


__all__ = ["DKLEnv", "run_sequence"]
