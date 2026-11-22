"""Agent play framework (spec Phase 2, Section 14). Public interface."""

from dkl_core.env.actions import DEFAULT_ACTIONS, ActionSet
from dkl_core.env.config import EnvConfig, RunConfig
from dkl_core.env.dkl_env import DKLEnv, PrefixCache, run_sequence
from dkl_core.env.interfaces import MaxXProgress, ObservationBuilder, RamScalars, RewardFunction
from dkl_core.env.observer import (
    EmulatorView,
    EpisodeContext,
    EpisodeResult,
    Observer,
)
from dkl_core.env.pool import Job, WorkerPool
from dkl_core.env.state import GameState
from dkl_core.env.stop import StopConditions, detect_stop

__all__ = [
    "DEFAULT_ACTIONS",
    "ActionSet",
    "DKLEnv",
    "EmulatorView",
    "EnvConfig",
    "EpisodeContext",
    "EpisodeResult",
    "GameState",
    "Job",
    "MaxXProgress",
    "ObservationBuilder",
    "Observer",
    "PrefixCache",
    "RamScalars",
    "RewardFunction",
    "RunConfig",
    "StopConditions",
    "WorkerPool",
    "detect_stop",
    "run_sequence",
]
