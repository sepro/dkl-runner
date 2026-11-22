"""Configuration models for the environment and runs (setup.md, Section 4)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field

from dkl_core.config import StrictModel


class EnvConfig(StrictModel):
    save_state: str = "jj_start_dk"
    frame_skip: int = Field(default=4, ge=1)
    no_progress_frames: int = 300  # S06: 5 seconds without a new maximum X
    max_steps: int = 5000
    stop_conditions: list[str] = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08"]
    start_delay_max: int = 0  # random no-op frames at reset (Phase 3, Track B)


class RecorderConfig(StrictModel):
    enabled: bool = True
    record_every: int = Field(default=4, ge=1)
    capture_sprites: bool = False


class CaptureConfig(StrictModel):
    enabled: bool = False
    capture_every: int = Field(default=4, ge=1)
    save_every_seconds: float = 30.0


class ParallelConfig(StrictModel):
    # Defaults for the Ryzen 7 3700X (16 threads): leave 2 for the system.
    workers: int = Field(default=14, ge=1)
    ppo_n_envs_cpu: int = 12
    ppo_n_envs_gpu: int = 14
    torch_threads_per_worker: int = 1


class RunConfig(StrictModel):
    experiment_id: str
    env: EnvConfig = EnvConfig()
    parallel: ParallelConfig = ParallelConfig()
    recorder: RecorderConfig = RecorderConfig()
    capture: CaptureConfig = CaptureConfig()

    @classmethod
    def load(cls, path: Path, overrides: list[str] | None = None) -> RunConfig:
        """Load YAML and apply --set style overrides ("env.frame_skip=2")."""
        data = yaml.safe_load(path.read_text()) or {}
        for override in overrides or []:
            key, _, raw = override.partition("=")
            target = data
            *parents, leaf = key.split(".")
            for part in parents:
                target = target.setdefault(part, {})
            target[leaf] = yaml.safe_load(raw)
        return cls.model_validate(data)
