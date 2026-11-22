"""Run folders (spec Phase 2, Section 14.8; rule A06)."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from dkl_core import paths
from dkl_core.emu import rom_sha1


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def start_run(config: BaseModel) -> Path:
    """Create runs/<experiment_id>/ with config.yaml and run.json."""
    experiment_id = str(config.experiment_id)  # type: ignore[attr-defined]
    folder = paths.run_dir(experiment_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config.model_dump(), sort_keys=False))
    info = {
        "experiment_id": experiment_id,
        "rom_sha1": rom_sha1(paths.rom_path()),
        "git_commit": git_commit(),
        "start": datetime.now(UTC).isoformat(timespec="seconds"),
        "end": None,
    }
    previous = folder / "run.json"
    if previous.exists():  # a resumed run keeps its first start time
        info["start"] = json.loads(previous.read_text()).get("start", info["start"])
    previous.write_text(json.dumps(info, indent=1))
    return folder


def finish_run(folder: Path) -> None:
    info = json.loads((folder / "run.json").read_text())
    info["end"] = datetime.now(UTC).isoformat(timespec="seconds")
    (folder / "run.json").write_text(json.dumps(info, indent=1))
