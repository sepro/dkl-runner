"""All data locations in one place (setup.md, rule DA02).

Code asks this module for a path instead of writing "data/..." itself,
so moving the data folder later is a single environment variable change.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path


def data_dir() -> Path:
    # The dev container sets DKL_DATA. The fallback keeps scripts usable from the repo root.
    return Path(os.environ.get("DKL_DATA", Path.cwd() / "data")).resolve()


def rom_path() -> Path:
    return data_dir() / "rom" / "dkl.gb"


def states_dir() -> Path:
    return data_dir() / "states"


def state_path(name: str) -> Path:
    filename = name if name.endswith(".state") else f"{name}.state"
    return states_dir() / filename


def backgrounds_dir(map_id: int) -> Path:
    return data_dir() / "backgrounds" / f"map_{map_id:02x}"


def sprites_dir() -> Path:
    return data_dir() / "sprites"


def run_dir(experiment_id: str) -> Path:
    return data_dir() / "runs" / experiment_id


def recordings_dir() -> Path:
    """Human play with every input (dkl-record)."""
    return data_dir() / "recordings"


def movies_dir() -> Path:
    return data_dir() / "movies"


def dated(name: str, day: date | None = None) -> str:
    """`name` with the prefix YYYYMMDD_ (today by default), for movie folders and files."""
    return f"{(day or date.today()):%Y%m%d}_{name}"
