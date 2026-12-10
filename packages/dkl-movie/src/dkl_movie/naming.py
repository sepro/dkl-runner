"""Movie names start with the day they are made: data/movies/YYYYMMDD_<name>/YYYYMMDD_<file>.mp4.

The date prefix sorts the movie folder by age and keeps a new movie of the same run from
overwriting an older one made on another day.
"""

from __future__ import annotations

from datetime import date


def dated(name: str, day: date | None = None) -> str:
    """`name` with the prefix YYYYMMDD_ (today by default)."""
    return f"{(day or date.today()):%Y%m%d}_{name}"
