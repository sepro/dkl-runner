"""Movie configuration (spec Phase 4, Section 11). The renderer and the viewer share it."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PanelConfig(Strict):
    """A bonus room shown as a panel below the main map (spec Phase 5, Section 11.1)."""

    map_id: int
    entry: tuple[float, float]  # main-map world px of the entrance; the link line ends here


class DataConfig(Strict):
    data_root: Path | None = None  # default: $DKL_DATA or ./data
    experiment_id: str
    map_id: int = 0x01
    source: Literal["replays", "best"] = "replays"  # best = best/replays (one run per generation)
    panels: list[PanelConfig] = []  # empty: rows on other maps are left out (Phase 4)
    panel_gap: int = 64  # world px between the main map and the panels


# The two Jungle Jaunt bonus rooms (Phase 5 research, R03 and R04).
JUNGLE_JAUNT_PANELS = [
    PanelConfig(map_id=0x28, entry=(2036, 440)),  # hidden rope
    PanelConfig(map_id=0x33, entry=(3380, 400)),  # Rambi wall
]


class SelectionConfig(Strict):
    generations: list[int] | None = None  # explicit list
    generation_range: tuple[int, int] | None = None
    every_kth_generation: int | None = None
    best_k_per_generation: int | None = None
    stops: list[str] | None = None
    episode_ids: list[int] | None = None
    sample: int | None = None
    seed: int = 1
    only_new_records: bool = False  # best source: skip generations whose best did not improve
    record_min_gain: float = 0.0  # a new record must beat the previous one by this much


class MovieTypeConfig(Strict):
    type: Literal["simultaneous", "progression", "best_of_each"] = "simultaneous"
    seconds_per_group: float | None = None  # progression: cut each generation after this


class ColorConfig(Strict):
    # finish_seconds: level frames of the run / 60 (Go-Explore replays record them).
    attribute: Literal[
        "generation",
        "fitness",
        "max_x",
        "rank",
        "stop",
        "single",
        "bonus_mask",
        "finish_seconds",
        "progress",  # PPO races: share of the reference route's waypoints reached
    ] = "generation"
    colormap: str = "viridis"
    value_range: tuple[float, float] | None = None
    single_color: str = "#ff5252"
    opacity: float = Field(default=0.75, ge=0, le=1)
    # 1.0 = the game's own shades: the lightest is pure white (255, 170, 85, 0).
    background_brightness: float = Field(default=1.0, ge=0, le=1)
    background_palette: Literal["gray", "green"] = "gray"
    original_colors_for_target: bool = False


class Keyframe(Strict):
    time: float  # movie seconds
    mode: Literal["full", "fixed", "follow", "leader", "group"]
    zoom: float | None = None
    target: int | None = None  # run key (episode id) for follow
    center: tuple[float, float] | None = None  # for fixed


class CameraConfig(Strict):
    mode: Literal["full", "fixed", "follow", "leader", "group"] = "leader"
    zoom: float = 2.0  # output pixels per level pixel
    target: int | None = None
    center: tuple[float, float] | None = None
    wrap_rows: int = 1  # full mode: split the level into rows
    smoothing: float = 0.3  # seconds
    transition: float = 1.0  # seconds between keyframes
    on_target_death: Literal["hold_then_leader", "hold"] = "hold_then_leader"
    keyframes: list[Keyframe] = []
    others_opacity_when_following: float = 0.4


class OverlayConfig(Strict):
    legend: bool = True
    label: bool = True
    clock: bool = True
    alive_counter: bool = True
    trail_seconds: float = 0.0
    death_marker_seconds: float = 2.0
    finish_marker: bool = True
    target_info: bool = True
    title: str | None = None
    standings: bool = False  # race table: position, label and gap to the leader


class OutputConfig(Strict):
    width: int = 1280
    height: int = 720
    fps: int = 30
    speed: float = 1.0  # 1 = game speed
    file: Path = Path("movie.mp4")
    preset: str = "veryfast"
    crf: int = 23
    max_seconds: float | None = None


class MovieConfig(Strict):
    data: DataConfig
    selection: SelectionConfig = SelectionConfig()
    movie: MovieTypeConfig = MovieTypeConfig()
    color: ColorConfig = ColorConfig()
    camera: CameraConfig = CameraConfig()
    overlays: OverlayConfig = OverlayConfig()
    output: OutputConfig = OutputConfig()

    @classmethod
    def load(cls, path: Path) -> MovieConfig:
        return cls.model_validate(yaml.safe_load(path.read_text()))
