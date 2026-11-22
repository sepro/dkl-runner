"""ReplayRecorder and EpisodeLog observers.

ReplayRecorder replaces the Phase 2 trajectory logger and is the Phase 3 replay
recorder (setup.md, Section 5): one row every `record_every` emulator frames plus
the stop frame. Phase 2 runs with capture_sprites = False; the sprite columns are
then null. Phase 3 adds the sprite capture.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from dkl_core import paths
from dkl_core.capture.sprites import SpriteCache, read_player_sprite
from dkl_core.env.observer import EmulatorView, EpisodeContext, EpisodeResult, Observer
from dkl_core.env.state import GameState

REPLAY_SCHEMA = {
    "experiment_id": pl.Utf8,
    "episode_id": pl.Int64,
    "worker_id": pl.Int32,
    "generation": pl.Int32,
    "individual_id": pl.Int64,
    "checkpoint": pl.Int64,
    "frame": pl.Int32,
    "map_id": pl.Int32,
    "x": pl.Int32,
    "y": pl.Int32,
    "x_raw": pl.Int32,
    "y_raw": pl.Int32,
    "camera_x": pl.Int32,
    "camera_y": pl.Int32,
    "kong": pl.Int8,
    "player_state": pl.Int16,
    "direction": pl.Int8,
    "sprite_id": pl.Int64,
    "sprite_dx": pl.Int16,
    "sprite_dy": pl.Int16,
    "stop": pl.Utf8,
}


def _write_atomic(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    frame.write_parquet(tmp)
    tmp.replace(path)


class ReplayRecorder(Observer):
    """Writes replays/<group>_wXX.parquet. The group is the generation (GA), the checkpoint
    (PPO) or "all". A group is written when the next one starts and at close, so training
    can read finished generations while it runs."""

    def __init__(
        self,
        output_dir: Path,
        record_every: int = 4,
        capture_sprites: bool = False,
        worker_id: int = 0,
        sprite_folder: Path | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.record_every = record_every
        self.worker_id = worker_id
        self.capture_sprites = capture_sprites
        self.sprites = (
            SpriteCache(sprite_folder or paths.sprites_dir()) if capture_sprites else None
        )
        self.rows: list[dict[str, Any]] = []
        self._last: GameState | None = None
        self._last_view: EmulatorView | None = None
        self._context: EpisodeContext | None = None
        self._group: str | None = None
        self._episode_start = 0

    @staticmethod
    def group_of(context: EpisodeContext) -> str:
        if context.generation is not None:
            return f"gen_{context.generation:04d}"
        if context.checkpoint is not None:
            return f"ckpt_{context.checkpoint:09d}"
        return "all"

    def _row(
        self,
        context: EpisodeContext,
        state: GameState,
        stop: str | None,
        view: EmulatorView | None = None,
    ) -> dict:
        sprite_fields: dict[str, Any] = {
            "direction": None,
            "sprite_id": None,
            "sprite_dx": None,
            "sprite_dy": None,
        }
        if self.sprites is not None and view is not None:
            sprite = read_player_sprite(view, (state.x - state.camera_x, state.y - state.camera_y))
            if sprite is not None:
                key = self.sprites.add(sprite, state.kong, state.player_state)
                sprite_fields = {
                    "direction": int(sprite.flipped),
                    "sprite_id": key,
                    # Offset of the image's top-left corner from the player position (world px).
                    "sprite_dx": sprite.screen_x + state.camera_x - int(state.x),
                    "sprite_dy": sprite.screen_y + state.camera_y - int(state.y),
                }
        return {
            "experiment_id": context.experiment_id,
            "episode_id": context.episode_id,
            "worker_id": context.worker_id,
            "generation": context.generation,
            "individual_id": context.individual_id,
            "checkpoint": context.checkpoint,
            "frame": state.frame,
            "map_id": state.map_id,
            "x": int(state.x),
            "y": int(state.y),
            "x_raw": state.x_raw,
            "y_raw": state.y_raw,
            "camera_x": state.camera_x,
            "camera_y": state.camera_y,
            "kong": state.kong,
            "player_state": state.player_state,
            "stop": stop,
        } | sprite_fields

    CONTEXT_FIELDS = (
        "experiment_id",
        "episode_id",
        "worker_id",
        "generation",
        "individual_id",
        "checkpoint",
    )

    def snapshot(self) -> Any:
        return (list(self.rows[self._episode_start :]), self._last, self._last_view)

    def restore(self, snapshot: Any, context: EpisodeContext) -> None:
        # The shared prefix was recorded for another genome: copy its rows and give them the
        # IDs of this run, so every run still has its complete replay (Section 7.5, step 4).
        rows, self._last, self._last_view = snapshot
        labels = {field: getattr(context, field) for field in self.CONTEXT_FIELDS}
        self.rows[self._episode_start :] = [row | labels for row in rows]

    def on_episode_start(self, context: EpisodeContext, state: GameState) -> None:
        group = self.group_of(context)
        if self._group is not None and group != self._group:
            self.flush()
        self._group = group
        self._context = context
        self._episode_start = len(self.rows)
        # The first frame has no view yet (the hook gets none); its sprite stays empty.
        self.rows.append(self._row(context, state, None))
        self._last = state

    def on_frame(self, context: EpisodeContext, state: GameState, view: EmulatorView) -> None:
        self._last = state
        self._last_view = view
        if state.frame % self.record_every == 0:
            self.rows.append(self._row(context, state, None, view))

    def on_episode_end(self, context: EpisodeContext, result: EpisodeResult) -> None:
        assert self._last is not None
        if self.rows and self.rows[-1]["frame"] == self._last.frame:
            self.rows[-1]["stop"] = result.stop
        else:
            self.rows.append(self._row(context, self._last, result.stop, self._last_view))

    def path(self, group: str | None = None) -> Path:
        name = f"{group or self._group or 'all'}_w{self.worker_id:02d}.parquet"
        return self.output_dir / "replays" / name

    def flush(self) -> Path | None:
        if self.sprites is not None and self.sprites.images:
            self.sprites.save()
        if not self.rows:
            return None
        frame = pl.DataFrame(self.rows, schema=REPLAY_SCHEMA)
        path = self.path()
        if path.exists():  # several sessions in one run folder: append
            frame = pl.concat([pl.read_parquet(path), frame])
        _write_atomic(frame, path)
        self.rows = []
        self._episode_start = 0
        return path

    def close(self) -> Any:
        return self.flush()


class EpisodeLog(Observer):
    """Episode results (spec Phase 2, Section 14.6). Merge writes episodes.parquet."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.rows: list[dict[str, Any]] = []

    def on_episode_end(self, context: EpisodeContext, result: EpisodeResult) -> None:
        self.rows.append(context.as_dict() | result.as_dict())

    def close(self) -> Any:
        return (self.output_dir, self.rows)

    @classmethod
    def merge(cls, parts: list[Any]) -> None:
        parts = [p for p in parts if p and p[1]]
        if not parts:
            return
        output_dir = parts[0][0]
        rows = [row for _, part_rows in parts for row in part_rows]
        frame = pl.DataFrame(rows, infer_schema_length=None).sort("episode_id")
        path = output_dir / "episodes.parquet"
        if path.exists():
            frame = pl.concat([pl.read_parquet(path), frame], how="diagonal_relaxed")
        _write_atomic(frame, path)
