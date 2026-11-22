"""BackgroundCapture observer (spec Phase 2, Sections 5 to 9).

Captures the level background during any run (human, agent or teleport sweep)
and merges it into one file set per map. Every run only adds tiles.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from dkl_core import paths
from dkl_core.capture.canvas import Canvas, stamp
from dkl_core.capture.reader import read_visible_tiles
from dkl_core.emu import rom_sha1
from dkl_core.env.observer import EmulatorView, EpisodeContext, Observer
from dkl_core.env.state import GameState
from dkl_core.env.stop import DYING, FINISHING_LEVEL

STABLE_MAP_FRAMES = 30  # rule F04
# Rule F06, measured in Phase 2: when the camera moves more than 2 px in a frame, the game
# has not streamed all new tiles yet (the capture then disagrees with the level data).
MAX_CAMERA_STEP = 2


class BackgroundCapture(Observer):
    def __init__(
        self,
        capture_every: int = 1,
        run_id: str = "",
        mode: str = "A",
        output_root: Path | None = None,
        save_every_seconds: float | None = None,
        edge_margin: int = 0,
    ) -> None:
        self.capture_every = capture_every
        self.run_id = run_id or stamp()
        self.mode = mode
        self.output_root = output_root
        self.save_every_seconds = save_every_seconds
        self.edge_margin = edge_margin
        self.rom_sha1 = rom_sha1(paths.rom_path())
        self.canvases: dict[int, Canvas] = {}
        self.counters = {"captures": 0, "new_tiles": 0, "camera_mismatch": 0, "unstable": 0}
        self._map_id: int | None = None
        self._map_frames = 0
        self._prev_camera: tuple[int, int] | None = None
        self._last_key: tuple | None = None
        self._last_save = time.monotonic()
        self._frames = 0
        self.skip_camera_check_once = False

    # --- folders ---------------------------------------------------------------------------

    def folder(self, map_id: int) -> Path:
        if self.output_root is not None:
            return self.output_root / f"map_{map_id:02x}"
        return paths.backgrounds_dir(map_id)

    def canvas(self, map_id: int) -> Canvas:
        if map_id not in self.canvases:
            folder = self.folder(map_id)
            if (folder / "meta.json").exists():  # rule W01
                canvas = Canvas.load(folder)
                if canvas.rom_sha1 != self.rom_sha1:
                    raise RuntimeError(f"{folder} was made with a different ROM")
                canvas.new_since_save = 0
            else:
                canvas = Canvas(map_id=map_id, rom_sha1=self.rom_sha1)
            self.canvases[map_id] = canvas
        return self.canvases[map_id]

    # --- observer hooks --------------------------------------------------------------------

    def on_episode_start(self, context: EpisodeContext, state: GameState) -> None:
        self._map_id = None
        self._prev_camera = None
        self._last_key = None

    def on_frame(self, context: EpisodeContext, state: GameState, view: EmulatorView) -> None:
        self.observe(state, view)

    def observe(self, state: GameState, view: EmulatorView) -> int:
        """Track stability every frame; capture every `capture_every` frames. Returns new tiles."""
        self._frames += 1
        camera = (state.camera_x, state.camera_y)
        jumped = self._prev_camera is not None and (
            abs(camera[0] - self._prev_camera[0]) > MAX_CAMERA_STEP
            or abs(camera[1] - self._prev_camera[1]) > MAX_CAMERA_STEP
        )
        self._prev_camera = camera
        if state.map_id != self._map_id:
            self._map_id, self._map_frames = state.map_id, 0
        else:
            self._map_frames += 1

        if self._frames % self.capture_every:
            return 0
        if (
            self._map_frames < STABLE_MAP_FRAMES
            or state.player_state in (DYING, FINISHING_LEVEL)
            or (jumped and not self.skip_camera_check_once)
        ):
            self.counters["unstable"] += 1
            return 0
        self.skip_camera_check_once = False

        visible = read_visible_tiles(view, self.edge_margin)
        if isinstance(visible, str):
            if visible == "camera_mismatch":
                self.counters["camera_mismatch"] += 1
            return 0
        canvas = self.canvas(state.map_id)
        if canvas.bgp is None:
            canvas.bgp = visible.bgp
        elif visible.bgp != canvas.bgp:  # a fade is running (rule F03)
            self.counters["unstable"] += 1
            return 0
        key = (state.map_id, visible.tx0, visible.ty0, visible.block.tobytes())
        if key == self._last_key:
            return 0
        self._last_key = key
        added = canvas.add_block(visible.tx0, visible.ty0, visible.block, self.run_id, state.frame)
        self.counters["captures"] += 1
        self.counters["new_tiles"] += added
        self._maybe_autosave()
        return added

    def _maybe_autosave(self) -> None:
        if self.save_every_seconds is None:
            return
        if time.monotonic() - self._last_save >= self.save_every_seconds:
            self.save()

    # --- persistence -----------------------------------------------------------------------

    def _record_run(self) -> None:
        for canvas in self.canvases.values():
            entry = {
                "run_id": self.run_id,
                "mode": self.mode,
                "date": stamp(),
                "frames": self._frames,
                "new_tiles": canvas.new_since_save,
            }
            canvas.runs = [r for r in canvas.runs if r.get("run_id") != self.run_id] + [entry]

    def save(self) -> None:
        """Write every changed map (single-process modes H and T)."""
        self._record_run()
        for map_id, canvas in self.canvases.items():
            canvas.save(self.folder(map_id))
        self._last_save = time.monotonic()

    def close(self) -> Any:
        self._record_run()
        return {"canvases": self.canvases, "roots": {m: self.folder(m) for m in self.canvases}}

    @classmethod
    def merge(cls, parts: list[Any]) -> None:
        """Merge the canvases of all workers per map, then save once per map (rule W05)."""
        by_map: dict[int, Canvas] = {}
        folders: dict[int, Path] = {}
        for part in parts:
            for map_id, canvas in part["canvases"].items():
                folders[map_id] = part["roots"][map_id]
                if map_id in by_map:
                    by_map[map_id].merge(canvas)
                else:
                    by_map[map_id] = canvas
        for map_id, canvas in by_map.items():
            canvas.save(folders[map_id])
