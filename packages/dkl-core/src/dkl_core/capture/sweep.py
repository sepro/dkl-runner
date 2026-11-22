"""Mode T: teleport sweep (spec Phase 2, Section 10.3).

Moves the Kong through the whole level with RAM writes and captures the
background on the way. Findings from Phase 1 and 2 that shape the procedure:

- A large teleport makes the camera jump and leaves stale tiles behind, so the
  Kong glides 2 px per frame (measured: 4 px per frame already gives ~2% wrong pixels).
- The camera has vertical limits that change along the level. Below the lowest
  camera position the Kong dies like in a pit, so each column goes down only
  until the camera stops following, and up until it stops again.
- Enemy hits are cancelled (state 0x25 -> 0x28). A death still happens in a pit:
  then the sweep loads the last checkpoint and continues at the next column.

Usage: uv run dkl-sweep [--map-state jj_start_dk] [--x-start 40] [--x-end 4000]
"""

from __future__ import annotations

import argparse
import io
from dataclasses import dataclass
from pathlib import Path

from dkl_core import paths
from dkl_core.emu import DKLEmulator
from dkl_core.env.observer import EmulatorView
from dkl_core.env.state import GameState
from dkl_core.observers import BackgroundCapture
from dkl_core.tools.explore import cancel_enemy_hit, teleport

SCREEN_W = 160


@dataclass
class SweepSettings:
    x_start: float = 40
    x_end: float = 4000
    column_step: float = 128  # less than the 160 px screen width, so columns overlap
    speed: float = 2  # px per frame. Measured: 2 gives a perfect capture, 4 leaves stale tiles
    top_margin: float = 24  # stop going up when the Kong is this close to the screen top
    bottom_margin: float = 112  # and going down when it is this far below the camera top
    settle_frames: int = 12


class Sweeper:
    def __init__(self, emulator: DKLEmulator, capture: BackgroundCapture) -> None:
        self.emulator = emulator
        self.capture = capture
        self.view = EmulatorView(emulator.pyboy, emulator.memory_map)
        self.frame = 0
        self.x = emulator.read("player_x") / 256
        self.y = emulator.read("player_y") / 256
        self.deaths = 0
        self.map_id = emulator.read("location")
        self.lives = emulator.read("lives")
        self.checkpoint = self._snapshot()

    def _snapshot(self) -> bytes:
        buffer = io.BytesIO()
        self.emulator.pyboy.save_state(buffer)
        return buffer.getvalue()

    def _restore(self) -> None:
        self.emulator.pyboy.load_state(io.BytesIO(self.checkpoint))

    def _frame(self) -> GameState:
        teleport(self.emulator, self.x, self.y)
        self.emulator.tick(1, render=False)
        cancel_enemy_hit(self.emulator)
        self.frame += 1
        state = GameState.read(self.emulator.memory_map, self.emulator.pyboy.memory, self.frame)
        if state.map_id != self.map_id or state.lives < self.lives:
            # A death, or a fall into a bonus room: both leave the map being swept.
            raise RuntimeError("left the map")
        self.capture.observe(state, self.view)
        return state

    def glide_to(self, x: float, y: float, speed: float) -> GameState:
        dx, dy = x - self.x, y - self.y
        steps = max(1, int(max(abs(dx), abs(dy)) / speed))
        x0, y0 = self.x, self.y
        state = self._frame()
        for i in range(1, steps + 1):
            self.x, self.y = x0 + dx * i / steps, y0 + dy * i / steps
            state = self._frame()
        return state

    def vertical(self, direction: int, s: SweepSettings) -> None:
        """Glide up (-1) or down (+1) until the camera stops following."""
        still = 0
        last_camera = self.emulator.read("camera_y")
        while still < s.settle_frames:
            target = self.y + direction * s.speed
            state = self.glide_to(self.x, max(8.0, target), s.speed)
            screen_y = state.y - state.camera_y
            at_limit = state.camera_y == last_camera
            last_camera = state.camera_y
            if (
                direction > 0
                and at_limit
                and screen_y > s.bottom_margin
                or direction < 0
                and at_limit
                and (screen_y < s.top_margin or self.y <= 8)
            ):
                still += 1
            else:
                still = 0

    def run(self, s: SweepSettings) -> None:
        x = s.x_start
        direction = -1  # start by going up from the ground
        while x <= s.x_end:
            try:
                self.glide_to(x, self.y, s.speed)
                self.vertical(direction, s)
                self.checkpoint = self._snapshot()
            except RuntimeError:
                self.deaths += 1
                self._restore()
                self.x = self.emulator.read("player_x") / 256
                self.y = self.emulator.read("player_y") / 256
            direction = -direction
            x += s.column_step
            print(
                f"x={x:6.0f}  new tiles={self.capture.counters['new_tiles']:6d}  "
                f"deaths={self.deaths}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--state", default="jj_start_dk", help="save state inside the map")
    parser.add_argument("--x-start", type=float, default=40)
    parser.add_argument("--x-end", type=float, default=4000)
    parser.add_argument("--output", type=Path, help="background root (default data/backgrounds)")
    args = parser.parse_args()

    capture = BackgroundCapture(
        capture_every=1, mode="T", run_id=f"sweep-{args.state}", output_root=args.output
    )
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(paths.state_path(args.state))
        emulator.tick(40, render=False)  # let the map settle (rule F04)
        sweeper = Sweeper(emulator, capture)
        sweeper.run(SweepSettings(x_start=args.x_start, x_end=args.x_end))
    capture.save()
    for map_id, canvas in capture.canvases.items():
        print(
            f"map 0x{map_id:02x}: {int(canvas.covered.sum())} tiles, "
            f"{int((canvas.conflicts > 0).sum())} with conflicts -> {capture.folder(map_id)}"
        )
    print("counters:", capture.counters)


if __name__ == "__main__":
    main()
