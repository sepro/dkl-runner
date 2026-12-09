"""Mode H: play in a window and capture the background (spec Phase 2, Section 10.1).

Usage: uv run dkl-play [--state jj_start_dk]
Open the noVNC desktop (port 6080) to see the game. Keys (PyBoy): arrows, A = a, B = s, start =
Enter. Do not press z or x: they save and load a state. To record a run, use dkl-record.
"""

from __future__ import annotations

import argparse

from dkl_core import paths
from dkl_core.emu import DKLEmulator
from dkl_core.env.observer import EmulatorView
from dkl_core.env.state import GameState
from dkl_core.observers import BackgroundCapture


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--state", help="save state to start from (default: power on)")
    args = parser.parse_args()

    capture = BackgroundCapture(capture_every=1, mode="H", save_every_seconds=30)
    with DKLEmulator(window="SDL2") as emulator:
        if args.state:
            emulator.load_state(paths.state_path(args.state))
        view = EmulatorView(emulator.pyboy, emulator.memory_map)
        frame = 0
        while emulator.tick():
            frame += 1
            state = GameState.read(emulator.memory_map, emulator.pyboy.memory, frame)
            capture.observe(state, view)
            if frame % 60 == 0:
                canvas = capture.canvases.get(state.map_id)
                ratio = canvas.coverage_ratio() if canvas else None
                coverage = f"{ratio:.1%}" if ratio is not None else "n/a"
                emulator.pyboy.window_title = (
                    f"map 0x{state.map_id:02x}  new tiles {capture.counters['new_tiles']}  "
                    f"coverage {coverage}"
                )
    capture.save()
    print("saved:", {f"0x{m:02x}": int(c.covered.sum()) for m, c in capture.canvases.items()})


if __name__ == "__main__":
    main()
