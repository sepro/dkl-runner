"""Play the game and record every input, so that the run can be replayed exactly.

Usage (in the noVNC desktop, port 6080):
  uv run dkl-record --state l4_world_map_ready --name world1
  uv run dkl-record --check world1          # replay the recording, compare with the live game

Keys:
  arrows  move            X  jump (A)       Z  run, roll, grab (B)
  Enter   start           Backspace  select
  S       save the start of a level: press it when the Kong stands still at the start
  F5      checkpoint      F7  back to the checkpoint (the part after it is thrown away)
  Tab     fast forward while held           Esc  stop and save

Writes data/recordings/<name>/:
  part_NN.npz     save state at the start of the part, buttons per frame, final RAM hash
  starts.json     the level starts saved with S
and data/states/<name>_map_XX.state for each S (XX = map number).

A part starts at the beginning and after every F7. The emulator gets its inputs in the same way
as in training (changes only, sorted), and a load releases all buttons. So a part replays to the
same game, and --check proves it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dkl_core import paths
from dkl_core.emu import DKLEmulator

BUTTONS = ("a", "b", "down", "left", "right", "select", "start", "up")  # bit i = BUTTONS[i]
FRAME_SECONDS = 1 / 59.7275
SCALE = 4


def ram_hash(emulator: DKLEmulator) -> str:
    memory = emulator.pyboy.memory
    return hashlib.sha1(bytes(memory[0xC000:0xE000]) + bytes(memory[0xFF80:0xFFFF])).hexdigest()


@dataclass
class Part:
    state: bytes
    buttons: list[int] = field(default_factory=list)  # bit mask per frame
    end_hash: str = ""


class Recorder:
    """The recording without a window: one `frame` call per emulator frame."""

    def __init__(self, emulator: DKLEmulator, name: str) -> None:
        self.emulator = emulator
        self.name = name
        self.pressed: set[str] = set()
        self.starts: list[dict[str, int | str]] = []
        self.parts = [Part(self._snapshot())]
        self._load(self.parts[0].state)
        self.checkpoint: bytes | None = None
        self.checkpoint_at = (0, 0)  # part, frames

    def frame(self, buttons: set[str]) -> None:
        self._hold(buttons)
        self.emulator.tick(1)
        mask = sum(1 << i for i, button in enumerate(BUTTONS) if button in buttons)
        self.parts[-1].buttons.append(mask)

    def set_checkpoint(self) -> None:
        self.checkpoint = self._snapshot()
        part = self.parts[-1]
        part.end_hash = ram_hash(self.emulator)
        self.checkpoint_at = (len(self.parts) - 1, len(part.buttons))

    def back_to_checkpoint(self) -> bool:
        if self.checkpoint is None:
            return False
        part, frames = self.checkpoint_at
        if part < len(self.parts) - 1:
            del self.parts[part + 1 :]
        else:
            del self.parts[part].buttons[frames:]
        self.parts.append(Part(self.checkpoint))
        self._load(self.checkpoint)
        return True

    def save_level_start(self) -> Path:
        map_id = self.emulator.read("location")
        path = paths.state_path(f"{self.name}_map_{map_id:02x}")
        self.emulator.save_state(path)
        part = self.parts[-1]
        self.starts.append(
            {
                "state": path.stem,
                "map_id": map_id,
                "part": len(self.parts) - 1,
                "frame": len(part.buttons),
            }
        )
        return path

    def save(self) -> Path:
        folder = paths.recordings_dir() / self.name
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("part_*.npz"):
            old.unlink()
        self.parts[-1].end_hash = ram_hash(self.emulator)
        for i, part in enumerate(self.parts):
            np.savez_compressed(
                folder / f"part_{i:02d}.npz",
                state=np.frombuffer(part.state, np.uint8),
                buttons=np.asarray(part.buttons, np.uint8),
                end_hash=part.end_hash,
            )
        (folder / "starts.json").write_text(json.dumps(self.starts, indent=1))
        return folder

    def _snapshot(self) -> bytes:
        buffer = io.BytesIO()
        self.emulator.pyboy.save_state(buffer)
        return buffer.getvalue()

    def _load(self, state: bytes) -> None:
        load_released(self.emulator, state)
        self.pressed = set()

    def _hold(self, wanted: set[str]) -> None:
        apply_buttons(self.emulator, self.pressed, wanted)
        self.pressed = set(wanted)


def load_released(emulator: DKLEmulator, state: bytes) -> None:
    emulator.pyboy.load_state(io.BytesIO(state))
    for button in BUTTONS:  # a save state keeps the buttons that were held
        emulator.pyboy.button_release(button)


def apply_buttons(emulator: DKLEmulator, pressed: set[str], wanted: set[str]) -> None:
    for button in sorted(pressed - wanted):
        emulator.pyboy.button_release(button)
    for button in sorted(wanted - pressed):
        emulator.pyboy.button_press(button)


def check(name: str) -> bool:
    """Replays every part and compares the RAM at its end with the live game."""
    files = sorted((paths.recordings_dir() / name).glob("part_*.npz"))
    if not files:
        raise SystemExit(f"no recording {name} in {paths.recordings_dir()}")
    same = True
    with DKLEmulator(window="null") as emulator:
        for file in files:
            part = np.load(file)
            load_released(emulator, part["state"].tobytes())
            pressed: set[str] = set()
            for mask in part["buttons"]:
                wanted = {b for i, b in enumerate(BUTTONS) if mask >> i & 1}
                apply_buttons(emulator, pressed, wanted)
                pressed = wanted
                emulator.tick(1, render=False)
            ok = ram_hash(emulator) == str(part["end_hash"])
            same &= ok
            seconds = len(part["buttons"]) * FRAME_SECONDS
            print(f"{file.name}: {seconds:.1f} s, {'same game' if ok else 'DIFFERENT GAME'}")
    return same


def play(name: str, state: str | None) -> None:
    import ctypes

    import sdl2

    keys = {
        sdl2.SDLK_UP: "up",
        sdl2.SDLK_DOWN: "down",
        sdl2.SDLK_LEFT: "left",
        sdl2.SDLK_RIGHT: "right",
        sdl2.SDLK_x: "a",
        sdl2.SDLK_z: "b",
        sdl2.SDLK_RETURN: "start",
        sdl2.SDLK_BACKSPACE: "select",
    }
    with DKLEmulator(window="null") as emulator:
        if state:
            emulator.load_state(paths.state_path(state))
        recorder = Recorder(emulator, name)
        if sdl2.SDL_Init(sdl2.SDL_INIT_VIDEO) != 0:
            raise SystemExit("no display: start this in a terminal of the dev container (noVNC)")
        centre = sdl2.SDL_WINDOWPOS_CENTERED
        window = sdl2.SDL_CreateWindow(
            b"DKL recorder", centre, centre, 160 * SCALE, 144 * SCALE, sdl2.SDL_WINDOW_SHOWN
        )
        renderer = sdl2.SDL_CreateRenderer(window, -1, 0)
        texture = sdl2.SDL_CreateTexture(
            renderer, sdl2.SDL_PIXELFORMAT_ABGR8888, sdl2.SDL_TEXTUREACCESS_STREAMING, 160, 144
        )
        held: set[str] = set()
        fast, running = False, True
        event = sdl2.SDL_Event()
        due = time.perf_counter()

        def note(text: str) -> None:
            sdl2.SDL_SetWindowTitle(window, f"DKL recorder: {text}".encode())
            print(text, flush=True)

        note("recording (S: level start, F5: checkpoint, F7: back, Esc: stop and save)")
        while running:
            while sdl2.SDL_PollEvent(ctypes.byref(event)):
                if event.type == sdl2.SDL_QUIT:
                    running = False
                elif event.type in (sdl2.SDL_KEYDOWN, sdl2.SDL_KEYUP):
                    key, down = event.key.keysym.sym, event.type == sdl2.SDL_KEYDOWN
                    if key in keys:
                        (held.add if down else held.discard)(keys[key])
                    elif key == sdl2.SDLK_TAB:
                        fast = down
                    elif down and not event.key.repeat:
                        if key == sdl2.SDLK_ESCAPE:
                            running = False
                        elif key == sdl2.SDLK_s:
                            note(f"level start saved: {recorder.save_level_start().name}")
                        elif key == sdl2.SDLK_F5:
                            recorder.set_checkpoint()
                            note("checkpoint")
                        elif key == sdl2.SDLK_F7:
                            back = recorder.back_to_checkpoint()
                            note("back to the checkpoint" if back else "no checkpoint yet (F5)")
            recorder.frame(held)
            pixels = np.ascontiguousarray(emulator.pyboy.screen.ndarray)
            sdl2.SDL_UpdateTexture(texture, None, pixels.ctypes.data_as(ctypes.c_void_p), 160 * 4)
            sdl2.SDL_RenderCopy(renderer, texture, None, None)
            sdl2.SDL_RenderPresent(renderer)
            due = max(due + (0 if fast else FRAME_SECONDS), time.perf_counter() - 0.1)
            time.sleep(max(0.0, due - time.perf_counter()))
        folder = recorder.save()
        sdl2.SDL_DestroyWindow(window)
        sdl2.SDL_Quit()
    print(f"saved {folder} ({len(recorder.parts)} parts, {len(recorder.starts)} level starts)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--name", help="name of the recording")
    parser.add_argument("--state", help="save state to start from (default: power on)")
    parser.add_argument("--check", metavar="NAME", help="replay a recording and compare")
    args = parser.parse_args()
    if args.check:
        raise SystemExit(0 if check(args.check) else 1)
    if not args.name:
        parser.error("--name is needed (for example --name level5)")
    if (paths.recordings_dir() / args.name).exists():
        parser.error(f"there is already a recording {args.name}; pick another name")
    play(args.name, args.state)
    check(args.name)


if __name__ == "__main__":
    main()
