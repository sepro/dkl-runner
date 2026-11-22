"""Shared loop for the interactive tools: the game runs in a window while the
terminal accepts commands. A reader thread is needed because input() blocks and
the emulator must keep ticking (and the window must stay responsive) meanwhile.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from pathlib import Path

from dkl_core import paths
from dkl_core.emu import DKLEmulator

Handler = Callable[[DKLEmulator, list[str]], None]


def _read_lines(lines: queue.Queue[str]) -> None:
    while True:
        try:
            lines.put(input())
        except EOFError:
            lines.put("quit")
            return


def resolve_state(name: str) -> Path:
    path = Path(name)
    return path if path.exists() else paths.state_path(name)


def run(handlers: dict[str, Handler], help_text: str, state: str | None) -> None:
    with DKLEmulator(window="SDL2") as emulator:
        if state:
            emulator.load_state(resolve_state(state))
        print(help_text, flush=True)
        lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=_read_lines, args=(lines,), daemon=True).start()

        while emulator.tick():
            try:
                line = lines.get_nowait().strip()
            except queue.Empty:
                continue
            if not line:
                continue
            command, *args = line.split()
            if command in ("quit", "q"):
                break
            if command == "save" and args:
                emulator.save_state(paths.state_path(args[0]))
                print(f"saved {paths.state_path(args[0])}")
            elif command == "load" and args:
                emulator.load_state(resolve_state(args[0]))
                print(f"loaded {args[0]}")
            elif command in handlers:
                handlers[command](emulator, args)
            else:
                print(f"unknown command: {line}")
            print("> ", end="", flush=True)
