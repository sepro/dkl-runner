"""Tool T1: RAM watcher (Phase 1 spec, Section 7.1).

Opens the game in a window (use the noVNC desktop) and prints every readable
memory map variable in the terminal. Values that changed since the last print
are highlighted, and multi-byte values are shown in both byte orders until
their order is verified.

This is a first working version. Phase 1 can extend it (for example an
on-screen overlay or hotkeys to save event states).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dkl_core import paths
from dkl_core.emu import DKLEmulator

HIGHLIGHT = "\033[1;33m"
RESET = "\033[0m"
CLEAR = "\033[2J\033[H"


def format_value(emulator: DKLEmulator, name: str) -> str:
    variable = emulator.memory_map.variables[name]
    memory = emulator.pyboy.memory
    if variable.size == 1:
        value = emulator.memory_map.read(memory, name)
        label = variable.values.get(value, "")
        return f"0x{value:02X} {value:>3}  {label}"
    little = emulator.memory_map.read(memory, name, byte_order="little")
    big = emulator.memory_map.read(memory, name, byte_order="big")
    scaled = f" (/{variable.scale} = {little / variable.scale:.1f})" if variable.scale > 1 else ""
    if variable.byte_order == "unverified":
        return f"LE {little:>8}{scaled}   BE {big:>8}"
    value = big if variable.byte_order == "big" else little
    return f"{value:>8}{scaled}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Show memory map variables while you play.")
    parser.add_argument("--state", help="save state name in data/states/ or a path")
    parser.add_argument("--every", type=int, default=10, help="refresh every N frames")
    args = parser.parse_args()

    with DKLEmulator(window="SDL2") as emulator:
        if args.state:
            state = Path(args.state)
            emulator.load_state(state if state.exists() else paths.state_path(args.state))

        names = list(emulator.memory_map.readable())
        previous: dict[str, str] = {}
        frame = 0
        while emulator.tick():
            frame += 1
            if frame % args.every:
                continue
            lines = [f"{CLEAR}frame {frame}   (close the game window to stop)\n"]
            for name in names:
                text = format_value(emulator, name)
                changed = previous.get(name) not in (None, text)
                var_id = emulator.memory_map.variables[name].id
                row = f"{var_id:<5} {name:<24} {text}"
                lines.append(f"{HIGHLIGHT}{row}{RESET}" if changed else row)
                previous[name] = text
            print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
