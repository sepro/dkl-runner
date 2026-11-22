"""Tool T2: memory scanner (Phase 1 spec, Section 7.2).

Play in the window, type filter commands in the terminal after each action:

    new                 start a new scan (all WRAM bytes are candidates)
    inc | dec | same | changed
    eq <value>          keep bytes equal to a value (0x.. allowed)
    list                show candidates (when few remain)
    save <name> / load <name>   save states in data/states/
    quit
"""

from __future__ import annotations

import argparse

from dkl_core.emu import DKLEmulator
from dkl_core.tools import interactive
from dkl_core.tools.ramsearch import Scan, snapshot

ALIASES = {"inc": "increased", "dec": "decreased", "same": "unchanged", "changed": "changed"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--state", help="save state to load first")
    args = parser.parse_args()
    scan = Scan()

    def new(emulator: DKLEmulator, _args: list[str]) -> None:
        print(f"{scan.begin(snapshot(emulator.pyboy.memory))} candidates")

    def make_filter(rule: str) -> interactive.Handler:
        def handler(emulator: DKLEmulator, _args: list[str]) -> None:
            if not scan.candidates:
                print("run 'new' first")
                return
            remaining = scan.filter(snapshot(emulator.pyboy.memory), rule)
            print(f"{remaining} candidates")
            if remaining <= 20:
                show(emulator, [])

        return handler

    def eq(emulator: DKLEmulator, cmd_args: list[str]) -> None:
        print(f"{scan.filter(snapshot(emulator.pyboy.memory), 'eq ' + cmd_args[0])} candidates")

    def show(emulator: DKLEmulator, _args: list[str]) -> None:
        for address, value in scan.listing(snapshot(emulator.pyboy.memory)):
            print(f"  0x{address:04X} = 0x{value:02X} ({value})")

    handlers: dict[str, interactive.Handler] = {"new": new, "eq": eq, "list": show}
    handlers |= {alias: make_filter(rule) for alias, rule in ALIASES.items()}
    interactive.run(handlers, __doc__ or "", args.state)


if __name__ == "__main__":
    main()
