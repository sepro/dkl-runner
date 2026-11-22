"""Tool T3: RAM snapshot diff (Phase 1 spec, Section 7.3).

    a                   snapshot A (before the event)
    b                   snapshot B (after the event): prints the diff and stores it
    common              addresses that changed the same way in every stored diff
    reset               forget the stored diffs
    save <name> / load <name>   save states in data/states/
    quit

Typical use: load a state just before an event, 'a', do the event, 'b';
repeat from the same state 3 times, then 'common'.
"""

from __future__ import annotations

import argparse

from dkl_core.emu import DKLEmulator
from dkl_core.tools import interactive
from dkl_core.tools.ramsearch import Change, consistent_changes, diff, snapshot


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--state", help="save state to load first")
    args = parser.parse_args()
    before: list[bytes] = []
    diffs: list[list[Change]] = []

    def snap_a(emulator: DKLEmulator, _args: list[str]) -> None:
        before[:] = [snapshot(emulator.pyboy.memory)]
        print("snapshot A taken")

    def snap_b(emulator: DKLEmulator, _args: list[str]) -> None:
        if not before:
            print("take snapshot A first")
            return
        changes = diff(before[0], snapshot(emulator.pyboy.memory))
        diffs.append(changes)
        print(f"{len(changes)} bytes changed (diff #{len(diffs)})")
        for change in changes[:40]:
            print(f"  0x{change.address:04X}: 0x{change.old:02X} -> 0x{change.new:02X}")

    def common(_emulator: DKLEmulator, _args: list[str]) -> None:
        for address, (old, new) in sorted(consistent_changes(diffs).items()):
            print(f"  0x{address:04X}: 0x{old:02X} -> 0x{new:02X}")

    def reset(_emulator: DKLEmulator, _args: list[str]) -> None:
        diffs.clear()
        print("diffs cleared")

    handlers = {"a": snap_a, "b": snap_b, "common": common, "reset": reset}
    interactive.run(handlers, __doc__ or "", args.state)


if __name__ == "__main__":
    main()
