"""Print ROM and memory map status. The first command to run after setup."""

from __future__ import annotations

from dkl_core import paths
from dkl_core.emu import rom_sha1
from dkl_core.memory import MemoryMap


def main() -> None:
    memory_map = MemoryMap.load()
    rom = paths.rom_path()
    print(f"Data folder : {paths.data_dir()}")
    if rom.exists():
        actual = rom_sha1(rom)
        expected = memory_map.rom.sha1
        print(f"ROM         : {rom} ({rom.stat().st_size} bytes)")
        print(f"ROM SHA-1   : {actual}")
        if expected is None:
            print("              no SHA-1 in memory_map.yaml yet: copy the value above to rom.sha1")
        elif expected == actual:
            print("              matches memory_map.yaml")
        else:
            print("              DOES NOT MATCH memory_map.yaml")
    else:
        print(f"ROM         : missing, expected at {rom}")

    print("\nVariables:")
    for name, var in memory_map.variables.items():
        address = f"0x{var.address:04X}" if var.address is not None else "  ----"
        flag = "*" if var.required else " "
        print(f"  {var.id:<5}{flag} {name:<24} {address}  {var.status}")
    missing = memory_map.missing_required()
    summary = ", ".join(missing) or "none, Phase 1 done"
    print(f"\nRequired and not verified ({len(missing)}): {summary}")


if __name__ == "__main__":
    main()
