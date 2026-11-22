"""Merge background folders from several machines or runs (rule W05).

Usage: uv run dkl-merge-backgrounds SOURCE_ROOT [SOURCE_ROOT ...]
Every map folder found in a source root is merged into data/backgrounds/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dkl_core import paths
from dkl_core.capture.canvas import Canvas


def merge_roots(sources: list[Path], target_root: Path) -> dict[int, int]:
    added: dict[int, int] = {}
    for source in sources:
        for folder in sorted(source.glob("map_*")):
            canvas = Canvas.load(folder)
            before = 0
            target = target_root / folder.name
            if (target / "meta.json").exists():
                before = int(Canvas.load(target).covered.sum())
            canvas.save(target)  # save() merges with what is on disk
            after = int(Canvas.load(target).covered.sum())
            added[canvas.map_id] = added.get(canvas.map_id, 0) + after - before
    return added


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    target = paths.data_dir() / "backgrounds"
    for map_id, count in merge_roots(args.sources, target).items():
        print(f"map 0x{map_id:02x}: +{count} tiles")


if __name__ == "__main__":
    main()
