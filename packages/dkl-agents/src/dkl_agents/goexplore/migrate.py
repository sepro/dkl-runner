"""Copy a Go-Explore run into a new run with the KONG letters in the cell keys.

Usage:
    uv run dkl-goexplore-migrate goexplore_jj_001 configs/goexplore/jungle_jaunt_letters.yaml

Archives made before the letters existed have letters = 0 in every key. Each entry has a save
state at its first frame in the cell, so the letters are read from that state; no exploration is
lost. Each finish is played again from the level start to read its letters at the end (this is
also the replay check). The source run is not changed.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import zlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

from dkl_core import paths

from .archive import Archive, Entry, describe
from .config import GoExploreConfig
from .runner import CellKey, Runner
from .train import write_finishes


def migrate(source_id: str, config: GoExploreConfig) -> Archive:
    source = paths.run_dir(source_id)
    old = Archive.load(source / "archive.pkl")
    runner = Runner(config.level, config.cell, 1 << 30)

    new_keys: dict[CellKey, CellKey] = {}
    for key, entry in old.entries.items():
        runner.emulator.pyboy.load_state(io.BytesIO(zlib.decompress(entry.state)))
        new_keys[key] = replace(key, letters=runner.letters())

    archive = Archive()
    for key, entry in old.entries.items():
        parent = new_keys.get(entry.parent) if entry.parent is not None else None
        archive.entries[new_keys[key]] = Entry(
            key=new_keys[key],
            genes=entry.genes,
            state=entry.state,
            frames=entry.frames,
            found_iteration=entry.found_iteration,
            parent=parent,
            times_chosen=entry.times_chosen,
            times_seen=entry.times_seen,
            last_new_cell_iteration=entry.last_new_cell_iteration,
        )

    for finish in old.finishes.values():
        result = runner.run(
            None, [], 0, 0, finish.genes, {}, stop_at_budget=False, record_arrivals=False
        )
        if not (result.finished and result.frames == finish.frames):
            print(f"WARNING: finish {finish.frames} does not replay: {result.stop}")
            continue
        archive.add_finish(
            result.bonus_mask, result.frames, finish.genes, finish.iteration, result.letters
        )
    runner.close()
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("source_id", help="run folder to copy from")
    parser.add_argument("config", type=Path, help="config of the new run (its experiment_id)")
    args = parser.parse_args()
    config = GoExploreConfig.load(args.config)
    target = paths.run_dir(config.experiment_id)
    if (target / "archive.pkl").exists():
        raise SystemExit(f"{target} already has an archive")
    target.mkdir(parents=True, exist_ok=True)

    archive = migrate(args.source_id, config)
    archive.save(target / "archive.pkl")
    write_finishes(archive, target)
    # Continue the iteration count (found_iteration stays comparable); a fresh random state.
    status = json.loads((paths.run_dir(args.source_id) / "status.json").read_text())
    (target / "status.json").write_text(
        json.dumps({"iteration": status["iteration"], "rng": _fresh_rng(config.seed)})
    )
    letters = Counter(bin(k.letters).count("1") for k in archive.entries)
    print(f"{len(archive.entries)} cells, cells per letter count: {dict(sorted(letters.items()))}")
    for key, finish in sorted(archive.finishes.items()):
        print(f"  {key:2d} {describe(key):24s} {finish.frames} frames")


def _fresh_rng(seed: int) -> list:
    return list(random.Random(seed).getstate())


if __name__ == "__main__":
    main()
