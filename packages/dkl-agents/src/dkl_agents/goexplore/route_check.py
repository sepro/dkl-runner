"""Route check: find the sections of a Go-Explore route that work only with exact timing.

Usage:
    uv run dkl-route-check configs/goexplore/level7.yaml
    uv run dkl-route-check configs/goexplore/level7.yaml --pool 2 --movies
    uv run dkl-route-check configs/goexplore/level5.yaml --run goexplore_l5_001

PPO never plays a route frame-exact: its episodes start after a random delay and it reacts to the
screen, so it meets the enemies and the moving platforms at other times than the route did. A
route section that works only on one frame is a trap for PPO (level 7, 17 Dec 2026: a barrel
cannon at the start, reached by a bounce off an enemy; the specialist stood still there for 21 M
steps). The check replays the route in sections of about `--section` frames. Each section starts
from the route's own save state at a gene boundary and plays the route's inputs after a wait of
d frames (d = 1, 3, 6, 10, 15, 20, 25, 30). The section passes a trial when the Kong reaches the
square the exact route reaches at the end of the section, without a hit or a life lost.
A section that passes few trials needs the exact timing.

The check only measures. It forbids nothing and does not predict stalls: it missed the level 7
cannon (hard to find, not hard to time), and most flagged sections are needed parts of the level
(user, 18 Dec 2026). Use it to point out hard stretches: review the clips (--movies) and give the
stretches focused PPO practice (`practice_focus`). The stall watchdog (`eval.stall_stop_steps`)
is the guard against stalls.

Writes data/runs/<run>/route_check[_pool<i>].json and, with --movies,
data/movies/YYYYMMDD_<run>/route_check/YYYYMMDD_section_<frame>.mp4.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from dkl_core import paths

from .archive import Archive, rank_key
from .config import GoExploreConfig
from .record import record
from .runner import Gene, Runner

DELAYS = (1, 3, 6, 10, 15, 20, 25, 30)  # frames; PPO's start delay is 0 to 30 frames
SQUARE = 32  # px: the target is the route's cell at the section end
HOLD_JITTER = 4  # frames: re-timed copies of the section's inputs


@dataclass
class Section:
    start_frame: int
    end_frame: int
    map_id: int
    x: int
    y: int
    end_x: int
    end_y: int
    passed: int
    trials: int

    @property
    def rate(self) -> float:
        return self.passed / self.trials


def pick_genes(archive: Archive, pool_index: int | None) -> tuple[list[Gene], int]:
    if pool_index is not None:
        best = archive.best_finish()
        assert best is not None, "no finish in the archive"
        pool = archive.pool(next(k for k, f in archive.finishes.items() if f is best))
        finish = pool[pool_index].finish
    else:
        finish = max(
            archive.finishes.values(),
            key=lambda f: rank_key(True, f.bonus_mask, f.frames, f.letters),
        )
    return list(finish.genes), finish.frames


def square(runner: Runner) -> tuple[int, int, int]:
    x, y = runner.position()
    return runner.read("location"), int(x) // SQUARE, int(y) // SQUARE


def check(
    config: GoExploreConfig, genes: list[Gene], section_frames: int, variants: int = 16
) -> list[Section]:
    level = config.level.model_copy(update={"forbidden_areas": [], "discover_bonus_maps": False})
    runner = Runner(level, config.cell, 1 << 30)
    # Pass 1: the exact route. A save state, the square and the position at each section start.
    starts: list[int] = []  # gene indexes
    frame = 0
    for index, (_, hold) in enumerate(genes):
        if not starts or frame - sum(h for _, h in genes[: starts[-1]]) >= section_frames:
            starts.append(index)
        frame += hold
    boundaries = {sum(h for _, h in genes[:i]): i for i in starts}
    states: dict[int, bytes] = {}
    places: dict[int, tuple[tuple[int, int, int], tuple[int, int]]] = {}

    def on_frame(n: int) -> None:
        if n in boundaries:
            states[n] = runner.save()
            x, y = runner.position()
            places[n] = (square(runner), (int(x), int(y)))

    runner.load(runner.start_state)
    states[0] = runner.save()
    x0, y0 = runner.position()
    places[0] = (square(runner), (int(x0), int(y0)))
    runner.run(None, [], 0, 0, genes, {}, stop_at_budget=False, record_arrivals=False,
               on_frame=on_frame)  # fmt: skip

    sections: list[Section] = []
    frames_at = sorted(states)
    for i, (a, b) in enumerate(zip(frames_at, frames_at[1:], strict=False)):
        # The trial starts one section earlier: a trick often has its setup there (level 7: the
        # enemy is pulled in before the bounce), and the wait must shift the setup too.
        s0 = frames_at[max(0, i - 1)]
        part = genes[boundaries[s0] : boundaries[b]]
        target = places[b][0]
        passed = 0
        for delay in DELAYS:
            reached = [False]

            def watch(_: int, target=target, reached=reached) -> None:
                if square(runner) == target:
                    reached[0] = True

            # PPO reacts to the screen; a fixed input list cannot. So a trial passes when the
            # route's inputs, or one of `variants` re-timed copies (each hold +-HOLD_JITTER
            # frames, seeded), reach the target after the wait. Only a section that no timing
            # near the route's passes is flagged.
            rng = random.Random(a * 1000 + delay)
            for variant in range(variants + 1):
                genes_v = part if variant == 0 else [
                    (act, max(1, hold + rng.randint(-HOLD_JITTER, HOLD_JITTER)))
                    for act, hold in part
                ]  # fmt: skip
                reached[0] = False
                result = runner.run(
                    states[s0], [], s0, 0, [(0, delay), *genes_v, (part[-1][0], delay + 30)], {},
                    stop_at_budget=False, record_arrivals=False, on_frame=watch,
                )  # fmt: skip
                if reached[0] and result.stop not in ("S01", "S02", "S03", "S04", "S13"):
                    passed += 1
                    break
        (map_id, _, _), (x, y) = places[a]
        _, (ex, ey) = places[b]
        sections.append(Section(a, b, map_id, x, y, ex, ey, passed, len(DELAYS)))
    runner.close()
    return sections


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--run", help="Go-Explore run folder (default: the config's experiment)")
    parser.add_argument("--pool", type=int, help="route number in finish_pool (0 = fastest)")
    parser.add_argument("--section", type=int, default=120, help="frames per section")
    parser.add_argument("--variants", type=int, default=16, help="re-timed copies per trial")
    parser.add_argument("--flag", type=float, default=0.5, help="flag sections below this rate")
    parser.add_argument("--movies", action="store_true", help="a clip of each flagged section")
    args = parser.parse_args()

    config = GoExploreConfig.load(args.config)
    run = args.run or config.experiment_id
    archive = Archive.load(paths.run_dir(run) / "archive.pkl")
    if archive.bonus_maps:
        level = config.level.model_copy(update={"bonus_maps": dict(archive.bonus_maps)})
        config = config.model_copy(update={"level": level})
    genes, frames = pick_genes(archive, args.pool)
    print(f"{run}: route of {frames} frames, {len(genes)} genes; sections of ~{args.section}")
    sections = check(config, genes, args.section, args.variants)
    flagged = [s for s in sections if s.rate < args.flag]
    for s in sections:
        mark = "  <-- FLAG" if s in flagged else ""
        print(
            f"  {s.start_frame / 60:6.1f} s  map 0x{s.map_id:02X}  x {s.x:5d} y {s.y:4d} -> "
            f"x {s.end_x:5d} y {s.end_y:4d}  {s.passed}/{s.trials}{mark}"
        )
    rates = [s.rate for s in sections]
    print(
        f"sections {len(sections)}, mean pass rate {sum(rates) / len(rates):.2f}, "
        f"flagged {len(flagged)} (< {args.flag})"
    )
    name = "route_check.json" if args.pool is None else f"route_check_pool{args.pool}.json"
    out = paths.run_dir(run) / name
    out.write_text(json.dumps({"frames": frames, "sections": [asdict(s) for s in sections]}))
    print(f"-> {out}")
    if args.movies:
        folder = paths.movies_dir() / paths.dated(run) / "route_check"
        for s in flagged:
            cut, n = [], 0
            for action, hold in genes:
                if n >= s.end_frame + 60:
                    break
                cut.append((action, min(hold, s.end_frame + 60 - n)))
                n += cut[-1][1]
            clip = folder / paths.dated(f"section_{s.start_frame:06d}.mp4")
            record(config, cut, clip, max(0, s.start_frame - 120), 30, 3, 0.5)
            print(f"   movie {clip}")


if __name__ == "__main__":
    main()
