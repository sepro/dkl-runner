"""One progress sheet for a level: the GA run and the Go-Explore run side by side.

Usage:
    uv run dkl-progress --ga ga_ff_001 --goexplore goexplore_ff_001 --level-width 6784

Writes data/runs/<goexplore or ga run>/progress.png (or --out). Each panel has one y-axis.
Top row (GA): how far the agents get, how runs end, how fast the finishes are.
Bottom row (Go-Explore): archive growth per map, bonus rooms and KONG letters found, and the
best finish time per goal (any finish, all bonus rooms, all letters, everything).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from dkl_core import paths  # noqa: E402

from .goexplore.archive import split_category  # noqa: E402

# Validated categorical order (dataviz skill reference palette, light mode), never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FPS = 60


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def _empty(ax, text: str) -> None:
    if not ax.has_data():  # a panel with nothing plotted: no empty 0 to 1 axes
        ax.set_axis_off()
    ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, transform=ax.transAxes)


def ga_panels(axes, run: str, level_width: float | None) -> None:
    files = sorted((paths.run_dir(run) / "metrics").glob("gen_*.parquet"))
    files = [f for f in files if ".tmp" not in f.name]
    if not files:
        for ax in axes:
            _empty(ax, "no GA data yet")
        return
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    gen = df["generation"].to_list()

    ax = axes[0]
    ax.plot(gen, df["best_max_x"], color=SERIES[0], lw=2, label="best run")
    ax.plot(gen, df["median_max_x"], color=SERIES[1], lw=2, label="median run")
    if level_width:
        ax.axhline(level_width, color=MUTED, lw=1, ls="--")
        ax.text(gen[0], level_width, " level end", va="bottom", color=MUTED, fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax, f"GA {run}: how far agents get", "generation", "max X (px)")

    ax = axes[1]
    population = df["completed"] + df.get_column("stop_S03").fill_null(0)
    population = population + df.get_column("stop_S06").fill_null(0)
    columns = [("completed", "finished", SERIES[2]), ("stop_S03", "died", SERIES[1])]
    columns.append(("stop_S06", "stuck 5 s", SERIES[0]))
    for name, label, color in columns:
        if name in df.columns:
            ax.plot(gen, df[name].fill_null(0), color=color, lw=2, label=label)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "GA: how runs end (per generation)", "generation", "runs")

    ax = axes[2]
    # The best run's average speed: its max X over the frames it needed, in px per second.
    ax.plot(gen, df["best_max_x"] / (df["best_frames"] / FPS), color=SERIES[0], lw=2)
    _style(ax, "GA: average speed of the best run", "generation", "px per second")

    ax = axes[3]
    _style(ax, "GA: best finish time", "generation", "seconds")
    done = df.filter(pl.col("completed") > 0)
    if done.height:
        ax.plot(done["generation"], done["best_frames"] / FPS, color=SERIES[2], lw=2)
        last = done.row(-1, named=True)
        ax.annotate(
            f"{last['best_frames'] / FPS:.1f} s",
            (last["generation"], last["best_frames"] / FPS),
            textcoords="offset points", xytext=(4, 4), color=INK, fontsize=8,
        )  # fmt: skip
    else:
        best = df.row(-1, named=True)
        _empty(ax, f"no finish yet\nbest X {best['best_max_x']:.0f}")


def goexplore_panels(axes, run: str) -> None:
    metrics = paths.run_dir(run) / "metrics.jsonl"
    if not metrics.exists():
        for ax in axes:
            _empty(ax, "Go-Explore not started")
        return
    rows = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
    it = [r["iteration"] for r in rows]

    ax = axes[0]
    maps = sorted({int(m) for r in rows for m in r["cells_per_map"]})
    main = max(maps, key=lambda m: rows[-1]["cells_per_map"].get(str(m), 0))
    for i, m in enumerate([main, *(m for m in maps if m != main)][: len(SERIES)]):
        label = f"map 0x{m:02X}" + (" (main)" if m == main else " (bonus)")
        ys = [r["cells_per_map"].get(str(m), 0) for r in rows]
        ax.plot(it, ys, color=SERIES[i], lw=2, label=label)
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, f"Go-Explore {run}: archive cells per map", "iteration", "cells (log)")

    ax = axes[1]
    rooms = [_rooms(r) for r in rows]
    letters_cell = [max((int(k) for k in r["cells_per_letter_count"]), default=0) for r in rows]
    best_letters = [bin(r["best_letters"] or 0).count("1") for r in rows]
    best_rooms = [bin(r["best_mask"] or 0).count("1") for r in rows]
    ax.step(it, rooms, where="post", color=SERIES[0], lw=2, label="bonus rooms found")
    ax.step(it, best_rooms, where="post", color=SERIES[2], lw=2, label="bonus rooms in best finish")
    ax.step(it, letters_cell, where="post", color=SERIES[1], lw=2, label="most letters in a cell")
    ax.step(it, best_letters, where="post", color=SERIES[3], lw=2, label="letters in best finish")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(-0.2, max(4.5, max(rooms) + 0.5))
    _style(ax, "Go-Explore: bonus rooms and KONG letters", "iteration", "count")

    ax = axes[2]
    goals = _goal_series(rows)
    for i, (label, (xs, ys)) in enumerate(goals.items()):
        if xs:
            ax.step(xs, [y / FPS for y in ys], where="post", color=SERIES[i], lw=2, label=label)
            ax.annotate(
                f"{ys[-1] / FPS:.1f} s", (xs[-1], ys[-1] / FPS),
                textcoords="offset points", xytext=(4, 2 + 9 * (i % 2)), color=INK, fontsize=8,
            )  # fmt: skip
    if any(xs for xs, _ in goals.values()):
        ax.legend(frameon=False, fontsize=8)
    else:
        _empty(ax, "no finish yet")
    _style(ax, "Go-Explore: best finish time per goal", "iteration", "seconds")
    _search_panel(axes[3], rows)


def _search_panel(ax, rows: list[dict]) -> None:
    """New and faster cells per iteration, smoothed over 20 iterations."""
    it = [r["iteration"] for r in rows]
    for i, (name, label) in enumerate((("new_cells", "new cells"), ("faster_cells", "faster"))):
        ys = pl.Series([r[name] for r in rows]).rolling_mean(20, min_samples=1).to_list()
        ax.plot(it, ys, color=SERIES[i], lw=2, label=label + " (20-iteration mean)")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Go-Explore: archive changes per iteration", "iteration", "cells")


def _rooms(row: dict) -> int:
    """Bonus rooms known at this iteration (older runs: maps with cells besides the main map)."""
    if "bonus_maps" in row:
        return len(row["bonus_maps"])
    return max(0, len(row["cells_per_map"]) - 1)


def _goal_series(rows: list[dict]) -> dict[str, tuple[list[int], list[int]]]:
    """Best frames per goal over the iterations: any finish, all rooms, all letters, all."""
    goals: dict[str, tuple[list[int], list[int]]] = {
        "any finish": ([], []),
        "all bonus rooms found so far": ([], []),
        "all 4 letters": ([], []),
        "all rooms + all letters": ([], []),
    }
    for r in rows:
        rooms = _rooms(r)
        best: dict[str, int] = {}
        for key, frames in r["finish_frames"].items():
            mask, letters = split_category(int(key))
            all_rooms = rooms > 0 and bin(mask).count("1") == rooms
            all_letters = letters == 0b1111
            for name, ok in (
                ("any finish", True),
                ("all bonus rooms found so far", all_rooms),
                ("all 4 letters", all_letters),
                ("all rooms + all letters", all_rooms and all_letters),
            ):
                if ok:
                    best[name] = min(frames, best.get(name, 1 << 30))
        for name, frames in best.items():
            goals[name][0].append(r["iteration"])
            goals[name][1].append(frames)
    return goals


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--ga", help="GA run id")
    parser.add_argument("--goexplore", help="Go-Explore run id")
    parser.add_argument("--level-width", type=float, help="map width in px (end line)")
    parser.add_argument("--title", default="")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 4, figsize=(22, 9), facecolor="#fcfcfb")
    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")
    if args.ga:
        ga_panels(axes[0], args.ga, args.level_width)
    else:
        for ax in axes[0]:
            _empty(ax, "no GA run")
    if args.goexplore:
        goexplore_panels(axes[1], args.goexplore)
    else:
        for ax in axes[1]:
            _empty(ax, "no Go-Explore run")
    if args.title:
        fig.suptitle(args.title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    out = args.out or paths.run_dir(args.goexplore or args.ga) / "progress.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    print(out)


if __name__ == "__main__":
    main()
