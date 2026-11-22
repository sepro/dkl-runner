"""Training report: longitudinal charts of a GA run.

Usage: uv run dkl-ga-report ga_jj_001 [--out report.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from dkl_core import paths  # noqa: E402

LEVEL_END_X = 3988  # x where DK can jump into the exit spiral on Jungle Jaunt
STOP_COLORS = {
    "stop_S05": ("#2e7d32", "finished (S05)"),
    "stop_S03": ("#c62828", "enemy hit (S03)"),
    "stop_S04": ("#6a1b9a", "pit / life lost (S04)"),
    "stop_S01": ("#ef6c00", "partner lost (S01)"),
    "stop_S06": ("#9e9e9e", "no progress 5 s (S06)"),
    "stop_S08": ("#1565c0", "entered bonus (S08)"),
    "stop_S07": ("#424242", "too long (S07)"),
}


def load_metrics(experiment_id: str) -> pl.DataFrame:
    files = sorted(
        p
        for p in (paths.run_dir(experiment_id) / "metrics").glob("gen_*.parquet")
        if ".tmp" not in p.name
    )
    metrics = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    # A stop type that first appears later is missing (null) in earlier generations: 0 runs.
    stop_columns = [c for c in metrics.columns if c.startswith("stop_")]
    return metrics.with_columns(pl.col(stop_columns).fill_null(0)).sort("generation")


def plot(metrics: pl.DataFrame, title: str, out: Path) -> None:
    gen = metrics["generation"].to_list()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(gen, metrics["best_max_x"], color="#2e7d32", lw=2, label="best run")
    ax.plot(gen, metrics["median_max_x"], color="#81c784", lw=1.5, label="median run")
    ax.axhline(LEVEL_END_X, color="#555", ls="--", lw=1)
    ax.text(gen[0], LEVEL_END_X, " level exit", va="bottom", fontsize=8, color="#555")
    ax.set_title("Furthest point reached (max X, px)")
    ax.set_ylim(0, LEVEL_END_X * 1.08)
    ax.legend(loc="lower right", frameon=False)

    ax = axes[0, 1]
    ax.plot(gen, metrics["best_fitness"], color="#1565c0", lw=2, label="best")
    ax.plot(gen, metrics["mean_fitness"], color="#90caf9", lw=1.5, label="mean")
    ax.set_title("Fitness (max X - 0.5 x frames; finished: 14000 - 0.5 x frames)")
    ax.legend(loc="upper left", frameon=False)

    ax = axes[1, 0]
    population = int(sum(metrics[c][-1] for c in metrics.columns if c.startswith("stop_")))
    bottom = [0.0] * len(gen)
    for column, (color, label) in STOP_COLORS.items():
        if column not in metrics.columns:
            continue
        values = [v or 0 for v in metrics[column].to_list()]
        ax.bar(gen, values, bottom=bottom, color=color, width=1.0, label=label)
        bottom = [b + v for b, v in zip(bottom, values, strict=True)]
    ax.set_title(f"How runs ended (population {population})")
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)

    ax = axes[1, 1]
    finished = metrics.filter(pl.col("completed") > 0)
    if finished.height:
        ax.plot(
            finished["generation"], finished["best_frames"] / 60, color="#ef6c00", lw=2, marker="."
        )
        ax.set_title("Time of the best finishing run (seconds)")
    else:
        ax.plot(gen, metrics["mean_genes"], color="#6d4c41", lw=2)
        ax.set_title("Mean genome length (genes); level not finished yet")
    for a in axes.flat:
        a.set_xlabel("generation")
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_id")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    metrics = load_metrics(args.experiment_id)
    out = args.out or paths.run_dir(args.experiment_id) / "report.png"
    plot(metrics, f"GA training: {args.experiment_id}", out)
    print(out)


if __name__ == "__main__":
    main()
