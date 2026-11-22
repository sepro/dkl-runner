"""Go-Explore report: longitudinal charts of an archive run (spec Phase 5, D08).

Usage: uv run dkl-goexplore-report goexplore_jj_001 [--out report.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dkl_core import paths  # noqa: E402

MAP_STYLE = {"1": ("#2e7d32", "main map (0x01)"), "40": ("#1565c0", "bonus 1 (0x28)"),
             "51": ("#ef6c00", "bonus 2 (0x33)")}  # fmt: skip
MASK_STYLE = {"0": ("#757575", "no bonus"), "1": ("#1565c0", "bonus 1"),
              "2": ("#ef6c00", "bonus 2"), "3": ("#c62828", "both bonus rooms")}  # fmt: skip
STOP_STYLE = {"S11": ("#9e9e9e", "budget (S11)"), "S06": ("#bdbdbd", "no new cell (S06)"),
              "S03": ("#c62828", "hit (S03)"), "S04": ("#6a1b9a", "pit (S04)"),
              "S05": ("#2e7d32", "finished (S05)"), "S08": ("#1565c0", "other map (S08)"),
              "S01": ("#ef6c00", "Kong change (S01)")}  # fmt: skip
GA_BEST_FRAMES = 3010  # Phase 3 result, the target for the no-bonus route


def load_rows(experiment_id: str) -> list[dict]:
    text = (paths.run_dir(experiment_id) / "metrics.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def plot(rows: list[dict], title: str, out: Path) -> None:
    iterations = [r["iteration"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    for map_id, (color, label) in MAP_STYLE.items():
        ax.plot(
            iterations,
            [r["cells_per_map"].get(map_id, 0) for r in rows],
            color=color,
            lw=2,
            label=label,
        )
    ax.set_title("Cells in the archive, per map")
    ax.set_xlabel("iteration")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    for mask, (color, label) in MASK_STYLE.items():
        ax.plot(
            iterations,
            [r["cells_per_mask"].get(mask, 0) for r in rows],
            color=color,
            lw=2,
            label=label,
        )
    ax.set_title("Cells in the archive, per bonus rooms done")
    ax.set_xlabel("iteration")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    for mask, (color, label) in MASK_STYLE.items():
        points = [
            (r["iteration"], r["finish_frames"][mask] / 60)
            for r in rows
            if mask in r["finish_frames"]
        ]
        if points:
            ax.step(*zip(*points, strict=True), where="post", color=color, lw=2, label=label)
    ax.axhline(GA_BEST_FRAMES / 60, color="#424242", ls="--", lw=1)
    ax.text(iterations[0], GA_BEST_FRAMES / 60, " Phase 3 GA best", va="bottom", fontsize=8)
    ax.set_title("Fastest finish (seconds), per bonus rooms done")
    ax.set_xlabel("iteration")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    bottom = [0] * len(rows)
    for stop, (color, label) in STOP_STYLE.items():
        values = [r["stops"].get(stop, 0) for r in rows]
        if any(values):
            ax.bar(iterations, values, bottom=bottom, color=color, width=1.0, label=label)
            bottom = [b + v for b, v in zip(bottom, values, strict=True)]
    ax.set_title("How exploration runs ended")
    ax.set_xlabel("iteration")
    ax.legend(frameon=False, fontsize=8, ncol=2)

    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=110)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_id")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or paths.run_dir(args.experiment_id) / "report.png"
    plot(load_rows(args.experiment_id), f"Go-Explore: {args.experiment_id}", out)
    print(out)


if __name__ == "__main__":
    main()
