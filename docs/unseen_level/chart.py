# ruff: noqa: E501, SIM115
"""Blog chart: share of runs on the unseen level 8 that get past the first obstacle, by training stage."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = [
    r
    for r in map(json.loads, open("docs/unseen_level/study_2026-12-23.jsonl"))
    if r["level"] == "l8"
]


def s(r):
    return int(r["checkpoint"][5:-4]) / 1e6


rng = np.random.default_rng(0)
G = [r for r in rows if r["who"] == "generalist"]
L1 = [r for r in rows if r["who"] == "level 1 only"]
ST = [
    ("Only runs\nright", [r for r in rows if r["who"] == "only run right"]),
    ("Random\nbuttons", [r for r in rows if r["who"] == "random buttons"]),
    ("Level 1\n51 M steps", L1),
    ("Levels 1–3\n60–140 M", [r for r in G if s(r) < 145]),
    ("Levels 1–3\n150–220 M", [r for r in G if 145 < s(r) < 228]),
    ("Levels 1–4\n230–285 M", [r for r in G if 228 < s(r) < 287.6]),
    ("Levels 1, 2, 3, 5\n290–343 M", [r for r in G if 287.6 < s(r) < 345.1]),
    ("Levels 1, 2, 3, 5, 6\n350–382 M", [r for r in G if s(r) > 345.1]),
]
INK, MUTED, GRID, BLUE, GRAY, SURF = (
    "#0b0b0b",
    "#52514e",
    "#e1e0d9",
    "#2a78d6",
    "#a3a29a",
    "#fcfcfb",
)
plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(10.4, 5.6), dpi=170)
fig.patch.set_facecolor(SURF)
ax.set_facecolor(SURF)
for i, (_n, R) in enumerate(ST):
    M = [np.array(r["dist"]) > 0.10 for r in R]
    v = 100 * np.concatenate(M).mean()
    b = [
        100
        * np.concatenate(
            [rng.choice(M[j], len(M[j])) for j in rng.integers(0, len(M), len(M))]
        ).mean()
        for _ in range(2000)
    ]
    lo, hi = np.percentile(b, [2.5, 97.5])
    ax.bar(i, v, width=0.56, color=GRAY if i < 2 else BLUE, zorder=3)
    if i > 1:
        ax.plot([i, i], [lo, hi], color=INK, lw=1.2, zorder=4, solid_capstyle="round")
    ax.text(
        i + 0.07 if i > 1 else i,
        (hi if i > 1 else v) + 0.45,
        f"{v:.0f}%" if v >= 1 or v == 0 else "<1%",
        ha="center",
        va="bottom",
        color=INK,
        fontsize=11.5,
        fontweight="bold",
    )
ax.set_xticks(range(len(ST)), [n for n, _ in ST], fontsize=9, color=MUTED)
ax.set_ylim(0, 19.5)
ax.set_xlim(-0.6, len(ST) - 0.4)
ax.set_yticks([0, 5, 10, 15], ["0%", "5%", "10%", "15%"], fontsize=9, color=MUTED)
ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
ax.tick_params(length=0)
for k in ax.spines:
    ax.spines[k].set_visible(False)
fig.text(
    0.055,
    0.945,
    "More levels and more training help on a level it has never seen",
    fontsize=15,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.055,
    0.897,
    "Share of runs on level 8 (Congo Carnage) that get past the first obstacle, by levels in training",
    fontsize=10.5,
    color=MUTED,
)
fig.text(
    0.055,
    0.022,
    f"{sum(len(r['dist']) for r in rows):,} runs, no hints, half randomness. Lines: 95% range over saved models and runs. No run reached the exit. Training steps and number of levels grew together,\nso their effects cannot be separated here.",
    fontsize=8,
    color=MUTED,
)
fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.2)
fig.savefig("docs/unseen_level/level8_by_stage.png", facecolor=SURF)
