# ruff: noqa: E501, SIM115
"""Rough estimate: what would a 50% finish rate on level 8 take, if the trend of the first obstacle goes on?"""

import json

import numpy as np

rows = [
    r
    for r in map(json.loads, open("docs/unseen_level/study_2026-12-23.jsonl"))
    if r["level"] == "l8" and r["checkpoint"]
]


def s(r):
    return int(r["checkpoint"][5:-4]) / 1e6


def lev(m):
    return (
        1 if m < 52 else 3 if m < 228 else 4 if m < 345.1 else 5
    )  # levels in training at that time (level 5 replaced level 4)


S = np.array([s(r) for r in rows])
N = np.array([lev(m) for m in S])
D = [np.array(r["dist"]) for r in rows]


def fit(x, k, n):  # logistic regression of "past the first obstacle", by Newton
    X = np.c_[np.ones(len(x)), x]
    b = np.array([-3.0, 0.0])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        H = (X * (n * p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2)
        b = b + np.linalg.solve(H, X.T @ (k - n * p))
    return b


rng = np.random.default_rng(1)
cur = [i for i in range(len(rows)) if S[i] > 345.1]
a = np.concatenate([D[i] for i in cur])
print(
    "now: past 10%",
    round((a > 0.10).mean(), 3),
    "of those past 30%",
    round((a > 0.30).sum() / (a > 0.10).sum(), 3),
    "runs",
    len(a),
    (a > 0.10).sum(),
    (a > 0.30).sum(),
)
for name, x, unit in (
    ("training steps", S / 100, "x 100 M steps"),
    ("levels in training", N.astype(float), "levels"),
):
    out = {o: [] for o in (6, 10, 15)}
    slope = []
    for _ in range(3000):
        i = rng.integers(0, len(rows), len(rows))
        k = np.array([(rng.choice(D[j], 64) > 0.10).sum() for j in i])
        b = fit(x[i], k, np.full(len(i), 64))
        slope.append(b[1])
        for o in out:
            p = 0.5 ** (1 / o)
            out[o].append((np.log(p / (1 - p)) - b[0]) / b[1] - x.max() if b[1] > 0 else np.inf)
    print(name, "slope (log odds per unit)", np.round(np.percentile(slope, [2.5, 50, 97.5]), 2))
    for o, v in out.items():
        print(
            f"   {o} hard spots: each must be passed {100 * 0.5 ** (1 / o):.0f}%; extra {unit}: median {np.median(v):.0f}, 90% range {np.percentile(v, 5):.0f} to {np.percentile(v, 95):.0f}"
        )
