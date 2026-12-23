# ruff: noqa: E501, SIM115
import json

import numpy as np

rows = [json.loads(x) for x in open("docs/unseen_level/study_2026-12-23.jsonl")]
rng = np.random.default_rng(0)


def line(name, R):
    if not R:
        return
    M = [np.array(r["dist"]) for r in R]
    d = np.concatenate(M)

    def boot(
        f,
    ):  # models first, then runs: the spread between checkpoints is larger than between runs
        v = [
            f(
                np.concatenate(
                    [rng.choice(M[i], len(M[i])) for i in rng.integers(0, len(M), len(M))]
                )
            )
            for _ in range(1500)
        ]
        return np.percentile(v, [2.5, 97.5]) * 100

    a, b = boot(np.mean)
    p, q = boot(lambda x: (x > 0.10).mean())
    print(
        f"{name:32s} models {len(M):2d} runs {len(d):4d}  mean {100 * d.mean():5.1f} ({a:.1f}-{b:.1f})  past 10% {100 * (d > 0.10).mean():4.1f}% ({p:.1f}-{q:.1f})  past 30% {100 * (d > 0.30).mean():4.1f}%  best {100 * d.max():3.0f}%  exit {sum(r['finished'] for r in R)}"
    )


def s(r):
    return int(r["checkpoint"][5:-4]) / 1e6


for lv in ("l8", "l7"):
    X = [r for r in rows if r["level"] == lv]
    G = [r for r in X if r["who"] == "generalist"]
    print(lv, len(X))
    line("level 1 only (51 M)", [r for r in X if r["who"] == "level 1 only"])
    for n, a, b in (
        ("levels 1-3 (60-140 M)", 52, 145),
        ("levels 1-3 (150-220 M)", 145, 228),
        ("levels 1-4 (230-285 M)", 228, 287.6),
        ("levels 1,2,3,5 (290-343 M)", 287.6, 345.1),
        ("levels 1,2,3,5,6 (350-382 M)", 345.1, 400),
    ):
        line(n, [r for r in G if a < s(r) <= b])
    for b in ("only run right", "run right and jump", "random buttons"):
        line(b, [r for r in X if r["who"] == b])
    print("  curve", [(round(s(r)), round(100 * np.mean(r["dist"]), 1)) for r in sorted(G, key=s)])
