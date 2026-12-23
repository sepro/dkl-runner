# The agent on levels it never trained on

Saved for a later write-up (blog post). Main data: 23 December 2026.

## Question

Does the generalist (`ppo_multi_002`) get better on an unseen level when it trains on more levels? How much more would it need to finish one?

## Method

- Level 8 (Congo Carnage, map 0x02) was never used for training. No route of it exists.
- 43 saved models: 4 of the level 1 agent (51 M steps) and 39 of the generalist (60 to 382 M steps).
- 64 runs per model, from the level start, without hints (no route, position, progress or time), at half randomness (action temperature 0.5).
- A run ends at a lost life, at the exit, after 15 s without a new furthest x, or after 3 minutes. Hits and missed letters are allowed.
- Baselines: only run right, run right and jump, random buttons (128 runs each).
- The first obstacle is at 6 to 8% of the level width. "Past the first obstacle" means a distance above 10%.
- The ranges are 95% bootstrap ranges over models and runs.

## Results on level 8

| Player | Models | Runs | Past the first obstacle | Past 30% | Average distance | Best | Exit |
|---|---|---|---|---|---|---|---|
| Only run right | - | 128 | 0% | 0% | 7.4% | 7% | 0 |
| Run right and jump | - | 128 | 0% | 0% | 7.4% | 8% | 0 |
| Random buttons | - | 128 | 0.8% (0 to 3.1) | 0% | 5.0% | 10% | 0 |
| Level 1 only (51 M) | 4 | 256 | 2.3% (0.4 to 5.1) | 0.4% | 7.0% | 38% | 0 |
| Levels 1 to 3 (60 to 140 M) | 9 | 576 | 2.1% (0.5 to 3.8) | 0.3% | 6.9% | 35% | 0 |
| Levels 1 to 3 (150 to 220 M) | 8 | 512 | 3.5% (1.4 to 6.2) | 1.6% | 7.6% | 39% | 0 |
| Levels 1 to 4 (230 to 285 M) | 7 | 448 | 8.0% (3.8 to 13.2) | 2.5% | 8.5% | 41% | 0 |
| Levels 1, 2, 3, 5 (290 to 343 M) | 7 | 448 | 7.6% (3.8 to 11.6) | 0.9% | 8.3% | 38% | 0 |
| Levels 1, 2, 3, 5, 6 (350 to 382 M) | 8 | 512 | **12.9%** (8.8 to 16.6) | 2.7% | 9.6% | 41% | 0 |

Chart: `level8_by_stage.png`.

## Results on level 7 (smaller sample)

The generalist never trained on level 7 (Riggin' Rumble, map 0x05).

| Player | Runs | Average distance |
|---|---|---|
| Only run right | 128 | 10.8% |
| Level 1 only | 64 | 9.7% |
| Levels 1 to 3 (150 to 220 M) | 128 | 7.5% |
| Levels 1, 2, 3, 5 | 128 | 9.6% |
| Levels 1, 2, 3, 5, 6 | 128 | 11.2% |

There is no clear gain here. Level 7 also goes up, so the distance to the right is a weak measure.

## What the data allows to say

- On level 8 the agent got better at the first obstacle: from about 2% to 13%. No run came near the exit.
- On level 7 there is no clear gain.
- The number of levels and the number of training steps grew together. This data cannot separate them.
- The average distance hides the progress, because almost all runs end at the first obstacle.
- The results of one saved model go up and down a lot (level 8 average distance 6.9 to 13.6% in the regular tests from 363 to 384 M). Always use several models.

## Rough estimate for finishing level 8

A level has about 6 to 15 hard spots. For a finish rate of 50% the agent must pass each one in 89 to 95% of the cases. If the trend of the first obstacle (in log odds) goes on, that needs 400 M to 1.2 billion more steps (11 to 33 days at about 1.5 M steps per hour), or 4 to 12 more levels. This is optimistic: it extends a line from 2 to 13% up to 90%, and it assumes that later hard spots are like the first one (`estimate.py`).

Published work points higher:

- Procgen (OpenAI, 2019): agents needed 500 to 1,000 different training levels to generalise, in some games up to 10,000. <https://openai.com/index/procgen-benchmark/>
- Gotta Learn Fast (OpenAI, 2018, Sonic): training on other levels helped on new levels, but people scored far higher. <https://arxiv.org/pdf/1804.03720>

## Files

| File | Content |
|---|---|
| `study_2026-12-23.jsonl` | One row per model and level: `dist` = distance of each run (share of the level width), `finished` = runs at the exit |
| `monitor_l8.jsonl` | Regular level 8 tests of the generalist from 363 M (32 runs, temperature 0.5). A copy up to 23 December, 384 M |
| `monitor_l8_level6_specialist.jsonl` | The same for the level 6 specialist (416 to 428 M): it fell to 0%, one level only makes it worse elsewhere |
| `monitor_l5.jsonl`, `monitor_l6.jsonl` | Older tests, while levels 5 and 6 were still unseen (temperature 1.0): level 5 10% to 13 to 16% (100 to 286 M), level 6 32% to 37% (100 to 336 M) |
| `study.py` | Runs the study; it adds only rows that are not in the `.jsonl` file yet. Needs the saved models in `data/runs/` and the ROM: `uv run python docs/unseen_level/study.py 8000` |
| `summary.py`, `estimate.py`, `chart.py` | Tables, estimate and chart from the `.jsonl` file. Run them from the repository root |
