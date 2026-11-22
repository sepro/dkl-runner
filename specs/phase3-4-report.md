# DKL AI Project: Phase 3 and 4 Report, Training and Movie Tool

| Item | Value |
|---|---|
| Phases | 3: Train an agent on Jungle Jaunt. 4: Show many agents in one movie. |
| Date | 2026-11-22 |
| Status | GA: complete, the agent finishes the level. PPO: code done and smoke-tested, long training to run on the RTX 4080. Movie tool: done (MP4 renderer and browser viewer). |
| Run | `data/runs/ga_jj_001` |
| Tests | `uv run pytest` (all pass), `ruff check`, `pyright` (0 errors) |

## 1. Results

| Item | Value |
|---|---|
| First full clear | Generation 126, 3113 frames (51.9 s) |
| Best time | 3010 frames (50.2 s), generation 217 |
| Runs that finish per generation | About 35 to 45 of 64 (before the tests in Section 3.5) |
| Generations | 265 (population 64, 4 elites) |
| Frames emulated | 34.7 million (160 hours of game time) |
| Wall time | 2.0 hours of evaluation, 2 workers, prefix cache on |
| Median time per generation | 29 s |

The GA does not use scripted moves. The only input is the action and hold time per gene.

## 2. Deliverables

| Deliverable | Status | Location |
|---|---|---|
| GA trainer | Done | `dkl_agents.ga` (`uv run dkl-train-ga configs/ga/jungle_jaunt.yaml`) |
| GA report (charts) | Done | `uv run dkl-ga-report <run>` |
| PPO trainer | Done, smoke test only | `dkl_agents.ppo` (`uv run dkl-train-ppo configs/ppo/jungle_jaunt.yaml`) |
| Replays (position and sprite each 4th frame) | Done | `ReplayRecorder`, `data/runs/<run>/replays`, `best/replays` |
| Sprite capture | Done | `dkl_core.capture.sprites`, `data/sprites` (atlas + index) |
| No-progress stop (S06) | Done | 300 frames (5 s) without a new max X |
| Movie renderer (MP4) | Done | `dkl_movie` (`uv run dkl-ga-movies <run>`) |
| Browser viewer | Done | `apps/viewer` (`uv run dkl-export-viewer <run>`, then `npm run dev`) |
| Tests | Done | `tests/agents/`, `tests/movie/`, `tests/core/test_sprites.py` |

## 3. Findings

### 3.1 The GA plateau and the fix

Between generation 75 and 115, the best run stayed at x = 3044. The best genome was correct up to that point, but its children did not keep the working part:

- Only 20 of 640 runs (10 generations) had the first 200 genes of the best run.
- 215 of 640 runs died at x = 750 to 1000, which is far before the plateau.
- The cause: at the old mutation rate, a child got about 5 mutations in the part that already worked. Crossover with a different genome also broke this part.

Changes (`configs/ga/jungle_jaunt.yaml`):

| Setting | Old | New | Reason |
|---|---|---|---|
| `mutation.calm_factor` | 0.25 | 0.02 | The genes before the focus window must stay almost the same. |
| `mutation.always_focus_mutation` | false | true | Each child must change at least one gene near the point where the parent failed. |
| `evolution.crossover_rate` | 0.5 | 0.2 | Crossover mixed genomes that were not compatible. |

Result: the median run went from x ≈ 1000 to x ≈ 3000 in 10 generations, and the first clear came at generation 126.

### 3.2 Fitness after the first clear

The first fitness was `max_x + 10000 (if finished) - 0.5 × frames to max X`. After the first clear, this was not correct: the exit pose varies by a few pixels, so a slower run that ended a few pixels further right got a higher score. The best time went from 51.4 s to 52.9 s.

Fix (from generation 153): a finished run gets `10000 + 4000 - 0.5 × frames to the exit`. Its own max X has no effect. A run that does not finish still gets `max_x - 0.5 × frames to max X`.

### 3.3 Sprite rule

The first sprite capture added enemy sprites to DK when they were near him. This caused enemies to "light up" in the movie. The correct rule:

- DK is the block of OAM entries from index 0 where `tile == 2 × index`. Hidden entries are included.
- A proximity check is a second safety net.

After the fix, the sprite atlas has 644 sprites after 265 generations (before the fix: 5,919 after fewer generations).

### 3.4 Prefix cache

Most children have the same first genes as their parent. The env can save a snapshot of the emulator after a prefix and restore it for the next run with the same prefix. Speed-up: 35 to 45%. The restore must release and press the buttons again, because the emulator does not keep the button state in the snapshot.

### 3.5 Time optimisation stalls at 50.2 s

After the fitness fix, the best time went from 3052 to 3010 frames in 60 generations, then stopped at generation 217. Two tests:

- Stall boost (double mutation rates after 10 generations without a new best): the finishing runs fell from about 35 to about 10 per generation. More mutations in the calm part break a route that works.
- Random focus for finished parents (`mutation.random_focus_when_finished`): the focus window goes to a random gene, not the exit. The finishing runs fell to about 6 per generation, and no new best came in 20 generations. Default: off.

Cause: a change of one hold time moves all later inputs in time, and the later inputs then miss. A genome of fixed timed inputs is good to find a route but bad to make it faster. Possible next steps: genes with a condition (for example "until on ground"), or PPO, or a GA that changes a short window and then searches again for the inputs after it.

### 3.6 PPO

`dkl-train-ppo` uses `CnnPolicy` on 4 stacked 84 × 84 frames (the HUD is removed), with `SubprocVecEnv` and the `Monitor` wrapper. A short run on the CPU completes, writes checkpoints, and runs evaluation batches. A useful run needs a GPU and more env workers. See `setup.md`, section 3, for the commands on the Windows host.

## 4. Movie tool (Phase 4)

| Function | How |
|---|---|
| Many agents at the same time | One ghost sprite per run, with an outline, coloured by fitness or generation (colour map) |
| Full map | Camera mode `full` (3968 × 448 px) |
| Zoom to the normal view | Camera zoom from the full width down to the native 160 × 144 view, with smoothing |
| Follow one agent | Camera modes `follow` (one run), `leader` (the furthest run), `group` |
| Presets | `best_compilation` (only generations with a new record of at least 25 fitness), `latest_best`, one movie per generation |
| Browser viewer | Pan, zoom, follow, generation filter, colour mode, play speed |

## 5. Open items

| ID | Item |
|---|---|
| O0 | Make the route faster than 50.2 s (Section 3.5). |
| O1 | Run PPO for a long time on the RTX 4080 and compare it with the GA. |
| O2 | Bonus room 0x28 background (from Phase 2). |
| O3 | Phase 5: bonus rooms and best time (`specs/future_spec.md`). |
