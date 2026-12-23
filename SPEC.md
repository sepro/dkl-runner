# DKL AI: Specification

Writing standard: ASD-STE100. This file replaces the documents of `specs/`. The lessons of the training are in `STRATEGY.md`.

## 1. Goal

1. Train agents that play Donkey Kong Land (Game Boy) in PyBoy.
2. Show many agent runs at the same time on the full level map (movies and a browser viewer).
3. End goal: one PPO agent finishes a level of world 1 that it did not see in training (Section 9).

## 2. Rules

| ID | Rule |
|---|---|
| A01 | `DKLEnv` contains no code for one agent type. |
| A02 | Read all memory through `MemoryMap` (`memory_map.yaml`). Do not write an address in the code. |
| A03 | An observer does not change the emulator state. |
| A04 | The same save state and the same inputs give the same result. Seed all randomness. |
| A05 | All parameters come from one configuration file (Pydantic, `extra="forbid"`). |
| A06 | Each run writes its configuration, the ROM hash and the git commit to its run folder. |
| A07 | The emulator renders the screen only when a component needs it. |
| A08 | Use `dkl_core.paths` for all data paths. |
| A09 | `dkl-core` does not import `dkl-agents` or `dkl-movie`. `dkl-movie` does not need PyBoy or torch. |
| A10 | Do not commit the ROM, save states or `data/`. |

Emulator rules:

1. After a save-state load, release all 8 buttons. A save state keeps the held buttons.
2. Press and release buttons in sorted order. The order in one frame changes the game.
3. Before you accept a new best route, replay it from the level start.

## 3. Game facts

1. The addresses are in `memory_map.yaml`, with their status and proof. The player structure starts at 0xC600 (state +0, X +3, Y +6, 1/256 px). The object table has 8 slots of 0x100 bytes from 0xC000.
2. The KONG letters are bits 7 to 4 of 0xC77B (K, O, N, G). They stay set into the next level until the word is complete.
3. Player states: 0x25 hit, 0x1E level end, 0x24 carry, 0x23 rope, 0x22 swim, 0x17 Rambi, 0x16 Expresso.
4. A pit fall does not set 0x25. Only the lives (S04) show it.
5. Objects spawn when the camera passes them. Teleport in steps of about 40 px.
6. A fall out of a bonus room returns the Kong to the main map. The room is then failed.

| Level | Map | Bonus rooms | Start state | Best Go-Explore route (100%) |
|---|---|---|---|---|
| 1 Jungle Jaunt | 0x01 | 0x28 (hidden rope), 0x33 (Rambi wall) | `jj_start_dk` | 2928 frames (48.8 s) |
| 2 Freezing Fun | 0x00 | 0x21 | `ff_start_dk_partner` | 3940 frames (65.7 s) |
| 3 Simian Swing | 0x09 | 0x38, 0x26 | `l3_start_dk_partner` | 2935 frames (48.9 s) |
| 4 Deck Trek | 0x0B (vertical) | 0x2F, 0x23 (Expresso) | `l4_start_dk_partner` | 8189 frames (136.5 s) |

Times are level frames at 60 fps.

## 4. Stop conditions

The env reads the state after each step. One true condition stops the run.

| ID | Condition | Result |
|---|---|---|
| S01 | The active Kong changed | Fail: hit |
| S02 | The partner is lost | Fail: hit |
| S03 | Player state 0x25 | Fail: hit |
| S04 | The lives decreased | Fail: hit (also a pit fall) |
| S05 | Level complete (state 0x1E) | Success. `S05-incomplete`: the 100% rule is not met. |
| S06 | No new cell or waypoint for 300 frames | Fail: stall |
| S07 | Maximum length | Timeout |
| S08 | A map that is not allowed | Fail: map |
| S11 | Exploration budget used (Go-Explore) | Budget |
| S12 | Return from a map that has no bonus bit yet (discover mode) | Stop |
| S13 | Fall out of a bonus room (`room_fall_ends_run`) | Fail: room |
| S15 | A bounce on a named object type (`no_bounce_on`; Go-Explore) | Fail |
| S16 | The Kong stands more than `max_descent` px below its highest place (Go-Explore and route PPO) | Fail |
| S14 | The Kong enters a forbidden main-map area (`forbidden_areas`; Go-Explore and route PPO; with a bonus bit, only until that room is taken) | Fail: area |

A 100% run (the target) completes every bonus room properly, collects K, O, N and G, and reaches the exit with no hit.

## 5. Framework (`dkl_core.env`)

| Component | Function |
|---|---|
| `DKLEmulator` | Wraps PyBoy. Checks the ROM hash. Loads save states. |
| `GameState` | Snapshot of the variables after one step |
| `ActionSet` | Discrete actions. SELECT and START are never in a set. |
| `DKLEnv` | Gymnasium environment. Takes an observation builder, a reward function, stop rules and observers. |
| `run_sequence`, `PrefixCache` | Play a full action list (open-loop agents) |
| `WorkerPool` | Runs episodes in parallel processes |
| Observers | `BackgroundCapture`, `ReplayRecorder`, `EpisodeLog` |

Run folder: `data/runs/<experiment_id>/` with `config.yaml`, `run.json`, `episodes.parquet`, `replays/*.parquet`, checkpoints and `train_state.json`. A trainer resumes from its last checkpoint.

## 6. Backgrounds and sprites

1. `dkl-render` makes the full level background from the metatile map in RAM (0xCC00), the ROM metatile table and the tiles in VRAM. Render from a state where the screen is visible.
2. The gameplay capture checks the render. It captures only stable frames: LCD and background on, normal palette, no map change for 30 frames, no hit or level end, camera movement of 2 px or less.
3. Files: `data/backgrounds/map_XX/` (`indices.png` with colour indices 0 to 3, `coverage.png`, `conflicts.png`, `background.png`, `meta.json`). A run never removes data.
4. Player sprite: the block of OAM entries from index 0 whose tile number is 2 x index. Cache: `data/sprites/` (`atlas.png`, `index.json`).

## 7. Search methods

### 7.1 Genetic algorithm (`dkl-train-ga`)

1. Gene: (action, hold frames 2 to 16). Population 100, elite 5, tournament 4.
2. Fitness: max X + 10 000 for a finish - 0.5 x frames to max X. For a finish, use the fixed X 4000.
3. Use a low mutation rate in the part that works. Always mutate a gene near the failure point.

### 7.2 Go-Explore (`dkl-train-goexplore`)

1. Cell key: map, X / 32, Y / 32, bonus mask, letters, carry flag, animal flag (1 Rambi, 2 Expresso).
2. A faster arrival replaces the archive entry. Thus every later cell is found again from the faster entry.
3. Select an entry with weight `1 / sqrt(times_chosen + 1)`. Add bonuses for the front, bonus bits, letters and rooms.
4. Each iteration plays 64 runs of 50 random genes (action repeat 0.9). Merge in a fixed order.
5. Rank the finishes: complete, then bonus rooms, then letters, then frames.
6. Discover mode: any map is allowed. Each new map gets the next bonus bit.
7. GA polish (`dkl-polish-goexplore`): 1 to 3 edits in a window of the best route. Stop after 50 generations with no new best.

## 8. PPO on a route (`dkl-train-ppo-route`)

### 8.1 Input and output

1. Input: 4 stacked screens (space to depth), a sprite mask and 35 numbers (`RouteObservation`): the next 3 route points, progress, frames ahead, position, level time, speed, state, buttons held, letters, rooms and partner.
2. Output: one of the extended actions, held for 4 frames.
3. Rewards: new waypoints, bonus rooms, letters, the finish and its time. Penalties: hits, stalls (-10) and each step. Momentum rewards only on levels in the speed stage.

### 8.2 Training methods

| Method | Function |
|---|---|
| Waypoints | Points on the Go-Explore route (cell key plus rope flag), traced per frame |
| Reverse curriculum | Starts move from the finish back to the level start |
| Start mix | Level start, curriculum, archive states, hard-spot and own states |
| Hard spots | Waypoints where runs fail often. They get cloning, path shaping and practice starts. |
| Targeted practice | Measure the hard spots from level-start runs only. It starts by itself when a level stalls. |
| Cloning | Clone the route and own 100% runs only near hard spots |
| Self-imitation, pace cloning | Learn from the own 100% runs and the fastest own passes |
| Teacher | A frozen policy keeps a learned level (KL loss on its states) |
| Late inputs | 3% of button changes come 1 to 3 frames late (training only) |
| Evals | 24 runs per level from the level start, every 250 k steps |

### 8.3 Several levels

1. Each worker plays one level. Each level has its own route, curriculum, hard spots, evals and `eval.jsonl`.
2. The policy gets no level number.
3. Train the levels one by one. Freeze a teacher for a level when it is reliable (Section 9.3). Then give most workers to the next level.

## 9. Phase 7: an unseen level

### 9.1 Levels of world 1

| No. | Level | Use |
|---|---|---|
| 1 to 3 | Jungle Jaunt, Freezing Fun, Simian Swing | Training |
| 4 | Deck Trek | Training (`configs/ppo/multi.yaml`, from 228 M) |
| 5 | Rope Ravine (map 0x0A) | Training (from 16 Dec 2026) |
| 6 | Tire Trail (map 0x0D) | Training (from 19 Dec 2026) |
| 7 | Riggin' Rumble | Training |
| 8 | Congo Carnage (map 0x02) | **Test level and monitor level** (user, 21 Dec 2026): never trained, tested every 2 M steps |
| 9 | Arctic Barrel Arsenal | Training |

Rules for the test level:

1. Do not train on it. Do not use recordings of it.
2. Do not make a route of it.
3. Do not select a checkpoint or a setting by its result.

Rules for the monitor level (level 8 since 21 Dec 2026; levels 5 and 6 before they became training levels):

1. Do not train on it. Do not make a route of it. Its only save state is the level start.
2. `dkl-ppo-monitor` plays 32 runs from the start, without the 14 hints (9.2), every 2 M training steps, at action temperature 0.5.
3. A run ends only when a life is lost, at the exit, after 15 s without a new furthest x, or after 3 minutes. Hits, a change to Diddy (and back), bonus rooms, a fall out of a bonus room and missed letters are permitted (user, 13 Dec 2026). These run rules apply only to unseen levels (the monitor level and the test level). On the training levels, a run still stops at the first hit, and a full run still needs all bonus rooms and KONG letters.
4. Record the distance to the right (average and furthest, as a part of the level width). Show it on the dashboard.
5. Do not select a checkpoint or a setting by its result. It only shows if an unseen level is in reach.

### 9.2 Hints

The route points, the progress, the frames ahead, the position and the level time are hints (14 numbers). The final agent plays without them.

Hint dropout: some training runs get no hints for the full run. One input shows if the hints are on. Start with 10 to 20% of the level 1 runs. The teacher keeps the hints. Decrease the part if level 1 falls below 85% in four tests. Stop it if it slows the training of level 4.

### 9.3 Steps and metrics

| Step | Work | Start condition |
|---|---|---|
| 1 | Train levels 2 and 3, then 4, one by one | The previous level is reliable. Level 4: level 3 at 65% or more in four tests in sequence (user, 11 Dec 2026). The user set this aside on 12 Dec 2026: level 4 joined at 228 M with level 3 at 59% |
| 2 | Measure the agent without hints | A reliable level 2 or 3 |
| 3 | Hint dropout (experimental, on hold: user, 11 Dec 2026) | Levels 2 and 3 are at 65% or more in four tests in sequence, and level 4 is not disturbed |
| 4 | A larger network without hints, with a teacher | Step 2 |
| 5 | Add the other training levels | Start states of the levels |
| 6 | 100 runs on the test level and a race movie | Step 4, and after each new level |

| Metric | Definition |
|---|---|
| Reliable | 50% or more of the level-start runs reach 100% in four tests in sequence (48 of 96 runs) |
| Success on the test level | The part of 100 runs that reaches the exit. Rooms and letters are not necessary. |
| Distance | The part of the level width that a run reaches |

### 9.4 Ideas for later

Mirrored levels (user, 13 Dec 2026). Not started.

1. Make a mirrored copy of each training level with a wrapper around the environment. The game runs as usual.
2. The wrapper flips the screen from left to right. It swaps left and right in the actions. It changes the sign of the horizontal inputs (route offsets, speed, facing direction).
3. Thus the agent plays the real level, but it sees a level that goes to the left. Each training level gives a second level that the agent can play.
4. Reason: levels 1 to 3 go to the right. Of the route steps, 1 to 2% go to the left. Level 4 has 24% steps to the left and 37% steps up. An unseen level can also go to the left.
5. Before you use it, do these checks:
   - The physics of the game must be the same in the two directions (speed, jumps, rolls).
   - The camera can show more space in front of the player than behind. Compare a mirrored right walk with a real left walk.
   - The status bar and text also flip. Mask them or accept them.
6. Start after level 4 can play its route. Start with a small part of the level 1 games. Measure levels 1 to 4 and the test level without training on it (rule 9.1).

## 10. Movies (`dkl_movie`)

1. Input: background, sprite cache, episodes and replay frames. The movie tool does not need an emulator.
2. Movie types: all runs at the same time, generations one after the other, and the best of each.
3. Colour a ghost by an attribute (generation, finish time, stop condition). Darken the background.
4. Camera: full map, fixed, follow one run, follow the leader or follow the group. Bonus rooms show as side panels.
5. Outputs: MP4 (`dkl-render-movie`, `dkl-ppo-race-movie`, `dkl-ppo-records --movie`) and the browser viewer (`dkl-export-viewer`, `apps/viewer`).
