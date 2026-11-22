# DKL AI Project: Phase 3 Specification, Train an Agent on Jungle Jaunt

| Item | Value |
|---|---|
| Project | AI agent for Donkey Kong Land (Game Boy, 1995) |
| Phase | 3: Train agents to complete the first level, and record replays |
| Writing standard | ASD-STE100 (Simplified Technical English) |
| Prerequisites | Phase 1 (memory map), Phase 2 (background capture and agent play framework) |
| Next phase | Phase 4 (movie tool) uses the replay data from this phase |
| Status | Implemented. Results: `specs/phase3-4-report.md`. |

## 1. Purpose

This specification defines the training of agents on Jungle Jaunt (map 0x01).
It also defines the replay data that the system records for each run.
Phase 4 uses the replay data to make a movie with many agents at the same time.

## 2. Scope

Phase 3 includes:

- Track A: a genetic algorithm (GA) on button sequences.
- Track B: a PPO agent (Stable-Baselines3).
- The reward and fitness functions for map 0x01.
- New stop conditions for this phase.
- The replay recorder and the sprite cache.
- A simple replay tool for one run.

Phase 3 does not include:

- Bonus rooms and hidden areas. The agent must not enter them.
- Other levels.
- The multi-agent movie tool (Phase 4).

## 3. Definitions

| Term | Definition |
|---|---|
| Run | One episode. Same as "iteration" in Phase 1. |
| Gene | One action (Phase 2, Section 14.4) and one hold time in frames |
| Genome | An ordered list of genes. One genome gives one run. |
| Individual | One genome in a population |
| Generation | One population of individuals. The GA evaluates all individuals in a generation. |
| Checkpoint | A saved PPO policy at a specified training step |
| Evaluation batch | The runs that a checkpoint makes for evaluation and for the movie. It is the PPO equivalent of a generation. |
| Replay frame | One recorded row of a run. The recorder writes one replay frame each N emulator frames. |
| Sprite image | The pixels of the player sprite in one replay frame |
| Sprite ID | The hash of a sprite image. It identifies the image in the sprite cache. |
| Max X | The highest world X that the Kong reached in a run |

## 4. Fixed conditions

| ID | Condition |
|---|---|
| FC01 | The map is Jungle Jaunt (0x01) only. |
| FC02 | Each run starts from `jj_start_dk.state` (Phase 1, T4). The active Kong is Donkey Kong. There is no partner. |
| FC03 | Any damage stops the run. |
| FC04 | The agent must not enter a bonus room or a hidden area. An entry stops the run. |
| FC05 | The action set is the default action set (Phase 2, Section 14.4). SELECT and START are not in the action set. |
| FC06 | Each action is held for a number of frames. Track A: the gene gives the hold time. Track B: 4 frames. |
| FC07 | S06 counts frames, not steps: no new maximum X for 300 frames (5 seconds) stops the run. |

## 5. Stop conditions

Phase 3 uses the stop conditions S01 to S07 (Phase 1, Section 6).
Phase 3 adds these stop conditions:

| ID | Condition | Test | Result |
|---|---|---|---|
| S08 | Left the main map | V03 is not 0x01, or V10 is not 0x00 | Fail: bonus |


Notes:

- Phase 1 removed S09 and S10. State 0x21 does not occur, and there is no separate invulnerability timer.
- Any enemy hit sets V06 = 0x25 on the hit frame, with or without a partner. S03 is the earliest hit signal. S01 and S02 occur about 123 frames later.
- A pit fall does not set 0x25. S04 (V02 decreases) is the only signal. S04 is mandatory.
- If the Kong opens a DK barrel, Diddy Kong joins. This does not stop the run. The next hit stops the run (S03).
- The DK barrel on Jungle Jaunt is at x = 452, under the snake platform. It opens only when the Kong carries it (hold B) and throws it (release B).
- S08 uses the result "Fail: bonus". The fitness function gives no bonus and no penalty for S08. The run stops at the position of the entry.

## 6. Background

| Rule | Requirement |
|---|---|
| B01 | Before training, read `backgrounds/map_01/meta.json`. |
| B02 | If the coverage is 99% or more, do not capture during training. |
| B03 | If the coverage is less than 99%, add the `BackgroundCapture` observer to each worker. Use `capture_every` = 4. |
| B04 | At the end of training, merge the canvases (Phase 2, Section 14.7). |
| B05 | Before Phase 4, make sure that the coverage is 99% or more. If not, run the teleport sweep (Phase 2, Mode T). |

## 7. Track A: genetic algorithm

### 7.1 Genome

| Item | Value |
|---|---|
| Gene | (action ID, hold frames) |
| Action ID | 0 to 7 (default action set) |
| Hold frames | 2 to 16. Default range. Configurable. |
| Initial genome length | 50 genes |
| Maximum genome length | 2000 genes |

If the genome ends before a stop condition, continue with action 0 (no button). Stop condition S06 then stops the run.

### 7.2 Fitness

Fitness = max X + finish bonus - (time weight x frames to max X)

| Term | Value |
|---|---|
| Max X | World pixels |
| Finish bonus | 10 000 for S05. 0 for all other stop conditions. |
| Time weight | 0.5. Configurable. |
| Frames to max X | Frame number when the run reached max X |

Notes:

- Use "frames to max X", not the total frames. Then the frames after the last progress do not decrease the fitness.
- After an individual completes the level, the time term makes the GA find faster routes.
- For S05, use a fixed X (4000) and the frames to the exit: fitness = 10 000 + 4000 - 0.5 × frames. Do not use the max X of the run. The exit pose changes by a few pixels, and a slower run must not get a higher fitness.

### 7.3 Evolution procedure

1. Make the first generation. Each genome has random genes.
2. Evaluate all individuals with the worker pool. Each job is an action list.
3. Keep the best E individuals without changes (elitism). Default E = 5.
4. Select parents with tournament selection. Default tournament size = 4.
5. Make children with one-point crossover. Default crossover rate = 0.5.
6. Mutate the children (Section 7.4).
7. Make a new generation from the elite and the children. Default population size = 100.
8. Repeat steps 2 to 7.
9. Stop when one of these conditions is true:
   - The best individual completes the level, and the best fitness did not increase for G generations. Default G = 50.
   - The generation count is more than the maximum. Default maximum = 2000.

### 7.4 Mutation

| Operator | Description | Default rate |
|---|---|---|
| Change action | Replace the action ID of one gene | 0.05 per gene |
| Change hold | Add a random value from -4 to +4 to the hold frames | 0.05 per gene |
| Insert | Insert a random gene | 0.02 per genome |
| Delete | Remove one gene | 0.02 per genome |
| Extend | Add 10 random genes at the end | 1.0 per genome, if the run used the whole genome. Measured: with 0.3, about 60% of the runs stood idle after their last gene. |

Focus rule: increase the mutation rates for the genes near the stop point.
The genes before the stop point are good. The genes at the stop point caused the failure.

1. Find the gene that was active when the run stopped.
2. For the 20 genes before that gene and all genes after it, multiply the rates by 4.
3. For the other genes, multiply the rates by 0.25.

### 7.5 Speed optimization (optional)

All children of an elite individual have the same start. The emulator can skip that start.

1. When the system evaluates an elite individual, save the emulator state each 50 genes.
2. When the system evaluates a child, find the longest prefix that the child has in common with a saved state.
3. Load that state. Start the evaluation from that gene.
4. The replay recorder must still have the full run. Copy the replay frames of the prefix from the parent run.

Test T08 makes sure that this optimization does not change the results.

## 8. Track B: PPO

### 8.1 Observation

Phase 3 implements O2 first: it needs no tile class table. O1 needs the table (D03) and is an open item.

| ID | Type | Contents |
|---|---|---|
| O1 | Tile grid and scalars | A grid of 20 x 18 tiles around the Kong. Each tile is a class: 0 = empty, 1 = solid, 2 = hazard, 3 = enemy, 4 = item. Plus: X velocity, Y velocity, on ground, Kong ID. |
| O2 | Pixels | Grayscale screen, 84 x 84, stack of 4 frames |

The tile classes come from a table of tile IDs. Make this table with the conflict map and the background files from Phase 2. Enemies come from the object table (V15).

### 8.2 Reward

Reward for each step = progress reward + time penalty + stop reward

| Term | Value |
|---|---|
| Progress reward | (new max X - previous max X) / 16. Only an increase of max X gives a reward. |
| Time penalty | -0.01 for each step |
| Stop reward | S05: +50. S01, S02, S03, S04: -10. S08: 0. S06, S07: 0. |

### 8.3 Training

| Parameter | Default |
|---|---|
| Library | Stable-Baselines3 |
| Policy | `MlpPolicy` for O1, `CnnPolicy` for O2 |
| Parallel environments | 8 (`SubprocVecEnv`) |
| Total steps | 20 000 000 maximum |
| Checkpoint interval | Each 250 000 steps |
| Random start delay | 0 to 30 frames of action 0 at the start of each run |

Note: The random start delay prevents a memorized route. The agent must react to what it sees.
This is a preparation for Phase 7.

### 8.4 Evaluation batches

1. At each checkpoint, start an evaluation batch.
2. Run 32 runs with a stochastic policy and 1 run with a deterministic policy.
3. Use a different random start delay for each run.
4. Record all runs with the replay recorder.
5. Write the results to `episodes.parquet`. Set `checkpoint` in the `EpisodeContext`.
6. Do not record the training runs. Record only the evaluation batches.

## 9. Replay recording

### 9.1 Principle

The system stores two types of data for each run:

| Data | Purpose | Size |
|---|---|---|
| Action record | The actions and the start conditions. The emulator can play the run again at full frame rate. | Small |
| Replay frames | Position, state and sprite for each N frames. The movie tool uses these frames without an emulator. | Medium |

### 9.2 Action record

Store the action record for all runs. This is mandatory.

| Field | Contents |
|---|---|
| `episode_id` | Episode ID |
| `save_state` | Start save state name and its SHA-1 |
| `start_delay` | Number of frames of action 0 at the start |
| `actions` | List of (action ID, hold frames) |
| `rom_sha1`, `code_version` | Same as the run record |

### 9.3 Replay frames

The `ReplayRecorder` observer from Phase 2 writes one replay frame each N emulator frames. Phase 3 sets `capture_sprites` = true.
Default N = 4. Configurable.
Also write a replay frame at the stop frame. Then the last position is correct.

| Field | Type | Contents |
|---|---|---|
| `episode_id` | int | Episode ID |
| `frame` | int | Emulator frame number from the start of the run |
| `x`, `y` | int | Player world position in pixels |
| `camera_x`, `camera_y` | int | Camera position |
| `kong` | int | V01 |
| `player_state` | int | V06 |
| `direction` | int | 0 = right, 1 = left |
| `sprite_id` | int | ID in the sprite cache. 0 = no sprite visible. |
| `sprite_dx`, `sprite_dy` | int | Position of the sprite image top-left corner relative to (x, y) |
| `action` | int | Action that is held at this frame |

### 9.4 Sprite capture procedure

1. Find the player OAM entries. Rule (measured): the block of OAM entries from index 0 whose tile number is 2 x index (8 x 16 mode), hidden entries included. The block ends at the first entry that breaks the sequence. As a safety net, an entry must be near the player position. ("Tile number below 0x20" alone is not correct: some enemies and items use low tile numbers.)
2. Find the OAM entries that use a tile index in that range.
3. Make a sprite image from these OAM entries. Use their screen positions, their flip bits and their tile data from VRAM. Use 8 x 16 sprite mode.
4. Store color indices: 0 = transparent, 1 to 3 = sprite colors.
5. Crop the image to the bounding box of the non-transparent pixels.
6. Calculate the sprite ID: the first 8 bytes of the SHA-1 of the image data and its size.
7. If the sprite ID is not in the sprite cache, add the image to the cache.
8. Calculate `sprite_dx` and `sprite_dy`: the image world position minus (x, y).

Notes:

- The sprite image contains the flip. A flipped sprite has a different sprite ID.
- If Diddy Kong joins, do not include his sprite. Only the active Kong is recorded. Verify this with a test.
- A sprite can flash after a partner takes over (V06 = 0x20). Phase 3 stops the run before this happens (S03).

### 9.5 Sprite cache

The sprite cache is shared for all runs and all experiments.

| File | Contents |
|---|---|
| `sprites/atlas.png` | All sprite images in one image. 8-bit grayscale. Values 0 to 3. |
| `sprites/index.json` | For each sprite ID: position in the atlas, width, height, Kong, player state of the first capture |

Expected size: fewer than 500 unique sprite images. Measured: about 250 unique images after 90 generations of best runs.

### 9.6 Retention

| Item | Rule |
|---|---|
| Action records | Keep all |
| Replay frames, GA | Keep all by default. Configurable: all, each K-th generation, or the best K of each generation. |
| Replay frames, PPO | Keep all evaluation batches |
| Missing replay frames | The replay tool can make them again from the action record (Section 10, step 3) |

### 9.7 Storage

```
runs/<experiment_id>/
  config.yaml
  run.json
  episodes.parquet          episode results (Phase 2, Section 14.6)
  actions.parquet           action records
  replays/
    gen_0000.parquet        replay frames (GA: one file for each generation)
    ckpt_0250000.parquet    replay frames (PPO: one file for each checkpoint)
sprites/                    shared sprite cache
backgrounds/map_01/         shared background (Phase 2)
```

## 10. Replay tool (one run)

The Phase 3 replay tool shows one run. Phase 4 adds the multi-agent movie.

| Mode | Command | Result |
|---|---|---|
| Emulator | `replay.py --episode <id> --emulator` | Loads the save state. Plays the action record in a PyBoy window at 60 frames per second. |
| Data | `replay.py --episode <id> --out run.mp4` | Draws the sprite at each replay frame on the background. Writes an MP4 file. |
| Rebuild | `replay.py --episode <id> --rebuild` | Plays the action record without a window. Writes the replay frames again. |

## 11. Tests

| ID | Test | Pass criterion |
|---|---|---|
| T01 | Start conditions | Each run starts on map 0x01 with V01 = 0x00 and no partner |
| T02 | Damage stop | Use the Phase 1 save states. A hit with a partner and a hit without a partner each stop the run within 2 frames of the contact. |
| T03 | Bonus stop | Use a save state next to the bonus barrel. Enter the bonus room. The run stops with S08. |
| T04 | Replay accuracy | For 20 replay frames, draw the recorded sprite on the background. Compare with the emulator screen for the same frame. The Kong pixels are equal. |
| T05 | Emulator replay | Play the action record of 10 runs again. The final positions and stop IDs are equal to the recorded values. |
| T06 | Rebuild | Delete the replay frames of 5 runs. Rebuild them. The new frames are equal to the old frames. |
| T07 | Sprite cache | Run 100 runs. The cache contains no duplicate images. |
| T08 | Prefix cache | Evaluate 50 children with and without the speed optimization (Section 7.5). The results and the replay frames are equal. |
| T09 | Diddy sprite | Open a DK barrel. The replay frames contain only the Donkey Kong sprite. |
| T10 | Fitness | Make 3 hand-written action lists. The fitness values are equal to a hand calculation. |

## 12. Deliverables

| ID | Deliverable | Format |
|---|---|---|
| D01 | GA agent | Module `dkl_agents.ga` |
| D02 | PPO training and evaluation | Module `dkl_agents.ppo` |
| D03 | Tile class table for the jungle theme | `tile_classes/jungle.yaml` |
| D04 | Replay recorder observer and sprite cache | Module `dkl_env.observers.replay` |
| D05 | Replay tool | `replay.py` |
| D06 | GA experiment that completes the level, with all replay frames | Run folder |
| D07 | PPO experiment with all evaluation batches | Run folder |
| D08 | Test suite T01 to T10 | pytest |
| D09 | Short report: generations to completion, best time, PPO result, problems found | Markdown |

## 13. Completion criteria

Phase 3 is complete when all of these conditions are true:

1. Tests T01 to T10 pass.
2. At least one GA individual completes the level (S05).
3. The PPO agent is trained and evaluated. The report gives the result.
4. The background coverage of map 0x01 is 99% or more.
5. The replay tool plays the best GA run in both modes.

Target (not mandatory): the deterministic PPO policy completes the level from 5 different start delays.
If the PPO agent does not complete the level, Phase 4 can start. Phase 4 needs only the GA data.

## 14. Open items

| ID | Item | Action |
|---|---|---|
| O01 | Does Jungle Jaunt contain a DK barrel? | Closed in Phase 1: yes, at x = 452 (carry and throw to open). |
| O02 | Which tile IDs are hazards in the jungle theme? | Make the table from the background files. Verify with a human run. |
| O03 | Invulnerability timer | Closed in Phase 1: S10 is removed. |
| O04 | Player structure | Closed in Phase 1: the player is at 0xC600, outside the object table. |
| O05 | Hold frames range | If the GA cannot make short jumps, change the minimum hold to 1 frame. |
