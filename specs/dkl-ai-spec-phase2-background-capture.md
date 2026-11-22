# DKL AI Project: Phase 2 Specification, Background Capture

| Item | Value |
|---|---|
| Project | AI agent for Donkey Kong Land (Game Boy, 1995) |
| Phase | 2: Capture the level background during gameplay |
| Writing standard | ASD-STE100 (Simplified Technical English) |
| Emulator | PyBoy (Python) |
| Prerequisite | Phase 1 (memory map) |
| Status | Complete. Results: `specs/phase2-report.md`. |

## 1. Purpose

This specification defines a capture module.
The module records the level background while a human or an agent plays.
The module writes the background to a file for each map.
Each run adds the areas that the file does not contain yet.
The visualization phase uses these files as the full level image.

## 2. Scope

Phase 2 includes:

- The capture module and its interface.
- The file format for the background and the coverage data.
- The merge rules for new data.
- Three run modes: human play, agent play and teleport sweep.
- The agent play framework (Section 14). Phase 3 and later phases use this framework without changes.
- The replay recorder without sprite capture (`ReplayRecorder`, Section 14.5). Phase 3 turns on the sprite capture.
- The tests.

Phase 2 does not include a learning agent, the final reward function or the trajectory overlay.
Phase 2 uses a random agent and recorded inputs to test the framework.

## 3. Definitions

| Term | Definition |
|---|---|
| Map | One level or one bonus room. The map ID (V03) identifies the map. |
| World tile | An 8 x 8 pixel cell in the full level. World tile (0, 0) is at world pixel (0, 0). |
| Camera | The world position of the top-left pixel of the screen. |
| Visible area | The part of the screen that shows the level. The HUD is not in the visible area. |
| Coverage | The set of world tiles that the file contains. |
| Capture | One read of the visible area and one update of the canvas. |
| Canvas | The in-memory image of the full map. |
| Conflict | A world tile that has different pixel data in two captures. |
| Stable frame | A frame that is safe for a capture. Section 6 gives the rules. |

## 4. Dependencies on Phase 1

| ID | Variable | Use in Phase 2 | Required status |
|---|---|---|---|
| V03 | Location (map ID) | Selects the output file | Verified |
| V04 | Player X (world) | Teleport sweep | Verified |
| V05 | Player Y (world) | Teleport sweep | Verified |
| V06 | Player state | Stable frame rules | Verified |
| V08 | Camera X | Converts screen pixels to world pixels | Verified |
| V09 | Camera Y | Converts screen pixels to world pixels | Verified |
| V17 | Hardware scroll (SCX, SCY) | Cross-check for V08 and V09 | Known |

If V08 or V09 is not verified, use the fallback in Section 5.4.
The fallback is less accurate. Do not use it for the final files.

## 5. Capture method

### 5.1 Principle

Do not use the screen image. The screen image contains sprites (Kongs, enemies, bananas).
Use the background tilemap and the tile data in VRAM.
These sources contain only the background.

### 5.2 Capture procedure (one frame)

1. Make sure that the frame is a stable frame (Section 6). If not, do not capture.
2. Read the map ID (V03).
3. Read the camera position (V08, V09).
4. Read SCX and SCY (V17).
5. Make sure that (camera X mod 256) is equal to SCX, and (camera Y mod 256) is equal to SCY. If not, do not capture. Increase the "camera mismatch" counter.
6. For each screen tile in the visible area, find the tilemap entry. Use `pyboy.tilemap_background` and the SCX/SCY offset.
7. Read the tile pattern for that entry from VRAM. Use the tile addressing mode from LCDC bit 4 (0xFF40).
8. Calculate the world tile position: (camera + screen pixel position) / 8.
9. Give the tile pattern to the merge function (Section 7).

### 5.3 Rules for the capture area

| Rule | Requirement |
|---|---|
| C01 | Capture only the visible area. The game writes new tiles to the tilemap outside the screen. These tiles can be incomplete. |
| C02 | Do not capture the HUD rows. Find the HUD rows with the window registers (WY 0xFF4A, WX 0xFF4B) and LCDC bit 5. |
| C03 | Capture only complete tiles. If the camera is not on an 8-pixel boundary, do not capture the partial tiles at the edges. |
| C04 | Store color indices (0 to 3), not RGB values. Apply the palette only at export. |

### 5.4 Fallback camera calculation

Use this method only if V08 or V09 is not verified.

1. Find the OAM sprite of the active Kong.
2. Calculate: camera = player world position (V04, V05) minus the sprite screen position minus a fixed offset.
3. Find the fixed offset with one manual test.
4. Use V17 to correct the result to the nearest value with the correct mod 256 value.

### 5.5 Ahead-of-time render (added in Phase 2)

The game keeps the decompressed metatile map of the loaded level in RAM (0xCC00).
`dkl-render` combines it with the map width (ROM 0x31DD4), the metatile table (ROM, verified against the screen) and the tile patterns in VRAM.
The result is the full level background. It is the primary background source.
The gameplay capture (Sections 5.1 to 5.4) checks the render and captures maps that the render cannot.

## 6. Stable frame rules

A frame is a stable frame when all of these conditions are true:

| Rule | Condition |
|---|---|
| F01 | The LCD is on (LCDC bit 7 = 1). |
| F02 | The background is on (LCDC bit 0 = 1). |
| F03 | The palette BGP (0xFF47) has the normal value for the map. A fade changes BGP. Find the normal value on the first frames of the map. |
| F04 | The map ID did not change in the last 30 frames. |
| F05 | The player state (V06) is not "dying" (0x25) and not "finishing a level" (0x1E). |
| F06 | The camera did not move more than 2 pixels since the previous frame. Measured in Phase 2: with a larger movement, new rows and columns are not always streamed yet. |

Note: The rules F01 to F06 prevent captures during a load, a fade or a map change.

## 7. Merge rules

| Rule | Requirement |
|---|---|
| M01 | If the world tile is not in the coverage, write the tile to the canvas. Add the tile to the coverage. |
| M02 | If the world tile is in the coverage and the data is the same, do nothing. |
| M03 | If the world tile is in the coverage and the data is different, do not change the canvas. Increase the conflict count for that tile. |
| M04 | Record the run ID and the frame number for the first capture of each tile. |
| M05 | A run must not remove data from the file. |
| M06 | If the canvas is too small for a new tile, make the canvas larger. Keep all existing data at the same world position. |

Notes:

- Animated tiles (torches, conveyor ropes, arrows) cause conflicts. This is normal. The conflict map shows these tiles.
- A hidden cave changes the map when the Kong opens it. The first version of the tile stays in the file. The conflict map shows the change.
- Bonus rooms have different map IDs. They go to different files.

## 8. File format

### 8.1 Files for each map

All files for one map are in the folder `backgrounds/map_XX/`. XX is the map ID in hexadecimal.

| File | Contents |
|---|---|
| `indices.png` | Canvas. 8-bit grayscale PNG. Pixel values 0 to 3 are color indices. Value 255 = not covered. |
| `coverage.png` | 1 bit per world tile. 1 = covered. |
| `conflicts.png` | 8 bits per world tile. Conflict count, maximum 255. |
| `background.png` | Export for the visualization. RGB. The palette is applied. Not covered tiles are magenta (#FF00FF). |
| `meta.json` | Metadata (Section 8.2). |

### 8.2 Metadata

| Field | Type | Contents |
|---|---|---|
| `map_id` | int | Map ID |
| `rom_sha1` | string | SHA-1 of the ROM. The module must stop if the ROM is different. |
| `origin_px` | [int, int] | World pixel position of canvas pixel (0, 0) |
| `size_tiles` | [int, int] | Canvas width and height in world tiles |
| `bgp` | int | Normal BGP value for this map |
| `tiles_covered` | int | Number of covered world tiles |
| `tiles_expected` | int or null | Expected tile count from the Phase 1b map data. Null if not known. |
| `runs` | list | For each run: run ID, mode, date, frames, new tiles |
| `format_version` | int | Start at 1 |

### 8.3 Write rules

| Rule | Requirement |
|---|---|
| W01 | Load the existing files at the start of a run. If no files exist, start with an empty canvas. |
| W02 | Write the files at the end of the run. Also write them every N seconds. N is a parameter, default 30. |
| W03 | Write to a temporary file first. Then rename the file. This prevents a damaged file if the process stops. |
| W04 | Use a file lock. Two parallel runs must not write the same map at the same time. |
| W05 | For parallel agents: each worker keeps its own canvas. One process merges the canvases at the end with the rules in Section 7. |

## 9. Module interface

The module is a Python class. The run modes use the same class.
In Mode A, the class is an observer (Section 14.5). Its `on_step()` method calls `update()`.

| Item | Description |
|---|---|
| `BackgroundCapture(output_dir, rom_path)` | Creates the module. Loads existing files when a map starts. |
| `update(pyboy)` | Does one capture if the frame is stable. Call it after each `tick()`. Returns the number of new tiles. |
| `save()` | Writes all changed maps to disk. |
| `coverage(map_id)` | Returns the ratio of covered tiles to expected tiles. |
| `capture_every` | Parameter. Capture on 1 of each N frames. Default 1. |

Performance requirement: `update()` must use less than 1 ms on average when no new tiles are found.
Tip: compare the camera position with the previous capture. If the camera did not move and the tilemap did not change, skip the capture.

## 10. Run modes

### 10.1 Mode H: human play

1. Start PyBoy with a window.
2. Load a save state or start the game from the menu.
3. Call `update()` after each frame.
4. Show the new tile count and the coverage in the window title.
5. Save when the user closes the window.

### 10.2 Mode A: agent play

Mode A uses the agent play framework in Section 14.
`BackgroundCapture` is one observer in that framework (Section 14.5).

1. Each worker creates one `BackgroundCapture` observer.
2. The environment calls the observer after each step.
3. Use `capture_every` = 4 or more to keep the training fast.
4. At the end, the worker pool merges the canvases of all workers (Section 14.7).

### 10.3 Mode T: teleport sweep

The teleport sweep moves the Kong with RAM writes. It does not use the controls.
Use this mode for tests and to fill the areas that the players did not reach.

Procedure:

1. Load a save state inside the map.
2. Make the Kong invulnerable to enemies. After each frame, if V06 = 0x25, write 0x28 to V06 (Phase 1 report, Section 2.5). This does not prevent a pit death. If V02 decreases, load the save state again and continue at the next target.
3. Sweep column by column. The column step is 128 pixels. In each column, glide down until the camera stops following, then glide up until it stops again (alternate the direction per column). The glide speed is 2 pixels per frame (measured: 4 pixels per frame leaves stale tiles).
4. For each target position:
   1. Write the target X to V04 and the target Y to V05.
   2. Hold the position. Write the same values again on each frame. This prevents a fall.
   3. Wait until the camera stops. The camera is stopped when V08 and V09 do not change for 10 frames. Wait 120 frames maximum.
   4. Call `update()`. Do not apply rule F06 for the first frame after the teleport.
5. Save the files.

Notes:

- The camera can have limits. Some targets will give the same camera position. This is not a problem.
- A teleport into a wall or into a pit can cause an unusual state. If V06 becomes 0x25, load the save state again and continue at the next target.
- Enemies are ignored. Their sprites are not in the background capture.
- If the invulnerability timer does not stop a hit, also clear the other object slots (1 to 7). Make sure that this does not change the background.

## 11. Tests

| ID | Test | Procedure | Pass criterion |
|---|---|---|---|
| T01 | No sprites | Capture one frame with an enemy on the screen | The canvas shows no enemy pixels |
| T02 | Camera check | Play 60 seconds in Mode H | The camera mismatch counter (5.2 step 5) is 0 |
| T03 | Alignment | Walk right 512 pixels, then walk left 512 pixels | The conflict count is 0 for all tiles that are not animated |
| T04 | Idempotent merge | Do the same recorded run two times | The second run adds 0 new tiles. The files do not change. |
| T05 | Incremental update | Run A covers the first half of the map. Run B covers the second half. | The final file contains both halves. No data from run A is lost. |
| T06 | Interruption | Stop the process during a write | The previous files are complete and readable |
| T07 | Wrong ROM | Start with a different ROM | The module stops with an error message |
| T08 | Teleport sweep | Run Mode T on Jungle Jaunt (0x01) | All captured tiles agree with the render. (The camera never shows about 23% of the map, so the sweep cannot reach 99%.) |
| T09 | Map data cross-check | Render the map with `dkl-render`. Compare with the capture. | All covered tiles are equal, except animated tiles. The render covers 100% of the map. |
| T10 | Bonus room | Enter a bonus room | The data goes to a different map folder. The main map does not change. |
| T11 | Parallel merge | Merge the canvases of 4 workers | The result is equal to a merge in a different order |
| T12 | Visual check | Open `background.png` | The level is complete and correct. Compare with a reference map. |
| T13 | Determinism | Run the same action list two times from the same save state | The two `GameState` sequences are equal |
| T14 | Gymnasium API | Run `gymnasium.utils.env_checker.check_env` on `DKLEnv` | No errors |
| T15 | Open-loop runner | Run an action list with `run_sequence()`. Run the same list with a `step()` loop. | The results and the trajectories are equal |
| T16 | Observer isolation | Run the same action list with all observers on, then with all observers off | The `GameState` sequences are equal |
| T17 | Stop conditions | Do procedure P4 (Phase 1) through `DKLEnv` | Each episode gives the expected stop condition ID |
| T18 | Parallel equals serial | Run 16 episodes with 4 workers. Run the same 16 episodes with 1 worker. | The episode results are equal |
| T19 | Throughput | Run 10 000 steps with frame skip 4, no observers, no render | Record steps per second per worker. Target: 1000 or more. |
| T20 | Replay data | Run 10 episodes with `record_every` = 1. Open the replay files. | Each frame has a row. The first row of each episode has the save state start position. |
| T21 | Run record | Open `runs/<experiment_id>/` | The folder contains the configuration, the ROM hash, the code version and the episode results |

## 12. Deliverables

| ID | Deliverable | Format |
|---|---|---|
| D01 | Agent play framework (Section 14) | Python package `dkl_env` |
| D02 | Capture observer | Module `dkl_env.observers.background` |
| D03 | Trajectory logger observer | Module `dkl_env.observers.trajectory` |
| D04 | Mode H script | `play_and_capture.py` |
| D05 | Mode T script | `teleport_sweep.py` |
| D06 | Random agent script (Mode A test) | `random_agent.py` |
| D07 | Configuration schema with comments | `config.example.yaml` |
| D08 | Test suite T01 to T11 and T13 to T21 | pytest |
| D09 | Background files for Jungle Jaunt (0x01) and its two bonus rooms (0x28, 0x33) | Folder structure from Section 8.1 |

## 13. Completion criteria

Phase 2 is complete when all of these conditions are true:

1. Tests T01 to T11 and T13 to T21 pass.
2. Test T12 is done and the result is correct.
3. D09 contains the three maps with more than 99% coverage.
4. A Mode A run with 4 workers adds data to the existing files without errors.
5. The random agent script uses only the public interface of `dkl_env` (Section 14.2).

## 14. Agent play framework (foundation for Phase 3)

### 14.1 Purpose

The framework is the single way to run the game for an agent.
Phase 2 uses it for background capture. Phase 3 uses it for training and visualization.
All agent types must use the same framework: open-loop search (genetic algorithm), neuroevolution (NEAT) and deep reinforcement learning (PPO).

### 14.2 Components

| Component | Responsibility | Public |
|---|---|---|
| `MemoryMap` | Loads `memory_map.yaml` (Phase 1, D01). Gives named access to the variables. | Yes |
| `DKLEmulator` | Wraps PyBoy. Checks the ROM hash. Loads save states. Advances frames. Reads memory through `MemoryMap`. | No |
| `GameState` | Immutable snapshot of all registry variables after one step | Yes |
| `ActionSet` | Defines the discrete actions and the hold time in frames | Yes |
| `StopConditions` | Applies the stop conditions S01 to S07 (Phase 1) | Yes |
| `ObservationBuilder` | Converts the emulator data to the agent input. Interface only. Phase 3 adds the implementations. | Yes |
| `RewardFunction` | Calculates the reward from two `GameState` values. Interface only. Phase 3 adds the implementations. | Yes |
| `Observer` | Receives events. Does not change the game. (Section 14.5) | Yes |
| `DKLEnv` | Gymnasium environment. Connects all components. | Yes |
| `run_sequence()` | Runs a full action list for open-loop agents | Yes |
| `WorkerPool` | Runs episodes in parallel processes (Section 14.7) | Yes |

### 14.3 Design rules

| Rule | Requirement |
|---|---|
| A01 | `DKLEnv` must not contain code for one agent type. |
| A02 | All memory reads go through `MemoryMap`. Do not write an address in the code. |
| A03 | Observers must not change the emulator state. Test T16 checks this. |
| A04 | The same save state and the same action list must give the same result. Test T13 checks this. |
| A05 | All parameters come from one configuration file. Do not use constants in the code for parameters. |
| A06 | Each run writes its configuration, the ROM hash and the code version (git commit) to the run folder. |
| A07 | The emulator renders the screen only when a component asks for it. `ObservationBuilder` and `Observer` declare `needs_screen`. |
| A08 | Phase 3 must add new observation types, reward functions, observers and agents without a change to the framework code. |
| A09 | The framework must work on Linux and macOS. |

### 14.4 Environment interface

| Item | Description |
|---|---|
| `DKLEnv(config, observation, reward, observers)` | Creates the environment |
| `reset(seed, options)` | Loads the save state. `options["save_state"]` can select a different save state. Returns the observation and `info`. |
| `step(action)` | Holds the action for the configured number of frames. Returns observation, reward, terminated, truncated, `info`. |
| `info["state"]` | The `GameState` after the step |
| `info["stop"]` | The stop condition ID, or null |
| `info["episode_context"]` | The `EpisodeContext` (Section 14.6). In the reset info and the final step info only. Not `info["episode"]`: Stable-Baselines3 uses that key. |
| `terminated` | True for S01 to S05 |
| `truncated` | True for S06 and S07 |
| `close()` | Calls `close()` on all observers. Stops the emulator. |

Default action set (configurable):

| ID | Buttons |
|---|---|
| 0 | No button |
| 1 | RIGHT |
| 2 | RIGHT + B |
| 3 | RIGHT + A |
| 4 | RIGHT + B + A |
| 5 | LEFT |
| 6 | A |
| 7 | DOWN |

SELECT and START are never in the action set (Phase 1, rules R03 and R04).

### 14.5 Observer interface

| Method | Called |
|---|---|
| `on_episode_start(context, state)` | After `reset()` |
| `on_step(context, state, emulator_view)` | After each step. `emulator_view` gives read-only access to memory, tilemap and VRAM. |
| `on_episode_end(context, result)` | When the episode stops |
| `close()` | When the environment closes |
| `merge(parts)` (class method) | The worker pool calls this at the end to combine the data of all workers |
| `needs_screen` | Property. True if the observer needs the rendered screen. |

Phase 2 observers:

| Observer | Output |
|---|---|
| `BackgroundCapture` | Background files (Section 8) |
| `ReplayRecorder` | One Parquet file for each worker. One row each `record_every` emulator frames (default 4; 1 for tests). `capture_sprites` = false in Phase 2. |
| `MetricsWriter` | One Parquet part file for each batch of episodes (setup.md, Section 7) |

Replay row fields (same schema as Phase 3, Section 9.3; sprite fields are null in Phase 2): `experiment_id`, `generation`, `individual_id`, `episode_id`, `step`, `frame`, `map_id`, `x`, `y`, `camera_x`, `camera_y`, `kong`, `player_state`, `action`, `reward`, `stop`.
X and Y are world pixels. Store the 1/256-pixel values as well.

### 14.6 Episode context and result

`EpisodeContext` identifies each episode:

| Field | Contents |
|---|---|
| `experiment_id` | Name of the run |
| `worker_id` | Number of the worker process |
| `episode_id` | Unique number in the experiment |
| `generation` | Generation number. Null for agents without generations. |
| `individual_id` | Individual or genome ID. Null for agents without a population. |
| `checkpoint` | Policy checkpoint ID. Null for agents without checkpoints. |
| `save_state` | Name of the start save state |
| `seed` | Seed |

`EpisodeResult` records the outcome:

| Field | Contents |
|---|---|
| `stop` | Stop condition ID |
| `steps`, `frames` | Episode length |
| `max_x` | Maximum world X |
| `final_x`, `final_y` | Position at the stop |
| `total_reward` | Sum of the rewards |
| `success` | True for S05 |

The worker pool writes all results to `runs/<experiment_id>/episodes.parquet`.

### 14.7 Worker pool

1. The pool starts N worker processes. N is a parameter.
2. Each worker has its own `DKLEnv` and its own observers.
3. The agent sends jobs to the pool. A job is an `EpisodeContext` plus one of these:
   - An action list (open-loop agents).
   - A policy that the worker can call (NEAT, PPO evaluation).
4. The pool returns one `EpisodeResult` for each job, in the order of the jobs.
5. At the end, the pool calls `merge()` for each observer type.

Note: PPO training with Stable-Baselines3 uses its own vector environment. `DKLEnv` must also work in `SubprocVecEnv`. The observers then run in the subprocesses. The merge step at the end is the same.

### 14.8 Run folder

```
runs/<experiment_id>/
  config.yaml           configuration copy
  run.json              ROM hash, git commit, start and end time
  episodes.parquet      episode results
  trajectories/
    worker_00.parquet
    worker_01.parquet
backgrounds/            shared for all runs (Section 8)
  map_01/
```

## 15. Open items

| ID | Item | Action |
|---|---|---|
| O01 | Does DKL use the window layer for the HUD? | Find out in Phase 2 test T01. Update rule C02. |
| O02 | Does the camera have a fixed vertical position in horizontal levels? | Record V09 in Mode H. |
| O03 | Which tiles are animated in each theme? | Use the conflict map. Optionally mark these tiles in `meta.json`. |
| O04 | Does a RAM write to V04 and V05 move the Kong correctly? | Answered in Phase 1: yes. The camera follows. Move in steps of about 40 px, or object spawns are skipped. |
