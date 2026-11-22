# DKL AI Project: Phase 5 Specification, Bonus Rooms and Time on Jungle Jaunt

| Item | Value |
|---|---|
| Project | AI agent for Donkey Kong Land (Game Boy, 1995) |
| Phase | 5: Complete Jungle Jaunt with the bonus rooms, as fast as possible |
| Writing standard | ASD-STE100 (Simplified Technical English) |
| Prerequisites | Phases 1 to 4. Results: `specs/phase1-report.md`, `specs/phase2-report.md`, `specs/phase3-4-report.md` |
| Next phase | Phase 6 (more levels), `specs/future_spec.md` |
| Status | Research done. Track A (Go-Explore), replays and movie side panels implemented. Completion criteria 1 to 5 met. Open: Track B (PPO), GA polish. Results: `specs/phase5-report.md`. |

## 1. Purpose

This specification defines Phase 5. In Phase 5 the agent:

1. Completes Jungle Jaunt (map 0x01).
2. Goes into the two bonus rooms (maps 0x28 and 0x33) and comes back.
3. Does this in the lowest possible time.

Phase 3 showed two problems that Phase 5 must solve:

- A GA with fixed timed inputs cannot find side paths. Random play almost never goes into a bonus room and back.
- A GA with fixed timed inputs cannot make a route faster. A change of one hold time moves all later inputs in time, and the later inputs then miss (Phase 3/4 report, Section 3.5).

Phase 5 uses Go-Explore to solve both problems.

## 2. Scope

Phase 5 includes:

- Research tasks R01 to R05 (Section 5).
- Track A: Go-Explore with the GA from Phase 3 (runs in the sandbox).
- Track B: PPO that starts from Go-Explore save states (runs on the RTX 4080).
- New stop conditions, a cell definition, and a lexicographic ranking.
- The background of bonus room 0x28.
- Side panels for the bonus rooms in the movie tool.

Phase 5 does not include:

- Other levels (Phase 6).
- The hidden cave of map 0x01, if R04 shows that it is not a bonus room.
- A general agent (Phase 7).

## 3. Definitions

| Term | Definition |
|---|---|
| Cell | A small area of a map, plus some progress flags. Section 7.1 gives the key. |
| Archive | The set of all cells found. Each cell has one entry: the best way found to get there. |
| Entry | The data for one cell: an action list from the level start, a save state, a score, and counters (Section 7.2). |
| Exploration run | A run that starts from the save state of one entry and plays new actions. |
| Iteration | One batch of exploration runs. It replaces "generation" in the movie tool for Track A. |
| Level frames | The number of frames from the first frame of control at the level start to S05. |
| Bonus visit | The Kong goes into a bonus map and comes back to map 0x01. |
| Bonus complete | A bonus visit. R02 found no completion marker, and a bonus room has no timer and no fail condition (R05). Thus a visit that returns to map 0x01 is a complete bonus room. |
| Bonus mask | 2 bits: bit 0 = bonus 0x28 complete, bit 1 = bonus 0x33 complete. |

## 4. Fixed conditions

| ID | Condition |
|---|---|
| FC01 | The level is Jungle Jaunt. The allowed maps are 0x01, 0x28 and 0x33. |
| FC02 | Each run from the level start uses `jj_start_dk.state`. The active Kong is Donkey Kong. There is no partner. The agent can ride Rambi (V06 = 0x17). |
| FC03 | Any damage stops the run (same as Phase 3). |
| FC04 | The action set is the default action set (Phase 2, Section 14.4). |
| FC05 | The emulator is deterministic. The same action list from the same save state always gives the same result. Go-Explore uses this: it does not need a "robustify" step. |
| FC06 | No scripted moves. The only hand-made data is the cell definition and the list of allowed maps. |

## 5. Research tasks

Status: done. The results are in `specs/phase5-report.md`, Section 1, and in the table below. Regression tests: `tests/core/test_bonus_routes.py`.

| ID | Result |
|---|---|
| R01 | The in-game clock is at 0xCAF4 (minutes) and 0xCAF5 (seconds). It does not reset at the level start. A free-running frame counter is at 0xC376 (2 bytes). The env counts the level frames. Use 0xC376 as a cross-check. |
| R02 | No completion marker found. The game remembers that the hidden rope was used (the rope does not appear again), but the location of this flag is not known. V10 (0xCAAC) is 2 in a bonus room and 0 on the main map. |
| R03 | Bonus room 0x28: the hidden rope appears only after a high landing at x = 2022 to 2052 (fall of more than about 75 px). A jump from the ground is too low. A jump to the left from the tree stump (x ≈ 2085) is sufficient. Then a jump straight up at x ≈ 2036 grabs the rope (V06 = 0x23), and the rope takes the Kong into the room. |
| R04 | The "hidden cave" is bonus room 0x33. Break the Rambi crate (object 0x4A66, x = 2460) with jumps, jump onto Rambi (object 0x4478), ride to the wall (object 0x0D25, x ≈ 3380) and walk into it. Rambi is lost after the room. |
| R05 | No timer (2000 to 4000 idle frames do not end a room). The room ends at its right edge. Return positions: (2104, 432) after 0x28, (3520, about 400) after 0x33. In room 0x33 the Kong swims (V06 = 0x22). |

The original task list follows.

Do these tasks first. Use the Phase 1 tools (`dkl-watch`, `dkl-scan`, `dkl-diff`, `dkl-ramsearch`). Write the results to `specs/phase5-report.md` and add the verified addresses to `memory_map.yaml`.

| ID | Task | Method | Result needed |
|---|---|---|---|
| R01 | Is there a level timer in RAM? | Search for a value that increases by 1 for each frame (or each second) while the Kong is on map 0x01, and stops during pause. | An address, or "no timer: the system counts the frames". |
| R02 | How does the game mark a completed bonus room? | Use `jj_bonus2_inside`. Complete the room. Compare RAM before entry, after entry and after the return. Look for a value that stays changed. | An address and a value for each bonus room, or "no marker". |
| R03 | How does the Kong go into bonus room 0x28? | Hidden rope 7 at (2036, 468). Touching the coin at x = 2034 spawns object 0x513F at (2036, 423). Find the input that takes the Kong in. Make the save state `jj_bonus1_inside`. | A save state and a human-readable route. Use it only for tests and the background. The agent must find it itself (FC06). |
| R04 | Where does the hidden cave of map 0x01 go? | Data Crystal notes. Find the entry. Read V03 after the entry. | "Bonus 0x28", "bonus 0x33", or a new map ID. |
| R05 | How does a bonus room end? | Look at both rooms: time limit, exit barrel, or completion of a task. | The end rule and the RAM value that shows it. |

## 6. Stop conditions

Phase 5 keeps S01 to S07 from Phase 3. These changes apply:

| ID | Phase 3 | Phase 5 |
|---|---|---|
| S06 | No new max X for 300 frames | No new cell (new to this run) for 300 frames. Max X does not increase in a bonus room. |
| S08 | Any map that is not 0x01 stops the run | Only a map that is not 0x01, 0x28 or 0x33 stops the run. Result: "Fail: map". |
| S11 (new) | None | Exploration budget: the exploration run played its number of actions (Section 7.4). Result: "Budget". This is not a fail. |

Notes:

- A change to map 0x28 or 0x33 is a normal event. Record it in the replay frames (Section 10).
- On a return to map 0x01, the Kong appears at the return position from the SpawnInfo table (0x4BED3). Record the entry and the exit position for each bonus visit.

## 7. Track A: Go-Explore with the GA

### 7.1 Cell key

Cell key = (map ID, X / cell width, Y / cell height, bonus mask, carry flag, Rambi flag)

| Field | Value |
|---|---|
| Map ID | V03 (0x01, 0x28 or 0x33) |
| Cell width, cell height | 32 px, 32 px (one metatile). Configurable. |
| Bonus mask | Section 3 |
| Carry flag | 1 if V06 = 0x24 (the Kong carries an object), else 0. The DK barrel and some routes need this. |
| Rambi flag | 1 if V06 = 0x17 (the Kong rides Rambi), else 0. Bonus room 0x33 needs Rambi, so a position with Rambi and the same position without Rambi must be two cells. |

Notes:

- The bonus mask is in the key. Thus the same position before and after a bonus room is two different cells. This lets the archive keep a route that went into a bonus room, even if it is slower.
- Do not add more fields than this. A large key makes too many cells.

### 7.2 Archive entry

| Field | Content |
|---|---|
| `actions` | The action list (genes) from the level start to the first frame in the cell |
| `state` | A save state at the first frame in the cell (bytes, in memory; on disk at each checkpoint) |
| `frames` | Level frames at arrival |
| `bonus_mask` | From the key |
| `times_chosen` | Number of exploration runs that started from this entry |
| `times_seen` | Number of runs that went through this cell |
| `found_iteration` | The iteration that found the cell |
| `parent` | The key of the entry that the exploration run started from |

### 7.3 Entry replacement

A run that reaches a cell replaces the entry if it arrives with lower `frames`. The bonus mask is part of the key, so two runs in the same cell always have the same bonus mask.

When an entry is replaced, set `times_chosen` to 0. A faster entry must get new exploration.

Note: this rule makes the routes faster automatically. A faster way to a cell replaces the slower way, and all later cells are found again from the faster entry. This is the solution to the time problem of Phase 3.

### 7.4 Exploration procedure

1. Start: run 1 exploration run from the level start. Add each cell it reaches.
2. Select an entry. The weight of an entry is `1 / sqrt(times_chosen + 1)`. Add a weight bonus (default × 3) for entries at the front: cells that found a new cell in the last 5 iterations.
3. Restore the save state of the entry.
4. Play random genes (action, hold 2 to 16 frames) for a budget of 50 genes. Use action repeat: with a probability of 0.9, keep the previous action.
5. After each frame, read the cell key. Update the archive (Section 7.3).
6. Stop the run at a stop condition or at the budget (S11).
7. Run a batch of 64 exploration runs (one iteration) on the worker pool. Merge the archive updates after the batch, in a fixed order, so the result is reproducible.

### 7.5 GA polish (optional)

The GA from Phase 3 can make the best route faster.

1. Take the action list of the best S05 entry (Section 7.6) as the seed.
2. Run the Phase 3 GA with the Phase 5 ranking (Section 7.6) and with the random focus window.
3. Add each cell that the GA runs reach to the archive. Then the archive gets the time savings.
4. Stop the polish after 50 generations without a new best.

### 7.6 Ranking

Rank the runs that reach S05 in this order:

1. Level complete (S05).
2. Number of bonus rooms complete (bits in the bonus mask).
3. Lowest level frames.

Implement the ranking as a sort key, not as one number. For the charts, also store a single score: `score = 100 000 × complete + 10 000 × bonus count - level frames`.

The best route is the S05 entry with the highest rank.

### 7.7 Configuration

All values in this section are in `configs/goexplore/jungle_jaunt.yaml` (Pydantic model `GoExploreConfig`).

## 8. Track B: PPO from archive states

This track runs on the RTX 4080. It starts after Track A has an archive with at least one S05 entry.

| Item | Value |
|---|---|
| Start state | At each reset, select an archive entry. 50%: the level start. 50%: an entry with the weight from Section 7.4. |
| Observation | O2 pixels (Phase 3) plus a vector: map ID (one-hot, 3 values), bonus mask (2 values), carry flag. Policy: `MultiInputPolicy`. |
| Reward | Progress: +1 for each new cell in this run. Bonus: +20 for a new bit in the bonus mask. Finish: +50 + 0.01 × (10 000 - level frames). Damage: -10. Time: -0.01 for each step. |
| Evaluation | Each 250 000 steps: 32 runs from the level start only. Record them with the replay recorder. |
| Comparison | The report compares the best PPO route with the best Track A route: completion, bonus count, level frames. |

## 9. Background

| Rule | Requirement |
|---|---|
| B01 | Render map 0x28 with `dkl-render --state jj_bonus1_inside` (needs R03). |
| B02 | Map 0x01 and map 0x33 are already done (Phase 2). |
| B03 | The movie tool must load all three maps before it starts. |

## 10. Replay recording

Implementation note: the replays are recorded after training (`dkl-goexplore-replays`), not as segments during training. Each archive entry keeps its full action list, and a replay from the level start gives the same frames (FC05, T05). Thus whole runs are recorded, and the Phase 4 loader reads them without a segment rebuild. The table below was the first design; the "Segments" and "Retention" rows are replaced by this procedure:

1. Record the best route for each bonus mask (`best/replays`, `individual_id` = bonus mask).
2. Record the paths to a sample of archive leaves (entries that are no other entry's parent), spread over the iterations (`replays`, `generation` = the iteration that found the cell, `individual_id` = 1000 + index).
3. Write one summary row per run to `actions/gen_all.parquet` (score, stop, bonus mask).

Changes to the Phase 3 replay data:

| Item | Change |
|---|---|
| Replay frames | Add `map_id` (uint8) and `bonus_mask` (uint8) to each frame. |
| Segments | An exploration run starts in the middle of the level. Store it as a segment with `parent_entry` and `start_frame`. The movie loader makes the full path: the path of the parent entry, then the segment. |
| Retention | Record all segments of the first 20 iterations. After that, record only the segments that add or replace an entry. Always record the full path of each new best route. |
| Episode record | Add `level_frames`, `bonus_mask`, `bonus_visits` (a list of map ID, entry frame, exit frame, entry position, exit position). |

## 11. Movie tool

### 11.1 Side panels

1. Show each bonus room as a panel next to the main map. Default position: below the main map, under its entry point.
2. Draw a thin line from each panel to its entry point on the main map.
3. When a ghost goes into a bonus room, draw it in the panel. When it comes back, draw it on the main map at the return position.
4. The panel uses the same scale as the main map.

### 11.2 Camera

| Mode | Behaviour |
|---|---|
| `full` | The main map and all panels are visible. |
| `follow` | The camera follows the agent into a panel and back. Use a short pan (default 30 frames) between the two positions. |
| `leader` | The leader is the run with the highest rank (Section 7.6) at this frame. |

### 11.3 Colours and presets

| Item | Value |
|---|---|
| Colour by | Iteration (Track A), checkpoint (Track B), or bonus count |
| `archive_growth` preset | One frame for each iteration: all cells in the archive as small squares, coloured by `found_iteration`. |
| `best_route` preset | The full path of the best route, with the level frames counter. |
| `best_compilation` preset | Same as Phase 4: only routes that set a new best rank. |

The browser viewer gets the same panels and modes.

## 12. Tests

| ID | Test | Pass criterion |
|---|---|---|
| T01 | Allowed map change | From `jj_bonus2_inside`, play until the Kong comes back. The run does not stop. The replay frames have map 0x33, then 0x01. |
| T02 | Other map | Write a map ID that is not allowed (test only). The run stops with S08 "Fail: map". |
| T03 | Cell key | 5 hand-made states give the expected keys. A carry and a bonus visit change the key. |
| T04 | Entry replacement | Two action lists reach the same cell. The faster one stays. `times_chosen` of a replaced entry is 0. |
| T05 | Determinism | Play the action list of 10 entries from the level start. Each one reaches its cell at the stored frame. |
| T06 | Save state | Restore the save state of 10 entries. The cell key and the position are equal to the stored values. |
| T07 | Reproducible iteration | Run 2 iterations twice with the same seed. The archives are equal. |
| T08 | Ranking | 4 hand-made results sort in the order of Section 7.6. |
| T09 | Replay jobs | Leaves are the ends of lines of exploration; best routes and archive paths have unique (generation, individual_id) keys (`tests/movie/test_panels.py`). |
| T10 | Side panel | Render one frame with a ghost in bonus room 0x33. The ghost is in the panel, not on the main map. |
| T11 | Bonus mask | From `jj_bonus2_inside_rambi`, go to the right edge of the room. Bit 1 of the bonus mask is set after the return to map 0x01. |
| T12 | Research facts | `tests/core/test_bonus_routes.py` passes (rope, Rambi wall, room exits, no timer, frame counter). |

## 13. Deliverables

| ID | Deliverable | Format |
|---|---|---|
| D01 | Research results R01 to R05, new addresses | `specs/phase5-report.md`, `memory_map.yaml` |
| D02 | Save state `jj_bonus1_inside` and background of map 0x28 | `data/states`, `data/backgrounds/map_28` |
| D03 | Go-Explore module and CLI | `dkl_agents.goexplore`, `uv run dkl-train-goexplore` |
| D04 | GA polish with the Phase 5 ranking | `dkl_agents.ga` |
| D05 | PPO from archive states | `dkl_agents.ppo`, `configs/ppo/jungle_jaunt_bonus.yaml` |
| D06 | Replay segments and loader | `dkl_core.observers.replay`, `dkl_movie.data` |
| D07 | Side panels, camera changes and presets | `dkl_movie`, `apps/viewer` |
| D08 | Charts: archive size, cells for each map, best rank, level frames for each iteration | `uv run dkl-goexplore-report` |
| D09 | Tests T01 to T12 | pytest |
| D10 | Report: iterations to each milestone, best route, comparison with Phase 3 and with PPO | `specs/phase5-report.md` |

## 14. Completion criteria

Phase 5 is complete when all of these conditions are true:

1. Tests T01 to T12 pass.
2. R01 to R05 have a result in the report.
3. Track A finds a route that completes the level with both bonus rooms complete.
4. Track A finds a route without bonus rooms that is faster than the Phase 3 best (3010 frames).
5. The movie tool shows the best route with the side panels.

Target (not mandatory): the PPO agent completes the level with at least one bonus room from the level start.

## 15. Open items

| ID | Item | Action |
|---|---|---|
| O01 | Cell size | If the archive grows too large (more than 50 000 cells) or too slowly, change the cell size. |
| O02 | Two speed categories | Phase 5 keeps the best route for each bonus mask in the archive. The report can give the best time for "any %" (mask 0) and "100 %" (mask 3). |
| O04 | Rambi hit | Not seen yet: 300 random runs with Rambi near enemies did not end the ride (Rambi defeats the enemies it touches). Rule until a hit is observed: on map 0x01, a change of V06 from 0x17 to any other value stops the run with S03. The bonus room entry is not affected, because V03 changes to 0x33 on the same frame. |
| O05 | Rope flag | Find the RAM flag that disables the hidden rope after use. It is not necessary for Phase 5, because each run starts from the level start. |
| O03 | Phase 6 | The cell key and the allowed map list must come from a level table, not from code. |
