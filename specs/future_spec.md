# DKL AI Project: Future Phases (5 to 7)

| Item | Value |
|---|---|
| Status | Draft. Not ready for implementation. |
| Writing standard | ASD-STE100 (Simplified Technical English) |
| Purpose | Record the goals and the known changes for Phases 5, 6 and 7. Phases 1 to 4 must not block these changes. |

## Phase 5: Jungle Jaunt with bonus rooms, and time

Superseded by `specs/dkl-ai-spec-phase5-bonus-rooms.md` (Go-Explore). The text below is the first draft.

### Goal

The agent completes Jungle Jaunt (map 0x01) and finds the bonus rooms. The system records the time.

### Known bonus maps

| Map ID | Name |
|---|---|
| 0x28 | Jungle Jaunt bonus #1 |
| 0x33 | Jungle Jaunt bonus #2 |

Map 0x01 also has a hidden rope (hidden rope ID 0x07) and a hidden cave (Data Crystal notes). Find out if these lead to the bonus maps above.

### Changes

| Area | Change |
|---|---|
| Stop conditions | Remove S08. A map change to a bonus map is allowed. A map change to a map that is not 0x01, 0x28 or 0x33 stops the run. |
| Progress | Max X is not sufficient. The agent must go into a bonus room and back. Max X does not increase in that time. |
| Progress measure, option 1 | Route waypoints. Define an ordered list of waypoints by hand (map ID, area). The progress is the index of the last waypoint reached. |
| Progress measure, option 2 | Exploration. Count the new cells visited (map ID, X / 32, Y / 32). This is like the Pokémon Red project. |
| Progress measure, option 3 | Go-Explore. Keep an archive of the save states of new cells. Start new runs from these save states. |
| Bonus detection | V03 changes to 0x28 or 0x33. The return uses the SpawnInfo table (0x4BED3). Record the entry and the exit. |
| Bonus completion | Find out how the game marks a completed bonus room. Use tool T3 (Phase 1). |
| Time | Frames from the first frame after the level start to S05. Store it in `EpisodeResult` as `level_frames`. Option: also store the time in each bonus room. |
| Fitness | Lexicographic order: (1) level complete, (2) number of bonus rooms completed, (3) lowest `level_frames`. |
| Background | Capture the bonus maps (Phase 2 already supports more maps). |
| Replay frames | Add `map_id` to each replay frame. |
| Movie tool | Show the bonus rooms as separate panels, or show a ghost as "in bonus room" on the main map at the entry point. Decide in Phase 5. |

### Questions to answer

1. Does the game have a timer in RAM, or must the system count the frames?
2. Does a completed bonus room change a RAM value that the system can read?
3. Can the GA find a bonus room by chance, or does it need option 2 or 3?

## Phase 6: More levels

### Goal

Train agents on more levels with new mechanics. Each level has its own agent at first.

### Candidate levels

| Mechanic | Candidate maps (verify) | Notes |
|---|---|---|
| Snow, ice | 0x00 Freezing Fun | Theme 0x00 (snow). Slippery ground can change the physics. |
| Barrel cannons | 0x18 Arctic Barrel Arsenal, 0x19 Fast Barrel Blast, 0x1E Button Barrel Blast | Object type 0x31 (barrel cannon). The Kong does not walk. The timing of the A button is important. |
| Swimming | 0x04 Reef Rampage, 0x06 Nautilus Chase | Player state 0x22. Movement in all directions. No gravity in the normal way. |
| Vertical climbing | 0x0A Rope Ravine, 0x13 Mountain Mayhem | The agent must go up and sometimes left |
| Animal buddies | Levels with Rambi (state 0x17) or Expresso (state 0x16) | A buddy changes the controls and the hit rules |

### Changes

| Area | Change |
|---|---|
| Progress measure | X does not work for vertical and left movement. Use a distance along the path: calculate the shortest walkable path from each cell to the level end. Use the metatile map and the collision map (RLE, Data Crystal notes). The progress is the decrease of this distance. |
| Progress measure, fallback | Hand-made waypoints for each level |
| Action set | Make the action set configurable for each level. Swimming and climbing need UP, and LEFT combinations. |
| Stop conditions | Hit rules for animal buddies. A buddy hit can remove the buddy and not the Kong. |
| Tile classes | One tile class table for each theme (snow, coral, mountain, and others) |
| Observation | Add the player state to the observation. Swimming and climbing need a different behavior. |
| Background | Vertical levels need a camera Y. Phase 2 already records it. |
| Movie tool | CM1 for vertical levels: fit the level height, or use wrap in columns |
| Save states | One start save state for each level. The levels must be unlocked. Make the save states from a completed game file. |
| Experiments | One experiment for each level. A summary table of all levels. |

## Phase 7: A general agent

### Goal

One agent completes a level that it did not see during training.

### Method

| Item | Plan |
|---|---|
| Training set | Most levels of Phase 6 |
| Test set | 2 to 4 levels that the agent never sees during training. Select one level for each main mechanic. |
| Algorithm | PPO (Track B from Phase 3). Option: IMPALA or a recurrent policy (LSTM) for memory. |
| Observation | Must not contain level-specific data. Use pixels (O2) or tile classes with one shared class table (O1). Do not use the absolute X or the map ID. |
| Reward | Must work on an unseen level without hand-made data. Use the path distance from Phase 6. The system calculates it from the map data. |
| Exploration | Add a curiosity bonus (for example RND) for dead ends |
| Start variation | Random start delay, and random start positions. Make the start positions with save states at checkpoints or with the teleport method (Phase 2, Mode T). |
| Curriculum | Start with easy levels. Add harder levels when the success rate is more than a limit. |

### Evaluation

| Metric | Definition |
|---|---|
| Success rate | Percentage of runs that complete an unseen level |
| Progress | Path progress in percent on an unseen level |
| Generalization gap | Success rate on training levels minus success rate on test levels |
| Comparison | The Phase 6 agent of each level (a specialist) on the same level |

### Changes

| Area | Change |
|---|---|
| Framework | `DKLEnv` must select a random level and save state at each `reset()`. Phase 2 already supports `options["save_state"]`. |
| Worker pool | Mixed levels in one batch |
| Episode data | Add `level` to `EpisodeContext` and to the trajectory rows |
| Compute | Phase 7 needs much more compute than Phases 3 to 6. Plan a GPU and a long run time. |
| Movie tool | A movie of one agent on many levels at the same time (a grid of panels) |

## Rules for Phases 1 to 4 that support these phases

| Rule | Reason |
|---|---|
| Do not write an address in the code. Use `MemoryMap`. | New mechanics need new variables |
| Store `map_id` in all trajectory and replay data | Phase 5 and later use more maps |
| Keep the action set, the observation and the reward configurable | Phase 6 needs different settings for each level |
| Keep the progress measure in the reward function, not in the environment | Phase 5 and Phase 6 change the progress measure |
| Keep all background files for each map ID | All later phases need more maps |
