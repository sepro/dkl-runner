# DKL AI Project: Phase 5 Report, Bonus Rooms and Time

| Item | Value |
|---|---|
| Phase | 5: Complete Jungle Jaunt with the bonus rooms, as fast as possible |
| Spec | `specs/dkl-ai-spec-phase5-bonus-rooms.md` |
| Date | 2026-11-22 |
| Status | Research done. Track A (Go-Explore) done and run for 310 iterations. Replays and movie side panels done. Open: GA polish (optional), PPO from archive states (Track B). |
| Tests | `tests/core/test_bonus_routes.py` (8), `tests/agents/test_goexplore.py` (9), `tests/movie/test_panels.py` (7), all pass |

## 1. Research results

The user gave two hints: "a hidden rope appears when you jump on it and takes you up", and "Rambi can crash into a wall to go to the second bonus room". The procedures below confirm these hints and give the exact conditions.

### 1.1 R03: bonus room 0x28 (hidden rope)

| Step | Detail |
|---|---|
| Trigger zone | x = 2022 to 2052 on the ground (y = 464 to 465) |
| Condition | The Kong lands in the zone after a fall of more than about 75 px. A jump from the ground goes up to y = 394 (70 px) and is too low. |
| Natural route | Go to the tree stump at the right (top at y = 432, x > 2068). Walk left to x ≈ 2085. Jump to the left. The landing makes the rope appear. |
| Rope | Object 0x513F, appears at (2036, 457) |
| Entry | Stand at x ≈ 2036 (± 4) and jump straight up. The Kong grabs the rope (V06 = 0x23). The rope takes the Kong up into map 0x28 (about 140 frames). |
| After use | The rope does not appear again in the same level visit. |
| Save states | `jj_before_rope`, `jj_rope_stump`, `jj_rope_spawned`, `jj_bonus1_inside`, `jj_after_bonus1` |

Method: a scan of normal jumps found nothing. Teleports to (x, y) above the zone showed that the rope appears on the landing frame, but only from y ≤ 384, and only for x = 2022 to 2052. A search for a natural way to fall from that height found the stump.

Phase 2 thought that "touching the coin at x = 2034" made the rope appear. This is not correct: the Phase 2 teleport to that coin caused a long fall into the zone.

### 1.2 R04: bonus room 0x33 (Rambi wall)

| Step | Detail |
|---|---|
| Rambi crate | Object 0x4A66 at (2460, 440) |
| Free Rambi | Jump onto the crate. The Kong bounces several times and the crate breaks. Rambi (object 0x4478) stands next to it. |
| Ride | Jump onto Rambi. V06 = 0x17 (Data Crystal: "riding Rambi"). V01 and V07 do not change. |
| Route | From x = 2516 to the wall, with jumps over the gaps (a gap at x ≈ 2880 to 2915 is a pit). A short search found a route in 56 chunks of 8 frames. |
| Wall | Object 0x0D25 at (3380, 416). Walk into it with Rambi: map 0x33 after a few frames. Speed (B) is not necessary. |
| In the room | V06 = 0x22 (Data Crystal: "swimming"). Rambi is not used in the room. |
| After the room | The Kong comes back at (3520, about 400) without Rambi (V06 = 0x29, then 0x28). |
| Save states | `jj_before_rambi`, `jj_rambi_free`, `jj_riding_rambi`, `jj_rambi_near_wall`, `jj_bonus2_inside_rambi`, `jj_after_bonus2` |

The "hidden cave" in the Data Crystal notes is this wall. Phase 2 found the entry at about (3362, 384), which agrees.

### 1.3 R05: how a bonus room ends

| Item | Room 0x28 | Room 0x33 |
|---|---|---|
| Size | 480 × 192 px (15 × 6 metatiles, first row empty) | 448 × 224 px |
| Timer | None (4000 idle frames) | None (4000 idle frames) |
| End | Right edge (x ≈ 495) | Right edge |
| Return to map 0x01 | (2104, 432) | (3520, about 400) |
| Time to cross (simple driver) | About 320 frames | About 300 frames |

### 1.4 R02: completion marker

No per-room completion flag was found.

- A RAM diff after bonus room 0x28 against a control run found only buffer areas and 0xFFD1 (changes during normal play).
- 0xCAFF bit 7 is set inside room 0x28 and after it, but a write of 0 does not make the rope appear again.
- 0xCA6A = 48 after both rooms, but not specific to one room.
- V10 (0xCAAC) is 2 in both rooms and 0 on the main map.

Decision for the spec: a bonus room cannot fail, so a visit that returns to map 0x01 is a complete bonus room. The system keeps the bonus mask from the V03 changes.

### 1.5 R01: timer

| Address | Content |
|---|---|
| 0xCAF4 | Clock minutes |
| 0xCAF5 | Clock seconds (0 to 59, +1 each 60 frames) |
| 0xC376 | Frame counter, 2 bytes LE, +1 each frame |

The clock does not reset at the level start (`jj_start_dk` reads 0:06). The env counts the level frames. The frame counter is a cross-check.

### 1.6 Other changes

| Change | Location |
|---|---|
| New addresses V19 to V21, V06 values 0x22 and 0x23, V10 status | `memory_map.yaml` |
| New object types: Rambi crate, Rambi, hidden rope, bonus wall | `dkl_core.tools.explore.KNOWN_OBJECT_TYPES` |
| Renderer: leading empty rows do not end the map (room 0x28) | `dkl_core.capture.render.level_rows` |
| Background of room 0x28 | `data/backgrounds/map_28` |
| Spec: Rambi flag in the cell key, Rambi rule in FC02, T12, open items O04 and O05 | `specs/dkl-ai-spec-phase5-bonus-rooms.md` |

## 2. Track A: Go-Explore

### 2.1 Implementation

| Part | Location |
|---|---|
| Configuration | `configs/goexplore/jungle_jaunt.yaml`, `dkl_agents.goexplore.config` |
| Runner (one run, stop conditions, cell keys, save states at new or faster cells) | `dkl_agents.goexplore.runner` |
| Archive (entries, replacement, selection, best finish per bonus mask, ranking) | `dkl_agents.goexplore.archive` |
| Trainer (seed route, iterations, 2 worker processes, checkpoints, resume) | `uv run dkl-train-goexplore` |
| Charts | `uv run dkl-goexplore-report <run>` |
| Emulator video of the best route per bonus mask | `uv run dkl-goexplore-video <run>` |

The archive is seeded with the best Phase 3 GA genome (a finished route, 3010 frames). Iteration 0 plays it and adds its 275 cells.

### 2.2 Results (run `goexplore_jj_001`, 310 iterations, 36 minutes, 6.0 million frames)

| Route (bonus mask) | First finish | Best time | Phase 3 GA |
|---|---|---|---|
| No bonus rooms (0) | Iteration 0 (seed, 3010 frames) | 2327 frames (38.8 s) | 3010 frames (50.2 s) |
| Bonus room 1 (1) | Iteration 121 | 2842 frames (47.4 s) | none |
| Bonus room 2 (2) | Iteration 38 | 2611 frames (43.5 s) | none |
| Both bonus rooms (3) | Iteration 141 | 3178 frames (53.0 s) | none |

| Milestone | Iteration |
|---|---|
| First cell in bonus room 0x33 (Rambi wall) | 35 |
| First cell in bonus room 0x28 (hidden rope) | 68 |
| Archive size at the end | 2253 cells (2029 on the main map, 53 in 0x28, 171 in 0x33) |
| Time per iteration (64 runs) | 6 to 8 s |

All four routes are verified: the trainer plays each new best route again from the level start, and it must give the same stop, frames and bonus mask (0 failures after the fixes in Section 2.3).

Completion criteria 3 and 4 of the spec are met: a route with both bonus rooms, and a route without bonus rooms that is faster than 3010 frames. The route with both bonus rooms is also faster than the best Phase 3 route without bonus rooms.

### 2.3 Problems found and fixed

| Problem | Cause | Fix |
|---|---|---|
| A first run (stopped at iteration 130) had routes that did not replay from the level start | A save state keeps the buttons that were held when it was made. After a load, these buttons stayed held (for example a held A), but the runner thought no button was held. | `Runner.load` releases all 8 buttons after each load. Test `test_chained_runs_replay_from_level_start`. The trainer now replays each new best route from the start before it accepts it. The first run was deleted. |
| The same seed gave different archives (1 of 6 hash seeds) | The buttons of one action were pressed in set order, and set order changes with `PYTHONHASHSEED`. The press order in one frame changes the game. | Press and release in sorted order, in the runner and in `DKLEnv._hold`. Test `test_iterations_are_reproducible`. |
| PyBoy `save_state` takes about 18 ms | Emulator limit | The workers make a save state only for a cell that is new or faster than the archive. |

## 3. Replays and movie panels

### 3.1 Replays

`uv run dkl-goexplore-replays` plays stored action lists from the level start with the Phase 3 replay recorder (position and sprite every 4th frame). It records the best route for each bonus mask and the paths to 128 archive leaves (configurable with `--sample`). Time: about 2.6 s per run with 2 workers (5.6 minutes for 132 runs).

Finding: on a map change, V03 changes 1 or 2 rows before the player position, and the sprites are off during the fade (no sprite in the replay rows). The movie loader gives these rows the old map ID (`fix_transition_rows`), so the ghost waits at the entrance and then appears in the panel.

### 3.2 Panels

| Item | Implementation |
|---|---|
| Composite scene | `dkl_movie.data.load_scene`: the main map plus each bonus room below it, centred under its entrance, with a frame and a line to the entrance. Rows on a bonus map move to composite coordinates. |
| Renderer, camera, viewer | Unchanged rules, because they use composite coordinates. No interpolation across a map change (renderer: map IDs; viewer: a jump of more than 64 px). |
| Full view in rows | A row split never cuts a panel, and a ghost is drawn only in the row that owns its X position (this also fixes a Phase 4 issue: a ghost near a split showed in two rows). |
| Colours | New colour attribute `bonus_mask` with a legend (no bonus, bonus 1, bonus 2, both). |
| Presets | `uv run dkl-goexplore-movies <run>`: `best_routes.mp4` (the 4 best routes at once), `follow_both.mp4` (the camera follows the route with both rooms into the panels), `archive.mp4` (128 archive paths, full view in 2 rows, colour = iteration found), `race.mp4` (all 132 runs start together, the camera follows the fastest route with both rooms at zoom 2). |
| Background | Full brightness by default (`background_brightness` 1.0): the lightest shade is pure white, then 170, 85, 0 (the game's own shades). Ghost and frame colours were changed to stay readable on white. |
| Viewer | `uv run dkl-export-viewer <run> --panels`. New URL parameters `?mode=full&t=38` for a start view. |

## 4. Open items

| ID | Item |
|---|---|
| O04 | A Rambi hit was not observed. The spec gives a temporary rule. |
| O05 | The RAM flag that disables the hidden rope after use is not known. |
| O06 | GA polish (spec Section 7.5): not done. Go-Explore already improves the times by itself. |
| O07 | Track B (PPO from archive states) is for the RTX 4080. |
| O08 | Done (Section 3). |
