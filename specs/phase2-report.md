# DKL AI Project: Phase 2 Report, Background Capture and Agent Play Framework

| Item | Value |
|---|---|
| Phase | 2: Capture the level background, build the agent play framework |
| Date | 2026-11-22 |
| Status | Complete, except bonus room 0x28 (open item O01) |
| Tests | 50 pass (`uv run pytest`) |

## 1. Results

| Deliverable | Status | Location |
|---|---|---|
| D01 Agent play framework | Done | `dkl_core.env` (`DKLEnv`, `run_sequence`, `WorkerPool`, `GameState`, `ActionSet`, `StopConditions`, `Observer`, configs) |
| D02 Capture observer | Done | `dkl_core.observers.background` (`BackgroundCapture`), `dkl_core.capture.canvas`, `dkl_core.capture.reader` |
| D03 Replay recorder | Done (merged, see Section 4) | `dkl_core.observers.replay` (`ReplayRecorder`, `EpisodeLog`) |
| D04 Mode H | Done (not run here: needs a display) | `uv run dkl-play` |
| D05 Mode T | Done | `uv run dkl-sweep` |
| D06 Random agent | Done | `uv run dkl-random-agent configs/capture/random_agent.yaml` |
| D07 Configuration | Done | `dkl_core.env.config` (Pydantic), `configs/capture/random_agent.yaml` |
| D08 Tests | Done | `tests/core/test_canvas.py`, `test_capture.py`, `test_framework.py` |
| D09 Backgrounds | Map 0x01 and 0x33 done, 0x28 open | `data/backgrounds/map_01`, `map_33` |
| New: level renderer | Done | `uv run dkl-render --state <save state>` |

## 2. Main finding: the background can be rendered ahead of time

The full level background does not need exploration. `dkl-render` builds it from game data in less than one second:

| Source | Location |
|---|---|
| Metatile map (decompressed by the game) | RAM 0xCC00, one byte per 32 x 32 px metatile |
| Map width | ROM 0x31DD4 + map ID (124 for Jungle Jaunt) |
| Map height | Not stored. The map ends at the first all-zero row (14 rows for Jungle Jaunt). |
| Metatile to tile table | Jungle Jaunt: ROM 0x7082 (16 lists of 256 bytes). Found from the per-map pointer, then verified against all tiles on screen. |
| Tile patterns | VRAM (signed 0x8800 mode on Jungle Jaunt) |
| World position | Metatile (column, row) covers world x = 32 + 32 × column, y = 32 + 32 × row |

Verification: a full teleport sweep agrees with the render on 100% of 21,385 tiles. A 4-worker random-agent run merged with 0 conflicts.

| Map | Size | Tiles |
|---|---|---|
| 0x01 Jungle Jaunt | 3968 x 448 px | 27,776 |
| 0x33 Jungle Jaunt bonus #2 | 448 x 224 px | 1,568 |

The gameplay capture stays useful: it checks the render, and it can capture maps that the renderer cannot (if any).

## 3. Capture findings

| Finding | Effect |
|---|---|
| HUD is the window layer from scanline 127 (WY = 127, WX = 7) | Visible level area = rows 0 to 126 |
| PyBoy's screen image is one frame behind the scroll registers and the RAM camera | Compare captures with the previous frame's camera. The capture itself (VRAM) is correct. |
| When the camera moves more than 2 px in a frame, new rows and columns are not always streamed yet | Rule F06 is now "capture only if the camera moved 2 px or less", not 16 px |
| Sweep speed 4 px/frame: 97.9% correct pixels. 2 px/frame: 100%. | Sweep speed is 2 px/frame |
| The camera has vertical limits that change along the level. Below the lowest camera position the Kong dies like in a pit. | The sweep goes down per column until the camera stops following |
| About 23% of the map is never shown by the camera (deep underground, sky above the top limit) | Gameplay capture cannot reach 99% of the full map. The 99% criterion applies to the render. |
| The sweep can fall into a bonus room | The sweep treats a map change like a death: it restores the checkpoint |

## 4. Framework notes

| Item | Note |
|---|---|
| Merged recorder | `ReplayRecorder` replaces the trajectory logger (setup.md, Section 5). Phase 2 runs it without sprites. |
| Episode info | `info["episode"]` is in the reset info and the final step info only. Per-step info must be identical for equal seeds (Gymnasium checker). |
| Held buttons | `DKLEnv` sends only button changes. A held A across steps is one jump, not repeated jumps. |
| Throughput | 510 steps/s at frame skip 4 in the cloud sandbox. PyBoy alone runs ~2300 frames/s there, so the framework overhead is small. Measure T19 on the Ryzen. |
| Worker pool | `spawn` processes. Results in job order. Observer parts are merged once per observer type at close. |

## 5. Jungle Jaunt facts found in Phase 2

| Item | Value |
|---|---|
| Bonus room #2 (0x33) entry | Around (3362, 384), below the main path. Save state `jj_bonus2_inside`. |
| Bonus room #1 (0x28) | Hidden rope 7 at (2036, 468) leads to it (ROM table 0xBB0F). Touching the coin at x = 2034 spawns object 0x513F at (2036, 423). The way in is not found yet. |
| Return from bonus #1 | (2103, 368), state 0x29 (from the hidden rope table) |

## 6. Spec changes made

| Spec | Change |
|---|---|
| Phase 2, Section 5 | Added 5.5: ahead-of-time render as the primary background source |
| Phase 2, Section 6 | F06: 2 px, not 16 px |
| Phase 2, Section 10.3 | Sweep speed 2 px/frame, column-wise, stop at the camera limits, restore on a map change |
| Phase 2, Section 11 | T08 and T09: 99% applies to the render; the sweep must agree 100% with the render |

## 7. Open items

| ID | Item | Action |
|---|---|---|
| O01 | Bonus room 0x28 | Find how the hidden rope at x = 2036 takes the Kong in. Then `dkl-render --state <inside state>`. |
| O02 | Mode H | Test `dkl-play` in the noVNC desktop |
| O03 | Throughput on the Ryzen | Run `uv run pytest -s -k throughput` and record the value |
| O04 | Animated tiles | No conflicts seen on Jungle Jaunt. Check the temple (torches) and ship levels in Phase 6. |
