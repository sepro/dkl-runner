# DKL AI Project: Phase 1 Specification, Memory Map

| Item | Value |
|---|---|
| Project | AI agent for Donkey Kong Land (Game Boy, 1995) |
| Phase | 1: Map the RAM variables |
| Status | Complete. Results and all addresses: `specs/phase1-report.md`. The live registry is `memory_map.yaml`. |
| Writing standard | ASD-STE100 (Simplified Technical English) |
| Emulator | PyBoy (Python) |
| ROM | Donkey Kong Land (USA, Europe). Use a dump of your own cartridge. |

## 1. Purpose

This specification defines the RAM variables that the training system must read.
It also defines the tools and procedures that find the unknown addresses.
Phase 1 is complete when all "Required" variables have the status "Verified".

## 2. Scope

Phase 1 includes:

- The list of required and optional variables.
- The rules that select the Kong.
- The rules that stop an iteration.
- The tools that find and verify addresses.

Phase 1 does not include the agent, the reward function or the visualization.
These items are in later phases.

## 3. Definitions

| Term | Definition |
|---|---|
| Iteration | One attempt by the agent. It starts at a save state. It stops at a stop condition. |
| Active Kong | The Kong that the player controls. |
| Partner | The second Kong that follows the active Kong. |
| DK barrel | The barrel that releases a partner. |
| Hit | Contact with an enemy or a hazard that removes the active Kong. |
| World position | The position of the Kong in the level, in pixels. It is not the position on the screen. |
| Status: Known | A public source gives the address. Not yet tested on our ROM. |
| Status: Candidate | We think that the address is correct. It is not tested. |
| Status: Unknown | We must find the address with the tools in Section 7. |
| Status: Verified | The test in Section 8 shows that the address is correct. |

## 4. Variable registry

All addresses are in hexadecimal.
Multi-byte values: the byte order is not known. Make sure that you test both orders.

### 4.1 Required variables

| ID | Variable | Address | Size | Values | Status | Source |
|---|---|---|---|---|---|---|
| V01 | Active Kong | 0xC64E | 1 byte | 0x00 = Donkey Kong, 0x01 = Diddy Kong | Known | Data Crystal |
| V02 | Lives | 0xC66D | 1 byte | Number of lives | Known | Data Crystal |
| V03 | Location (level ID) | 0xC29A | 1 byte | 0x00 to 0x49. 0x01 = Jungle Jaunt. | Known | Data Crystal |
| V04 | Player X (world) | 0xC603 to 0xC605 | 3 bytes, little endian | 1/256 pixel | Verified | Phase 1 scan. Player structure at 0xC600. |
| V05 | Player Y (world) | 0xC606 to 0xC608 | 3 bytes, little endian | 1/256 pixel | Verified | Phase 1 scan |
| V06 | Player state | Unknown | 1 byte | 0x25 = dying, 0x1E = level end, 0x29 = jump | Unknown | Data Crystal notes give the values only |
| V07 | Partner present | Unknown | 1 byte (expected) | 0 = no partner, 1 = partner | Unknown | None |
| V08 | Camera X | Unknown | 2 bytes (expected) | Pixels | Unknown | None |
| V09 | Camera Y | Unknown | 2 bytes (expected) | Pixels | Unknown | None |

### 4.2 Optional variables

| ID | Variable | Address | Size | Status | Use |
|---|---|---|---|---|---|
| V10 | In bonus room | 0xCAAC | 1 byte | Known | 0x00 = not in a bonus room |
| V11 | Buttons pressed | 0xCA03 | 1 byte | Known | Make sure that the input is correct |
| V12 | Player X velocity | Unknown | Unknown | Unknown | Agent input |
| V13 | Player Y velocity | Unknown | Unknown | Unknown | Agent input |
| V14 | On ground | Unknown | 1 byte | Unknown | Agent input |
| V15 | Object table | 0xC000 to 0xC7FF | 8 x 0x100 bytes | Known | Enemy positions for the agent input |
| V16 | Level map | 0xCC00 and up | Variable | Known | Full level image (phase: visualization) |
| V17 | Hardware scroll | 0xFF43 (SCX), 0xFF42 (SCY) | 1 byte each | Known | Cross-check for V08 and V09 only. These values wrap at 256 pixels. |

### 4.3 Notes

- V04 and V05 are in the object table. The table has 8 structures of 0x100 bytes. X is at offset 0xB4 to 0xB6. Y is at offset 0xB7 to 0xB9. We think that the player is in slot 0. Make sure that this is correct.
- The player can be in a different slot after a switch of Kong. Test this.
- Do not use addresses from DKL2 or DKL3. These games use a different engine.

## 5. Kong selection rules

The agent must always control the same Kong in one experiment.

| Rule | Requirement |
|---|---|
| R01 | The experiment configuration sets one Kong: Donkey Kong or Diddy Kong. |
| R02 | Make one start save state for each Kong. In each save state, V01 must have the correct value. |
| R03 | The action space must not include the SELECT button. The agent cannot switch the Kong. |
| R04 | The action space must not include the START button. |
| R05 | At each step, read V01. If V01 is not equal to the configured Kong, stop the iteration (see S01). |

Note: If the agent opens a DK barrel, a partner joins. This does not stop the iteration.
The active Kong does not change. The next hit will cause a switch. Rule S01 stops the iteration at that time.

## 6. Stop conditions

Read the variables after each step. Stop the iteration when one condition is true.

| ID | Condition | Test | Result |
|---|---|---|---|
| S01 | Kong changed (hit with partner present) | V01 is not equal to the configured Kong | Fail: hit |
| S02 | Partner lost (hit with partner present) | V07 changed from 1 to 0 | Fail: hit |
| S03 | Kong dies (hit without partner) | V06 = 0x25 | Fail: hit |
| S04 | Life lost | V02 is less than the start value | Fail: hit |
| S05 | Level complete | V06 = 0x1E, or V03 changed to a different level | Success |
| S06 | No progress | Maximum X did not increase for N steps. N is a parameter. | Fail: timeout |
| S07 | Maximum length | Step count is more than M. M is a parameter. | Fail: timeout |

Notes:

- S01 and S02 both detect a hit when a partner is present. S01 uses a Known address. Thus S01 is the primary test. S02 is a backup.
- S03 and S04 both detect a hit when no partner is present. S03 is faster than S04. S04 is a backup.
- Do not stop the iteration when the agent enters a bonus room. V03 or V10 can change in a bonus room. Make sure that S05 ignores these changes.
- Record the stop condition ID for each iteration. Record the step and the world position at the stop.

## 7. Tooling

### 7.1 Tool T1: RAM watcher

The RAM watcher shows the values of the registry variables in real time.

Requirements:

1. Run PyBoy with a window. The user plays with the keyboard.
2. Show each variable from Section 4 with its ID, address and current value.
3. Show multi-byte values in both byte orders.
4. Show a value in a different color when it changes.

### 7.2 Tool T2: Memory scanner

The memory scanner finds an address from the change of a value.
Use `pyboy.memory_scanner`.

Requirements:

1. Do a scan of WRAM (0xC000 to 0xDFFF) for all values.
2. After an action, do a rescan with one filter: increased, decreased, unchanged or equal to a value.
3. Show the number of remaining addresses after each rescan.
4. Show the remaining addresses and values when fewer than 20 remain.

### 7.3 Tool T3: RAM snapshot diff

The diff tool finds the bytes that change at one event.
Use this tool for state flags (V06, V07).

Requirements:

1. Save a snapshot of WRAM before the event.
2. Save a snapshot of WRAM after the event.
3. Show all bytes that changed, with the old value and the new value.
4. Compare the diffs of 3 or more repeats of the same event. Keep only the bytes that change the same way each time.

### 7.4 Tool T4: Event save states

Make save states for each test event. Name each file with the event.

| File | Event |
|---|---|
| `jj_start_dk.state` | Jungle Jaunt start, Donkey Kong, no partner |
| `jj_start_diddy.state` | Jungle Jaunt start, Diddy Kong, no partner |
| `jj_before_barrel.state` | One step before a DK barrel |
| `jj_before_enemy_partner.state` | One step before an enemy hit, partner present |
| `jj_before_enemy_solo.state` | One step before an enemy hit, no partner |
| `jj_before_pit.state` | One step before a fall into a pit |
| `jj_before_end.state` | One step before the end of the level |

## 8. Procedures

### 8.1 Procedure P1: Verify a Known address (V01, V02, V03, V10, V11)

1. Load the applicable save state.
2. Start T1.
3. Do the action that changes the variable.
4. Make sure that the value changes as Section 4 specifies.
5. Repeat steps 1 to 4 two times.
6. If the result is correct three times, set the status to "Verified".
7. If the result is not correct, set the status to "Unknown". Use P2 or P3.

### 8.2 Procedure P2: Find a position (V04, V05, V08, V09)

1. Load `jj_start_dk.state`.
2. Test the Candidate address with P1 first. Push RIGHT. Make sure that V04 increases.
3. If the Candidate is not correct, start T2.
4. Do a scan of all values.
5. Push RIGHT for 1 second. Do a rescan for "increased".
6. Do not push a button for 1 second. Do a rescan for "unchanged".
7. Push LEFT for 1 second. Do a rescan for "decreased".
8. Repeat steps 5 to 7 until fewer than 10 addresses remain.
9. Look at the remaining addresses in T1. Find the address that changes at each pixel.
10. For the camera X, find the address that stops when the Kong is at the left edge of the level, but the Kong still moves.
11. For Y, use JUMP instead of RIGHT. Do a rescan for "decreased" during the jump. Do a rescan for "increased" during the fall.

### 8.3 Procedure P3: Find a state flag (V06, V07)

1. For V07: load `jj_before_barrel.state`. Start T3.
2. Save snapshot A. Open the DK barrel. Save snapshot B.
3. Repeat step 2 three times. Keep the bytes that change from 0 to a constant value each time.
4. Load `jj_before_enemy_partner.state`. Let the enemy hit the Kong. Make sure that the byte from step 3 goes back to 0.
5. For V06: load `jj_before_enemy_solo.state`. Start T2.
6. Let the enemy hit the Kong. Do a rescan for "equal to 0x25".
7. Load `jj_start_dk.state`. Jump. Do a rescan for "equal to 0x29".
8. Load `jj_before_end.state`. End the level. Do a rescan for "equal to 0x1E".
9. The remaining address is V06.

### 8.4 Procedure P4: Verify the stop conditions

1. Write a script that loads each save state from T4.
2. The script plays a recorded input for each event.
3. Make sure that the script detects the correct stop condition from Section 6.

| Save state | Input | Expected stop |
|---|---|---|
| `jj_before_enemy_partner.state` | Walk into the enemy | S01 (and S02) |
| `jj_before_enemy_solo.state` | Walk into the enemy | S03 (and S04) |
| `jj_before_pit.state` | Walk into the pit | S03 or S04 |
| `jj_before_barrel.state` | Open the barrel | No stop |
| `jj_before_end.state` | Walk to the end | S05 |
| `jj_start_dk.state` | No input | S06 |

## 9. Deliverables

| ID | Deliverable | Format |
|---|---|---|
| D01 | Address registry with all statuses | `memory_map.yaml` |
| D02 | Tools T1, T2 and T3 | Python scripts |
| D03 | Save states from T4 | `.state` files |
| D04 | Stop condition test (P4) | Python test script |
| D05 | Test log: one trajectory of a hand-played run (X, Y, camera X, camera Y per frame) | CSV |

## 10. Completion criteria

Phase 1 is complete when all of these conditions are true:

1. V01 to V09 have the status "Verified".
2. P4 gives the expected stop for each row in the table.
3. D05 shows a continuous trajectory. The world X increases from the start to the end of Jungle Jaunt.
4. The trajectory from D05 does not jump when the camera moves.

## 11. Sources

- Data Crystal, Donkey Kong Land RAM map: https://datacrystal.tcrf.net/wiki/Donkey_Kong_Land/RAM_map
- Data Crystal, Donkey Kong Land notes: https://datacrystal.tcrf.net/wiki/Donkey_Kong_Land:Notes
- PyBoy memory scanner: https://docs.pyboy.dk/api/memory_scanner.html
- TASVideos, DKL RAM watch file (check for V04 to V09): https://tasvideos.org/1033G
- RetroAchievements, DKL set (check the conditions for addresses): https://retroachievements.org/game/693
