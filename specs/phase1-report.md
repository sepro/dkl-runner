# DKL AI Project: Phase 1 Report, Memory Map

| Item | Value |
|---|---|
| Phase | 1: Map the RAM variables |
| Date | 2026-11-22 |
| ROM | Donkey Kong Land (USA, Europe) (SGB Enhanced), SHA-1 `4e6d8f085ca197479d59912c1d58e4f3b40c28ac` |
| Emulator | PyBoy 2.9.0, headless |
| Status | Complete. All 9 required variables verified. 27 tests pass. |

## 1. Results

| ID | Variable | Address | Format | Status | Evidence |
|---|---|---|---|---|---|
| V01 | Active Kong | 0xC64E | 1 byte | Verified | 0x00 at the start. 0x01 after a hit with a partner. A write of 0x01 makes Diddy active. |
| V02 | Lives | 0xC66D | 1 byte | Verified | Drops after an enemy hit and after a pit fall |
| V03 | Location | 0xC29A | 1 byte | Verified | 0x01 in Jungle Jaunt, 0x00 on the world map, 0x0E after the level end |
| V04 | Player X | 0xC603 | 3 bytes, little endian, /256 | Verified | Increases while walking right. Continuous over the full level. |
| V05 | Player Y | 0xC606 | 3 bytes, little endian, /256 | Verified | Larger = lower. Ground at the start = 304 px. |
| V06 | Player state | 0xC600 | 1 byte | Verified | 0x28, 0x29, 0x26, 0x27, 0x25, 0x1E observed |
| V07 | Partner present | 0xC65D | 1 byte | Verified | 1 after the DK barrel is thrown. 0 after the partner takes over. A write of 1 gives a partner. |
| V08 | Camera X | 0xFFA8 (HRAM) | 2 bytes, little endian | Verified | camera_x mod 256 = SCX on all frames |
| V09 | Camera Y | 0xFFAB (HRAM) | 2 bytes, little endian | Verified | camera_y mod 256 = SCY on all frames |

The tests in `tests/core/test_addresses.py` and `tests/core/test_stop_conditions.py` verify these results.

## 2. Findings

### 2.1 Player structure

The player is not in the object table. The player structure starts at 0xC600:

| Offset | Contents |
|---|---|
| +0 | Player state (V06) |
| +3 to +5 | X, 1/256 pixel, little endian (V04) |
| +6 to +8 | Y, 1/256 pixel, little endian (V05) |

0xC632 holds a copy of the state. 0xC635 holds the state two frames later.

### 2.2 Object table

The Data Crystal object layout is correct for enemies and items: 8 slots of 0x100 bytes from 0xC000, X at +0xB4, Y at +0xB7.
The update function pointer at +0xEE identifies the object type.

| Update function | Object |
|---|---|
| 0x616E | Coin (the round icon at the level start, x = 157) |
| 0x3904 | Level exit spiral (x = 3984, y = 368, floating) |
| 0x65BE | DK barrel (x = 452, under the snake platform) |
| 0x4D07 | Kritter (first enemy) |
| 0x5480 | Slippa (snake) |
| 0x55B7, 0x64B4, 0x4A66, 0x37F5, 0x0D25 | Not identified yet |

### 2.3 Jungle Jaunt

| Item | Value |
|---|---|
| Width | 124 metatiles = 3968 px. With the 32 px origin, the right edge is x = 4000. |
| Camera X maximum | 3839 |
| Start | DK alone at (72, 304). No partner. |
| First enemy | Hit at x ≈ 266 when walking right without jumps |
| DK barrel | Under the snake platform, x = 452. Stay on the lower path after the first enemy. Carry it (hold B) and throw it (release B). Jumping on it or rolling into it does not open it. |
| Pit used for the tests | x ≈ 2900 |
| Exit | Spiral at (3984, 368). DK must jump into it from the ground at x ≈ 3988. |
| Scripted run (enemy hits cancelled) | 2919 frames to the exit |

### 2.4 Hits, deaths and the level end

| Event | What changes | Stop condition |
|---|---|---|
| Enemy hit, DK alone | State = 0x25 on the hit frame. Lives drop about 130 frames later. | S03 (early), S04 (late) |
| Enemy hit, with partner | State = 0x25 on the hit frame. 123 frames later: V01 changes, V07 = 0, state = 0x20 for 128 frames. No life lost. | S03 (early), S01 and S02 (late) |
| DK barrel carried | State = 0x24 while DK holds it | none |
| Pit fall | State does not change to 0x25. Lives drop at once. Location = 0x00 on the next frame. | S04 only |
| Exit touched | State = 0x1E within about 12 frames. Location = 0x0E about 330 frames later. | S05 |

### 2.5 Teleport

A write to V04 and V05 moves DK. The camera follows. This answers Phase 2 open item O04.

Notes for the Phase 2 teleport sweep:

1. Objects spawn when the camera passes their X. A large teleport skips spawns. Move in steps of about 40 px.
2. Background tiles are not complete for some frames after a teleport. The Phase 2 stable frame rules must cover this.
3. A write of 0x28 to V06 after a 0x25 cancels an enemy hit. This does not prevent a pit death.

## 3. Changes required in other specs

| Spec | Section | Change |
|---|---|---|
| Phase 1 | 4.1 | V04 and V05 addresses: 0xC603 and 0xC606, not 0xC0B4 and 0xC0B7 |
| Phase 1 | 4.3 | The player is not in the object table. Remove the slot 0 assumption. |
| Phase 1 | 6 | S03 does not detect a pit fall. S04 is mandatory, not a backup. |
| Phase 2 | 10.3 | Teleport works. Invulnerability: use the state reset (2.5), not offset 0xCF. Move in steps of 40 px. |
| Phase 3 | 5 | S09: state 0x21 does not occur. Remove S09. A hit with a partner sets 0x25 first, so S03 covers it. |
| Phase 3 | 5 | S10: no separate timer found. State 0x20 marks the phase after a partner takes over. S03 stops the run before it. Remove S10. |
| Phase 1 | 5 | R03 (no SELECT): SELECT does not switch Kongs in this game. Keep the rule; it costs nothing. |
| Phase 3 | 4 | FC02: Jungle Jaunt starts with DK alone. The start save state `jj_start_dk` agrees with FC02. |

## 4. Deliverables

| ID | Deliverable | Location |
|---|---|---|
| D01 | Address registry | `packages/dkl-core/src/dkl_core/memory/memory_map.yaml` |
| D02 | Tools T1, T2, T3 | `dkl-watch`, `dkl-scan`, `dkl-diff` (`dkl_core/tools/`). Helpers: `dkl_core/tools/ramsearch.py`, `dkl_core/tools/explore.py` |
| D03 | Save states | `data/states/`: `jj_start_dk`, `jj_before_enemy_solo`, `jj_before_pit`, `jj_before_end`, `jj_before_barrel`, `jj_after_barrel_partner`, `jj_before_enemy_partner` (all from gameplay); `jj_start_diddy`, `jj_start_dk_partner` (made with a RAM write at the level start) |
| D04 | Stop condition test | `tests/core/test_stop_conditions.py` |
| D05 | Trajectory of a full run | `data/runs/phase1_scripted_run/trajectory.csv` (enemy hits cancelled with the state reset) |

Note: the RAM-made start states are not reachable by normal play at that point of the level. Use them only for tests.

## 5. Open items

| ID | Item | Action |
|---|---|---|
| O01 | Object types | Name the remaining update function pointers in Section 2.2 (0x55B7, 0x64B4, 0x4A66, 0x37F5, 0x0D25) |
| O02 | Byte at 0xC668 | Changes from 0 to 1 near the coin. Probably a collected-item counter. Not needed now. |
| O03 | Partner sprite | Phase 3 records only the active Kong. Make sure that the follower's OAM entries are excluded. |
