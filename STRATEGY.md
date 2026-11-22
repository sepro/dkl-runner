# Training Strategies: What Works and What Does Not

A running log of training lessons from Jungle Jaunt (level 1). Use it to plan training on the
other levels. Each entry gives the result and the evidence (run, measurement or report section).

Times are level frames at 60 fps (3000 frames = 50.0 s).

## 1. Recommended recipe for a new level

1. **Find a route with the GA** (Phase 3), seeded from nothing. It finds a first clear, but the
   time stalls (Section 3).
2. **Seed Go-Explore with the best GA genome** and run it with all CPU workers (14). Go-Explore
   finds the bonus rooms and keeps making every route faster (Section 2).
3. **Research the secrets by hand first** (bonus room triggers, animal buddies). The hints led to
   exact trigger conditions in hours. Random search alone needs the right cell key to keep the
   rare states (Section 2.2).
4. Optional: run the **GA polish** on the best Go-Explore route for a few more frames. The gain
   is small (Section 4).
5. Always **replay each new best route from the level start** before you accept it (Section 6).
6. **Put every collectible you want in the cell key and the ranking** (bonus rooms, KONG
   letters). Go-Explore keeps only the fastest arrival per cell, so a collectible that is not in
   the key is optimised away as a detour (Section 5).

## 2. Go-Explore (works best)

| Result | Evidence |
|---|---|
| Finds both bonus rooms and finishes with both, from a GA seed that knew neither | `goexplore_jj_001`: room 0x33 at iteration 35, room 0x28 at 68, a finish with both at 141 |
| Keeps cutting time for a long run. The faster arrival replaces the archive entry (spec 7.3), so every later cell gets re-found from the faster entry. | Both rooms: 3178 frames (iter 310) to 3006 frames (iter 700). No bonus: 2327 to 2244. GA alone stalled at 3010 with no bonus room. |
| Scales almost linearly with workers. Use all of them. | 2 workers: 6 to 8 s per iteration. 14 workers: 1.5 to 2 s per iteration. |
| Improvements still came at iteration 700, so it had not converged | Section 7 log |

### 2.1 Settings that matter

| Setting | Value | Why |
|---|---|---|
| Cell size | 32 x 32 px (one metatile) | Smaller cells make too many cells. Larger cells lose fast arrivals. |
| Cell key fields | map, column, row, bonus mask, carry flag, Rambi flag | The bonus mask keeps slow routes with a bonus room. Without the Rambi flag a position with Rambi and without Rambi is one cell, and the route to the Rambi wall is lost. Do not add more fields. |
| Action repeat | 0.9 | Random play that changes action each gene only shakes in place. |
| `bonus_bit_weight` | 2.0 per bonus bit | Bonus-room cells are rare and would get few runs. |
| Front bonus | x3 for cells that found a new cell in the last 5 iterations | Pushes exploration forward. |
| Save state only for new or faster cells | | `save_state` costs about 18 ms. A full replay that saves at every cell takes 5 s. Without saves it takes 1.5 s. |

### 2.2 Pitfalls found

| Pitfall | Fix |
|---|---|
| A PyBoy save state keeps the buttons that were held. After a load they stay held, so routes do not replay from the start. | Release all 8 buttons after every load. |
| The press order of buttons in one frame changes the game. Set order changes with `PYTHONHASHSEED`. | Press and release in sorted order. |
| The trainer had a replay check but did not call it (found 2026-11-22). | Wired in: a finish counts only if it replays from the level start. |

## 3. Genetic algorithm (good to find a route, bad to make it faster)

| Result | Evidence |
|---|---|
| Finds the first clear of the level from random genomes | `ga_jj_001`, first clear at generation 126 |
| Low mutation in the part that works is essential: `calm_factor` 0.02, not 0.25 | 0.25 gave about 5 mutations per child in the working part. Median run x 1000 changed to x 3000 in 10 generations after the change. |
| Always mutate at least one gene near the failure point | Same |
| Crossover 0.2, not 0.5. One-point crossover joins unrelated timelines. | Phase 3 report 3.1 |
| Fitness after the first clear must use only time to the exit, with a fixed finish X | Otherwise a slower run that ends a few px further right wins (Phase 3 report 3.2) |
| Prefix cache (start children from a parent snapshot): 35 to 45% faster | Phase 3 report 3.4 |
| **Does not work:** stall boost (double mutation rates after a stall) | Finishing runs fell from 35 to 10 per generation |
| **Does not work:** random focus window for finished parents | Finishing runs fell to 6 per generation, no new best in 20 generations |
| Time stalls at 3010 frames | Root cause: genes are fixed timed inputs. One changed hold time moves all later inputs, which then miss. |

## 4. GA polish of a Go-Explore route (small gains)

`uv run dkl-polish-goexplore <config> --mask 3` (spec 7.5). It seeds the GA with the best route
for one bonus mask. It makes 1 to 3 edits in a 12-gene window at a random point, weighted toward
shorter holds and deleted genes. Faster cells and finishes go back into the archive.

| Result | Evidence |
|---|---|
| Gain of 66 frames (1.1 s): 3006 to 2940 frames in 252 generations (27 minutes), then the 50-generation stall stop | `goexplore_jj_001/polish/mask3/metrics.jsonl` |
| Gains come in rare steps (gen 5, 50, 100, 150, 202), with long flat parts between | Same |
| Only 0 to 4 of 52 children finish per generation | Same open-loop cause as Section 3. A local edit throws every later input out of time. |
| Conclusion: Go-Explore improves time faster per CPU minute than GA polish. Use the polish as a finisher after Go-Explore slows down. | Go-Explore: 3121 to 3006 in 250 iterations (about 7 minutes) |

## 5. Collectibles: KONG letters

| Finding | Evidence |
|---|---|
| Letters are object 0x55B7. Jungle Jaunt: K (1536, 352), O (2216, 368), N (3192, 280), G (3712, 368). | Teleport sweep and screenshots |
| RAM 0xC77B bits 7 to 4 = K, O, N, G (V22). The bit belongs to the letter, not to the pickup order. It is set 32 frames after the touch. | Bit-level RAM diff over touches in 3 orders. `tests/core/test_kong_letters.py` |
| Find a collectible flag with a **bit-level** diff and a window long enough for the pickup animation. A byte-level diff missed it: other events change the same bytes. A 6-frame window missed it: the bit comes after 32 frames. | 2026-11-22 search |
| A long teleport trip fills the object table, and later objects do not spawn. Start tests from a save state near the target. | G did not spawn after a trip from x = 71 to 3642 |
| Without letters in the objective, the best routes took letters only by chance: the fastest route without bonus rooms took K and O. | Route RAM logs, 2026-11-22 |

How letters enter Go-Explore (`goexplore_jj_002`, `configs/goexplore/jungle_jaunt_letters.yaml`):

- Cell key: `letters` (4 bits) next to the bonus mask.
- Selection: weight x `letter_weight` (2.0) per letter, x `bonus_bit_weight` (4.0, was 2.0) per bonus room.
- Ranking: finished, then bonus rooms, then letters, then frames. Best finish per (bonus mask,
  letters) category: id = bonus mask | letters << 2 (3 = both rooms, 63 = both rooms and KONG).
- Old archives: `dkl-goexplore-migrate` reads the letters from each entry's save state.

### 5.1 PPO on the GPU (not yet useful for this goal)

- Throughput is fine on the RTX 4080 (Section 7 log).
- The Phase 3 PPO env ends a run at any map change (S08) and rewards only max X. It can never
  take a bonus room or value a letter. To use PPO here, build Track B (spec Section 8): resets
  from archive states, the bonus maps allowed, rewards for new cells, bonus rooms and letters.
- A pixel policy is unlikely to beat an open-loop route of 2940 frames on time. Its value is a
  reactive policy that may transfer to other levels.

## 6. General rules

- Determinism first: the same save state and the same inputs must give the same result. Each
  speed-up trick (save-state chaining, prefix cache) broke determinism once. A replay from the
  level start caught it each time.
- Measure, then change one setting at a time. Write down the measurement next to the setting
  in the config.
- Back up the run folder before you resume a long run with new code.

## 7. Log

| Date | Experiment | Change | Result |
|---|---|---|---|
| 2026-11-22 | `goexplore_jj_001` iter 310 to 700 | Resumed with 14 workers (was 2), replay check wired in | Both rooms 3178 to 3006, room 1 only 2842 to 2658, room 2 only 2611 to 2549, no bonus 2327 to 2244. 0 replay failures. |
| 2026-11-22 | `goexplore_jj_001` polish mask 3 | New GA polish (spec 7.5) | 3006 to 2940 frames (49.0 s) in 252 generations, stall stop. 0 replay failures. |
| 2026-11-22 | `goexplore_jj_001_polishrec` | Polish re-run from the iter-310 route (3178), with letters in the ranking and top-5 recording per generation | Both rooms + KONG 3099 frames after 174 generations (stall stop). Kept all four letters. Movie: `data/movies/goexplore_jj_001_polishrec/polish3_generations.mp4`. |
| 2026-11-22 | `ppo_bench` | Phase 3 PPO, 14 envs, CUDA, short benchmark | About 650 to 700 steps/s (2.5 M steps per hour, 20 M in about 8 h). The Phase 3 env stops on any map change, so it cannot enter bonus rooms: Track B needs its own env. |
| 2026-11-22 | `goexplore_jj_002` (migrated from `_001`) | Letters in the cell key | The best routes already had letters by chance: both rooms + KONG 2940, room 1 + KON 2658, room 2 + KOG 2549, no bonus + KO 2244. |
