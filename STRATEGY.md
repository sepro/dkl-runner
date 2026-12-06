# Training Strategies: What Works and What Does Not

A running log of training lessons from Jungle Jaunt (level 1) and Freezing Fun (level 2,
Section 7). Use it to plan training on the other levels. Each entry gives the result and the evidence (run, measurement or report section).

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
| Improvements still came at iteration 700, so it had not converged | Section 8 log |

### 2.1 Settings that matter

| Setting | Value | Why |
|---|---|---|
| Cell size | 32 x 32 px (one metatile) | Smaller cells make too many cells. Larger cells lose fast arrivals. |
| Cell key fields | map, column, row, bonus mask, carry flag, animal flag (1 Rambi, 2 Expresso; field still named `rambi`), KONG letters | The bonus mask keeps slow routes with a bonus room. Without the Rambi flag a position with Rambi and without Rambi is one cell, and the route to the Rambi wall is lost. Do not add more fields. |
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

### 5.0 PPO on a Go-Explore route (`dkl-train-ppo-route`, first runs)

| Result | Evidence |
|---|---|
| The 100% rules ported into DKLEnv agree with the Go-Explore runner: the route replays to the same finish frame, mask and letters | `test_route_env_replays_reference` (2928 frames, both rooms, KONG) |
| BC on one route (732 samples, 40 epochs) reaches 95% action accuracy; from the level start it plays 45% of the route, then fails | `ppo_route_jj_001` BC log and eval |
| Reverse curriculum works, but slowly: frontier from waypoint 234 to 144 of 247 in 1 M steps | `ppo_route_jj_001` (1 M smoke) |
| Level-start runs stall at waypoint 111: the hidden rope into bonus room 0x28 | `eval/progress_max` 0.45 at every eval of the smoke run |
| About 700 steps/s with 14 envs on the RTX 4080 (space-to-depth screen + sprite mask); an eval of 33 runs pauses training for about 15 s | `time/steps_per_second` |
| **Curriculum success must be local, not a full finish.** With "60% of frontier starts finish at 100%", the bar rose with every move back (from waypoint 134: 109 waypoints and a room). Frontier success stayed at 30 to 47%, mostly hits, and the frontier slowed from 90 to 12 waypoints per million steps. Fix: success = 36 waypoints past the start (or a target finish), plus 30% review starts between the frontier and the end. | `ppo_route_jj_002` 0 to 2 M steps; resumed from the 2 M checkpoint with `success_waypoints: 36`, `review_share: 0.3`: frontier 134 to 116 in 100 k steps |
| **Waypoints need a rope flag.** The hidden rope into room 0x28 pulls the Kong up through the cells it fell through: 166 frames with no new cell key, so no waypoint reward. From frontier 98 the agent timed out (S06) at waypoint 109 in 11 of 12 runs; the frontier stayed at 98 for 750 k steps. Fix: `climbing` in the waypoint key, waypoints traced per frame (not from the runner's arrivals). The ride now has a waypoint every 16 to 32 frames. | Diagnosis: `ckpt_003250002` from fixed starts 98, 104, 110, 120; resumed at 3.25 M with the 249-waypoint route |
| **PPO unlearns counter-intuitive demo moves.** The rope needs "hold A in the dip, then stay on the rope" (a scripted test: holding A from waypoints 105 to 109 catches it every time; walking right or standing never does). After BC, PPO drifted to "go right" there, which pays everywhere else: from rope starts 9 of 12 runs jumped off. Rope waypoints alone did not fix it in 500 k steps. Fix: a cloning loss during PPO (`bc.interleave_batches: 4`, weight falling to 0 at 10 M steps). | Diagnosis with `ckpt_003750012`; resumed at 3.75 M |
| **A strong cloning loss memorises the demo, and exact demo starts hide it.** With 4 batches at weight 1.0 the cloning loss fell to 0.02 and the policy entropy from -2.1 to -0.3. The frontier then moved fast (98 to 74 in 500 k steps), because curriculum starts are exact demo states where a memorised sequence replays. From the level start (random 0 to 30 frame delay) all 33 eval runs were hit at about frame 100. Fix: weight 0.1 with 2 batches, and 0 to 8 no-op frames before every route or archive start (`env.mid_start_delay_max`). Watch `train/entropy_loss` and level-start eval, not only the frontier. | `ppo_route_jj_002` 3.75 to 4.25 M (checkpoints moved to `checkpoints_discarded/`); resumed from 3.75 M |
| **Cloning only at measured hard spots** (`bc.interleave_mode: hard_spots`). A failure-rate map per waypoint (episodes that ended there by a hit, death or stall, divided by episodes that reached it, with decay) finds the spots where the policy is stuck; only demo samples 0 to 3 waypoints before such a spot are cloned. No positions are written by hand, so the method is the same on every level. A 3000-step test run already flagged waypoint 109 (the rope). | `hard_spots.py`, `hard_spots.json` per checkpoint; resumed `ppo_route_jj_002` at 4.5 M |
| **Know the point of no return of a hard spot.** At the room 0x28 rope the catch is decided in the air: a wrong landing cannot be repaired. Practice starts placed after that point teach nothing. Probe with scripted inputs (e.g. drift, then walk, then jump) to find where recovery stops being possible, and start practice before it. | `recover.py` probe at 9.75 M, Section 5.0.1 step 5 |
| **Pitfall:** the KONG letter byte reads 0 for some frames at a bonus room transition. A tracker that counts new letter bits pays the letter reward again at each transition. Keep letters with OR (they are never lost in a level), also in the waypoint keys. | Route waypoints 112, 130, 204, 221 had letters 0; fixed for `ppo_route_jj_002` |

### 5.0.1 Night tuning log (`ppo_route_jj_002`, one change at a time)

Rule: one change per step, about 750 k to 1 M steps each, judged on the same metrics: failure rate
at the hardest spot (`hard_spots/max_rate`), frontier and frontier success rate, level-start eval
progress and segments, entropy (memorisation alarm above about -0.5).

| Step | From step | Change | Hard spot rate | Frontier (rate) | Level-start eval (mean/max) | Entropy | Verdict |
|---|---|---|---|---|---|---|---|
| 0 baseline | 4.5 M to 6.25 M | cloning at hard spots, weight 0.3, no hard-spot starts | 109: 0.65 to 0.76 | 86 (0.08 to 0.15) | 0.23 to 0.26 / 0.45 to 0.83 | -1.7 to -2.2 | rope not learned |
| 1 | 6.25 M to 7.0 M | cloning weight 0.5, hard-spot starts 5% | 109: 0.72, 0.67, 0.69 | 86 (0.12 to 0.15) | 0.20 to 0.21 / 0.44 to 0.46 | -2.1 to -2.2 | too weak: rope rate flat; hard-spot starts finish 3% to 17% |
| 2 | 7.0 M to 7.5 M | local cloning 4 batches, weight 1.0 (hard spots only); hard-spot starts 5% | 109: 0.68, 0.67 | 86 (0.19 to 0.22) | 0.21 to 0.25 / 0.70 to 0.82 | -1.9 to -2.0 | **works inside its window, window too short.** Probe (`ckpt_007500010`, 16 runs per start): from waypoints 105 and 107 the rope is caught 16/16 (lands at x 2037 to 2042, holds A); from 103 only 2/16 (lands at x 2047 to 2067: the jump into the dip carries too much right momentum). The landing spot is set 5 to 7 waypoints before the hard spot, outside `hazard_lead: 3`. |
| 3 | 7.5 M to 8.25 M | `hazard_lead` 3 to 8 (clone the approach too) | 109: 0.72, 0.72, 0.66 | 86 (0.04 to 0.21) | 0.21 to 0.28 / 0.44 to 0.73 | -1.9 to -2.0 | **fixes demo-state starts, not the policy's own arrival.** Probe at 8.0 M, rope caught per start: 103: 15/16 (was 2/16), 100: 11/16, 97: 8/16, 92: 4/16, 86: 1/16. From its own path the policy reaches the dip at another position and speed and lands too far left (x 1990 to 2017). Cloning teaches demo moves in demo states only (covariate shift). |
| 4 | 8.25 M to 9.0 M | own-state starts 5% (`own_hard_spot`): each worker keeps states its episodes reach on their own 1 to 5 waypoints before a hard spot and restarts from them | 109: 0.63, 0.60, 0.58 (first steady fall) | 86 (0.19 to 0.23) | 0.27 to 0.29 / 1.00; **100% finishes at every eval: 3, 1, 1 of 32** (best 3682 frames) | -2.0 | **works, slowly.** Hard-spot demo starts now finish 26% (was 10%). Probe from the own path still weak: 86: 2/16, 92: 2/16, 97: 10/16 (lands at x 1990 to 2020). |
| 5 | 9.0 M to 9.75 M | own-state starts 5% to 15% | 109: 0.575, 0.575, 0.59 (flat) | 86 (0.17 to 0.30) | 0.26 to 0.30 / 0.78 to 1.00; best 100% **3552 frames (59.2 s)**; level-start training finishes up to 4% | -1.9 | **no gain from more of the same.** Probe 86: 0/16, 92: 7/16, 97: 7/16. Scripted test: a landing left of the rope cannot be fixed (walking to x 2039 and holding A never catches it; the rope is only grabbed while falling through it, landing x 2031 to 2040). Own states were captured at the first waypoint of the window (mostly 104, mid-fall): many were lost causes. |
| note | all steps | **Confound found at 10 M:** `interleave_until: 20 M` made the cloning weight fall linearly the whole time (1.0 at step 2 is about 0.65 at 7 M, 0.5 at 10 M). Steps 3 to 6 ran with steadily weaker cloning. | | | | | |
| 6 | 9.75 M to 10.5 M | own-state capture window 5 to 12 waypoints (`own_back: 12`, before the jump in) and a random capture point per episode | 109: 0.61, 0.59, 0.60 (flat) | 86 (0.23 to 0.33) | 0.26 to 0.29 / 0.99 to 1.00; a 100% finish at every eval (best 3872) | -2.0 | **no clear gain at the rope**; other starts finish more often (archive 2.5% to 10%, hard-spot 20% to 31% at 10.25 M). Probe 86: 8/16, 92: 1/16, 97: 9/16 (16 runs per start: noisy). |
| 7 | 10.5 M to 11.25 M | cloning weight held at 1.0 (`interleave_until` 1e9; it had faded to 0.48) | 109: 0.61, 0.64, 0.64 | 86 (0.15 to 0.22) | 0.32, 0.32, 0.19 / 1.00, 0.91, 0.44; 3/32 finishes at 10.75 M, then 0 | -1.9 to -2.0 | **no gain** (the fade was not what held the rope back). Kept for step 8, to keep the steps separate. |
| 8 | 11.25 M to 12.0 M | path shaping 1.0 (`reward.path_shaping`): potential = minus the distance to the reference path, 12 waypoints before a hard spot | 109: 0.61, 0.58, **0.56** (lowest so far) | 86 (0.16 to 0.26) | 0.22, 0.18, 0.32 / 0.45, 0.44, 0.97; 12% past half (best) | -2.0 to -2.1 | **works.** Level-start training: progress 0.34 and 8.5% 100% finishes (both best so far); hard-spot starts finish 42.5% (best). Probe 86: 5/16, 92: 4/16, 97: 10/16. Two eval runs finished without the G letter (G rate 0): a likely next hard spot. |
| 9 | 12.0 M to 12.75 M | path shaping 1.0 to 2.0 | 109: 0.56, 0.55, 0.56 | 86 (0.30 to 0.35, best) | 0.28, 0.31, 0.25 / 0.83, 1.00, 0.82; 2/32 finishes at 12.5 M (best 3852) | -1.7 to -2.0 | **small gain; best probe so far:** 86: 6/16, 92: 10/16, 97: 12/16. Curriculum and archive starts finish 33% and 13% at 12.5 M. Waypoint 35 back as a hard spot (0.33). |
| 10 | 12.75 M to 13.5 M | curriculum threshold 0.6 to 0.3 (the frontier sat at 86 for 8 M steps behind a rope caught about half the time; starts piled up at 86 to 98) | 109: 0.58, 0.60, **0.64** (worse) | **86 to 2** in 750 k steps | 0.24, 0.26, **0.33** / 0.45, 1.00, 1.00; 1/32 at 13.25 M (3898) and 13.5 M (**3644**) | -1.8 to -1.9 | **unblocks the curriculum, level-start eval improves (best mean, 50% past 30% of the route); the rope loses practice.** Hard spot 35 did not slow the frontier. |
| milestone | 13.58 M | **reverse curriculum complete** (frontier 0, success rate above the threshold); curriculum starts now uniform over the route | | | | | |
| 10b | 13.5 M to 14.25 M | no change: observe after the curriculum completes (raising the threshold no longer matters at frontier 2) | 109: 0.63, 0.60, 0.59 (settling) | complete at 13.58 M | 0.22, 0.32, 0.26 / 0.72, 1.00, 0.63; **new best 100%: 3457 frames (57.6 s)** at 14.0 M | -1.9 | Curriculum and archive starts finish 47% and 30% (best). **Probe from far back fell:** 86: 1/16, 92: 3/16, 97: 11/16 (step 9: 6, 10, 12). The run-up from 86 lost the practice it had while the frontier sat there, and path shaping covers only 97 to 109. |
| 11 | 14.25 M to 15.0 M | `path_back` 12 to 24 (shape the whole run-up, 85 to 109) | 109: 0.59, 0.575, 0.57 | (complete) | 0.29, **0.34**, 0.26 / 0.72, 1.00, 0.99; 2/32 at 14.75 M, 1/32 at 15.0 M | -1.8 to -1.9 | **helps training** (level-start training finishes 6.5%, archive starts 47%, best), **not the far run-up:** probe 86: 1/16, 92: 3/16, 97: 12/16. Own-state starts still only cover 97 to 108. |
| 12 | 15.0 M to 15.75 M | `own_back` 12 to 24 (own-state starts over the whole run-up, matching `path_back`) | 109: 0.59, 0.555, **0.53** (lowest so far) | (complete) | 0.25, 0.27, 0.23 / 1.00, 1.00, 0.73; 1/32 at 15.25 M (3739) and 15.5 M (3708) | -1.85 | **works.** Curriculum starts finish 56% (best); level-start training progress 0.34 (best). Probe 86: **7/16** (was 1/16), 92: 4/16, 97: 11/16. |
| 13 | 15.75 M to 16.5 M | own-state starts 15% to 25% | 109: 0.55, **0.50**, 0.53 | (complete) | 0.30, 0.30, 0.29 / 1.00 each; **100% finishes 3, 3, 2 of 32** (best streak; 3520 frames at 16.25 M) | -1.85 to -1.9 | **works.** Probe 86: 8/16, 92: 6/16, 97: 12/16 (best combined). Archive starts finish 45%. Eval segments show the next bottleneck: level-start runs drop from 0.84 to 0.44 between 10% and 20% of the route (waypoint 35, failure rate 0.27, just under the 0.3 hard-spot threshold); after the rope almost all runs finish. |
| 14 | 16.5 M to 17.25 M | `hazard_threshold` 0.3 to 0.2 (waypoint 35 becomes a hard spot: cloning, shaping, hard-spot and own starts) | 35: 0.24, 0.23, **0.21**; 109: 0.53, 0.50, 0.51 | (complete) | 0.32, **0.38**, 0.29 / 1.00 each; **100% finishes 3, 4, 2 of 32** (4/32 = 12.5% is the best eval); 3480, 3649, 3547 frames | -1.75 to -1.8 | **works.** Eval runs past 20% of the route up to 0.66 (was 0.44 to 0.53); level-start training finishes up to 10.4%, curriculum starts 60% (both best). Probe 86: 6/16, 92: 9/16, 97: 10/16. |
| 15 | 17.25 M to 20 M | no change: consolidate to the end of the run (too few steps left to judge another change) | 109: about 0.5 | (complete) | mean 0.36; **100% finishes 6, 3, 3, 2, 5, 5, 3, 7, 0, 2, 4 of 32** (best eval 7/32 = 22% at 19.25 M) | about -1.8 | **the policy kept improving without changes.** Best 100% route **3401 frames (56.7 s)** at 19.25 M (reference 2928). |
| 16 | 20 M to 30 M | run extended, no change (still improving at 20 M) | 109: about 0.5 | (complete) | rolling 8 evals (256 runs): 10.2% at 20.25 M, 11.3% at 21.5 M, 16.8% at 22 M, 22.3% at 22.5 M, 24.2% at 23 M, **28.5% at 24.5 M**; single evals up to **14/32 (44%)** at 24.0 M and 24.5 M; mean progress 0.36 to 0.51 | about -1.8 | **still improving without changes** (user: keep training until something looks wrong). Best 100% route **3229 frames (53.8 s)** at 21.75 M, 301 frames behind the Go-Explore route. Single evals swing (0/32 to 14/32): judge on the rolling mean. The Go-Explore route itself fails with any start delay (1 frame: hit at 18%; tested at 21.5 M), PPO plays with random 0 to 30 frame delays. |
| obs | 25.75 M to 26.25 M | no change. Three weak evals (0, 1, 2 of 32) while level-start training finished 21% (best). Eval runs that passed x 3000 stalled (S06) in bonus room 2 (map 0x33, underwater) at x 77 to 415; waypoint 211 (early in the room) rose to a failure rate of 0.22. **The hard-spot map marked 211 by itself at 26.16 M** (spots 35, 109, 211), so the room now gets cloning, shaping and practice starts without a manual change. The fixed eval seeds (10000 to 10031) make such a regression show in many eval runs at once. | | | | | |
| eval | 26.25 M | **eval seeds per checkpoint** (from `SeedSequence([seed, checkpoint, deterministic])`, was 10000 + i for every eval). Not a training change: each eval now sees new start delays, so evals compare checkpoints on fresh conditions; one checkpoint still always gets the same seeds. (User request.) | | | | | |

| race | 30 M | **256-run race of `ckpt_030000012`** (`dkl-ppo-race`, fresh seeds, random start delays): **59/256 = 23% at 100%**, 60 finish, best 3278 frames, mean progress 0.49. 30 M eval: 13/32 (41%), best 3123 frames (52.1 s). Movie: `data/movies/ppo_route_jj_002_race_30M/race_finish_time.mp4`. | | | | | |
| 17 | 30 M to 30.75 M | run extended, no change (user: train until it stalls, then report options) | | | rolling 8 evals **26.6%** at 30.25 M and 30.5 M (**baseline for steps A and B**) | | stopped for step A |
| A | 30.75 M | **own 100% finishes in the cloning data** (`own_runs.clone`, user idea): workers record their 100% episodes (compressed screens, about 0.9 KB per step), the trainer keeps the newest 40 000 samples; each cloning batch is half demo, half own finishes, both weighted by the hard-spot map. Aim: diverse successful runs from the agent's own states (against memorisation and covariate shift). Judge on the rolling 8-eval 100% rate after about 2 M steps against 26.6% (25.4% at 30.75 M). Check at start: 77 own finishes (27 700 samples) after 45 k steps; cost about 13% throughput (660 to 575 steps/s, per-step screen compression in the workers). | 109: 0.23 to 0.19; 35: 0.18; no hard spot at 32.2 M | (complete) | **single evals 8, 10, 23, 16, 14, 11, 22 of 32** (23/32 = 72% at 31.5 M, best ever); **rolling 8 evals 42.6% at 32.5 M** (all with step A) vs **26.6% baseline**; level-start training 100% rate 20% to 39% | -1.85 to about -1.4 (settled) | **works, clearly: +16 points.** Kept on for step B. The run died silently at about 32.6 M: **out of memory**. The 22 workers (14 train, 8 eval) use about 0.5 GB each (torch is loaded by SB3's worker code) and the trainer 2.7 GB and more (rollout buffer, own-run buffer): 13.8 GB of the 15 GB WSL VM. Fix: `eval.envs` 8 to 4 (frees about 2 GB; an eval takes about 30 s longer). A larger WSL memory limit (`.wslconfig`) would also help. Resumed from `ckpt_032500006`. |
| A (cont.) | 32.5 M to 38.25 M | step A only: **SIL was switched on in the config but never ran** (bug: `if ... and own_buffer`; the buffer has `__len__`, so an empty buffer at start is falsy and SIL was never created; 0 of 3228 rollouts logged `sil/*`). Also `eval.envs` 8 to 4 (memory). | rope 0.16 to 0.12 | (complete) | blocks of 8 evals: **44.5%** (32.5 to 34.5 M), **34.4%** (34.5 to 36.5 M), **34.4%** (36.5 to 38.3 M); best 3100 frames | -1.4 to -1.7 | **step A peaked, then settled at about 34 to 45%** (all above the 26% baseline). Memory stayed at about 14.2 of 16 GB for 3 h with 4 eval workers. |
| B | 38.25 M | **SIL on top of step A, now really running** (fixed: `own_buffer is not None`; a 12 k step test logged `sil/loss` every rollout). 4 batches of 128 own-finish samples per rollout, loss weight 0.1 (value 0.01) on clipped advantage max(R - V, 0). Judge on 8-eval blocks against step A's 34.4%. | rope 0.14 | (complete) | 6 evals: 31, 44, 41, 41, 28, 34% = **36.5%** vs step A 34.4%; best **3081** at 38.75 M | -1.6 | **no clear gain in the 100% rate** (within noise). Kept on: with a stronger time reward, SIL favours the faster finishes. 256-run race at 39.75 M: 88/256 = 34.4% at 100%, mean 3318 frames, best 3047. |
| S1 | 39.75 M | **speed stage, step 1: stronger time pressure** (user: focus on speed now). `reward.step` -0.01 to -0.03, `finish_time_scale` 0.01 to 0.05 (100 frames = 5 points). Main metric now the 100% time (eval `mean_target_frames`, 256-run races); guard: 100% rate stays at about 25% or more. Speed baseline (race at 39.75 M): **mean 3318 frames (55.3 s), median 3318, best 3047**; 30 M race: mean 3579, best 3278. | | | | | running |
Level-start eval, 100% finishes per block (32 runs per eval):

| Steps | Active methods | 100% finishes | Mean progress | Best frames |
|---|---|---|---|---|
| 2 to 6.25 M | curriculum fixes, global then local cloning | 2/608 (0.3%) | 0.22 | 3918 |
| 6.25 to 11.25 M | steps 1 to 7 (hard-spot starts, cloning strength, own states, window 5 to 12) | 12/640 (1.9%) | 0.26 | 3552 |
| 11.25 to 15 M | steps 8 to 11 (path shaping, curriculum threshold 0.3) | 7/480 (1.5%) | 0.27 | 3457 |
| 15 to 17.25 M | steps 12 to 14 (own states over the whole run-up, 25%, hazard threshold 0.2) | 18/288 (6.2%) | 0.29 | 3480 |
| 17.25 to 20 M | no change | **42/384 (10.9%)** | **0.36** | **3401** |

**What worked (use on the next level):** cloning only at measured hard spots; potential-based path
shaping over the whole run-up of a hard spot (`path_back` about 24 waypoints); starts from the
policy's own states over that run-up (`own_back` 24, 15 to 25%); a curriculum threshold low enough
that the frontier is not held behind one hard spot (0.3); a hazard threshold that also catches
medium spots (0.2). **What did not help on its own:** stronger cloning, more demo-state starts, own
starts only close to the spot (after the point of no return). **Diagnose with probes**: fixed
starts plus landing positions (`landing.py`), scripted input tests (`recover.py`).

Local memorisation is a valid strategy in this game: hidden areas (the room 0x28 rope, secret walls)
give barely visible hints, so the agent must know what to do at those points. Global memorisation
is the failure mode (cloning the whole route replays timing and breaks with any delay). So cloning
may be strong at hard spots; entropy is the alarm for memorisation spreading to the whole route.

Planned order: (2) stronger local cloning (4 batches, weight 1.0, hard spots only); (3) hard-spot
starts 10%, then 15%; (4) if the rope is still not learned: a "route hint" input (the demo action
at the current waypoint, one-hot), so the policy learns where to follow the demo and where to
react. Needs a new run (the observation size changes).

### 5.1 PPO on the GPU (Phase 3 env, superseded by Section 5.0)

- Throughput is fine on the RTX 4080 (Section 8 log).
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
- Stop a GA run by its whole process group (main process and pool workers). Killing only the main process left its 14 spawn workers alive: after two such stops, 28 orphans held 7.4 GB, and Go-Explore was killed for lack of memory during an archive save (level 4, iteration 2700). Check `ps` for `multiprocessing.spawn` with parent PID 1.

## 7. Freezing Fun (level 2, map 0x00)

### 7.1 Setup for a new level

| Step | How | Evidence |
|---|---|---|
| Start state | Replay a verified level 1 route, let the exit play out (save screen, map 0x0E), press B, then A on the world map (the cursor is already on level 2). Save at the first frame that accepts input: 35 frames after A (binary search on "holding right moves X"). | `data/states/ff_start_dk_partner.state`, `ff_world_map_after_jj.state` |
| Partner | After a level 1 finish, Diddy is in reserve. A hit sets player_state 0x25 (S03) with or without a partner, so "no death" is unchanged. | RAM at the start state |
| Map ID | 0x00, the same value as the world map. Runs never leave the level, so this does not matter. | `location` in the level |
| Background | Render from a state about 150 frames in. The start state screen is still black and the metatile match fails. | `dkl-render --state ff_start_visible` |
| Renderer bug | `level_rows` took any non-zero row as map content. After the map, RAM held other data that was 4 to 30% non-zero, and 7 junk rows were drawn. Real map rows are 100% non-zero on all four maps. | `data/backgrounds/map_00` (6784 x 352 px) |
| Bonus rooms | Not researched by hand. `level.discover_bonus_maps: true`: any map is allowed, and the trainer gives each new map the next bonus bit. A return from a map without a bit stops the run (S12) until the map is registered. | `configs/goexplore/freezing_fun.yaml` |
| Sprite crash | A frame with an all-transparent Kong sprite crashed the replay recorder (empty array min). It is now "no sprite". | GA generation 3 |
| KONG letters carry over | Letters collected in a level stay set in the next level until the word is complete. A route with all four letters clears them and shows the save screen (map 0x0E, press B). A route without all four goes straight to the world map. **Make the next level's start state from a route with all four letters**, or the next level starts with letters already set. | Level 3 start from a K-NG route read `kong_letters` = 0xB0; from a KONG route 0x00 |
| World map | After the save screen the cursor needs one direction press before A enters the next level. From level 3 the path bends: right, then up, then A (right alone stops the cursor at the bend, and no input enters a level). | `l3_world_map_ready.state`, `l4_world_map_ready.state` |
| Level order on the path | Level 2 = map 0x00 (snow), level 3 = map 0x09 (jungle with ropes over pits, 4640 x 384 px), level 4 = map 0x0B (vertical masts and ropes, 512 x 3424 px). | Start states `l3_start_dk_partner`, `l4_start_dk_partner` |
| GA on a vertical level | The GA fitness is max X, so it cannot guide a climb. Level 4 starts Go-Explore from one random run. | `configs/goexplore/level4.yaml` |
| Replays in discover mode | Tools that replay routes (replays, polish) build their own runner from the config, which lists no bonus maps in discover mode. Every replay through the room stopped at the return (S12). `with_archive_maps(config)` fills in the archive's maps. | 5 of 30 iteration-best replays stopped at frame 1643 |
| Room entrance for the movie panel | An entry's parent is the cell its exploration run started from, not the cell before the room. Replay the fastest route into the room and take the last main-map position. | Freezing Fun: parent said x 2016 or 2352, the replay says 2321 |
| Room background | The deepest archive state in a room can be at the exit; after the settle frames the Kong is back on the main map, and the render went into the main map's folder (the canvas merges with what is on disk). Render from a state that is still in the room, and delete a background folder before a fresh render. | `dkl-goexplore-assets`, map 0x21 (160 x 192 px) |
| **Falls fail a room** | A fall out of a bonus room (below its floor) returns the Kong to the main map like a real exit, but the room is failed. `level.fall_fails_room: true` sets the bit only if the last y in the room is above the floor (map rows x 32 + 32, read 60 frames after entry: the room map is decompressed during the fade-in, complete after about 40 frames). Proper exits seen: walk off the right edge (y 208), blast out of the top (y 65). Falls: y 244 to 247, state 0x29. | Re-scored best routes: level 2 kept room 0x21; level 3 lost room 0x26 (fell); level 4 lost room 0x23 (fell) |
| The bonus room | Map 0x21 is tiny (about 6 cells wide). Its right edge returns the Kong to the main map at x about 2631. 17 room cells is all there is, so "no new room cells" is not a stall. | Runner test from the deepest room cell |

### 7.2 GA (`ga_ff_001`, JJ settings, stall boost off)

| Result | Evidence |
|---|---|
| First clear at generation 58 (Jungle Jaunt: 126), 4237 frames (70.6 s) | `data/runs/ga_ff_001/train.log` |
| 67.7 s at generation 183, then 1 frame per about 15 generations. Stopped by hand at generation 212. | Same; open-loop stall as in Section 3 |
| 55 to 60 of 100 runs finish per generation after the first clear. Lower mutation in the working part is still right. | Same |
| The best GA route takes 2 KONG letters by chance | Go-Explore iteration 0 |

### 7.3 Results per level (night of 2026-11-22)

| Level | Map | Bonus rooms found | Best complete route | Notes |
|---|---|---|---|---|
| 2 Freezing Fun | 0x00 | 0x21 (1 of 1) at iteration 422 | Room + KONG, 3946 frames (65.8 s) | GA 67.7 s without the room; room costs about 0.2 s |
| 3 | 0x09 | 0x38 (iteration 1), 0x26 (iteration 222) | Both rooms + KONG, 2667 frames (44.5 s) | First complete at iteration 486 (66.3 s); faster than the GA route without rooms (52.1 s) |
| 4 | 0x0B (vertical) | 0x2F (iteration 28), 0x23 (iteration 397) | Not complete: both rooms + KON, 8705 frames (145.1 s) | Only 45 minutes; no GA seed |
| 3 (100% rules, `goexplore_l3_002`) | 0x09 | both | **Both rooms properly + KONG, 2935 frames (48.9 s)** | The 44.5 s route above fell out of room 0x26 and does not count |
| 4 (100% rules, `goexplore_l4_005`) | 0x0B | both | **Both rooms properly + KONG, 8189 frames (136.5 s)** | Needed: Expresso in the cell key, tapped A, room share, falls fail rooms; GA polish 8352 to 8189 |

What worked on all three levels:

- Discover mode found every bonus room the user said exists, with no hand research.
- `room_weight` (cells inside a bonus room) was needed on level 2. It was on from the start on levels 3 and 4, and the rooms were explored at once.
- Go-Explore made the complete route faster for hours. The GA polish then gave 24 to 31 frames before its stall stop (10 to 23 minutes).
- Every new best route was replayed from the level start: 0 replay failures in the night. All 600 movie replays matched the training results.

## 8. Log

| Date | Experiment | Change | Result |
|---|---|---|---|
| 2026-11-22 | `goexplore_jj_001` iter 310 to 700 | Resumed with 14 workers (was 2), replay check wired in | Both rooms 3178 to 3006, room 1 only 2842 to 2658, room 2 only 2611 to 2549, no bonus 2327 to 2244. 0 replay failures. |
| 2026-11-22 | `goexplore_jj_001` polish mask 3 | New GA polish (spec 7.5) | 3006 to 2940 frames (49.0 s) in 252 generations, stall stop. 0 replay failures. |
| 2026-11-22 | `goexplore_jj_001_polishrec` | Polish re-run from the iter-310 route (3178), with letters in the ranking and top-5 recording per generation | Both rooms + KONG 3099 frames after 174 generations (stall stop). Kept all four letters. Movie: `data/movies/goexplore_jj_001_polishrec/polish3_generations.mp4`. |
| 2026-11-22 | `ppo_bench` | Phase 3 PPO, 14 envs, CUDA, short benchmark | About 650 to 700 steps/s (2.5 M steps per hour, 20 M in about 8 h). The Phase 3 env stops on any map change, so it cannot enter bonus rooms: Track B needs its own env. |
| 2026-11-22 | `goexplore_jj_002` (migrated from `_001`) | Letters in the cell key | The best routes already had letters by chance: both rooms + KONG 2940, room 1 + KON 2658, room 2 + KOG 2549, no bonus + KO 2244. |
| 2026-11-22 | `ga_ff_001` (Freezing Fun) | JJ GA settings, stall boost off | First clear at generation 58 (70.6 s), 67.7 s at generation 183, stopped at 212 (22:32 UTC). |
| 2026-11-22 | `goexplore_ff_001` (Freezing Fun) | Seeded with the best `ga_ff_001` genome, bonus maps discovered, letters in key and ranking | Started 22:33 UTC, 14 workers. |
| 2026-11-22 | `goexplore_ff_001` iter 0 to 280 | Default 8 actions | All 4 letters at iteration 31 (74.8 s) and 67.5 s at 261; fastest finish 65.8 s. No bonus room in 280 iterations; new cells fell to about 5 per iteration. |
| 2026-11-22 | `goexplore_ff_001` from iter 280 | `EXTENDED_ACTIONS` (IDs 8 to 12: left+A, left+B, up, B, down+A) for random play. Backup: `goexplore_ff_001_backup_iter280`. | The bonus room (map 0x21, the only one in this level) found at iteration 422 (23:00 UTC), entered with a running jump (action 4) from cell (63, 4), x about 2016. The new actions were not used for the entry, so the change is not proven to be the cause: 142 more iterations could explain it too. |
| 2026-11-22 | `goexplore_ff_001` from iter 470 | `selection.room_weight: 20` (cells on any map but the main map). Backup: `goexplore_ff_001_backup_iter470`. | Room cells 3 to 17 in 35 iterations (before: 3 cells, no new cell in 48 iterations). |
| 2026-11-22 | `goexplore_ff_001` iter 1037 | (same) | First complete route: bonus room + KONG, 5220 frames (87.0 s), 23:02 UTC. 615 iterations after the room was found; the routes with the room bit had to cross the second half of the level again from the return point. |
| 2026-11-23 | `goexplore_ff_001` iter 1037 to 5630 | (same), stopped 01:15 UTC | Complete route (room + KONG) 5220 to 3972 frames (66.2 s). Fastest KONG route without the room 3966; fastest finish 3932 (65.5 s). The room costs only 6 frames on the best route. 1.4 to 1.6 s per iteration, 0 replay failures. |
| 2026-11-23 | `goexplore_ff_001` polish category 61 (room + KONG) | GA polish, 01:15 to 01:38 UTC | 3972 to 3948 frames (65.8 s) in 125 generations, then the 50-generation stall stop. 0 to 1 of 56 children finish per generation (as on JJ). Go-Explore resumed for the last 20 minutes. |
| 2026-11-23 | `ga_l3_001` (level 3, map 0x09) | Same GA settings as `ga_ff_001` | Started 02:01 UTC. First clear at generation 109 (3376 frames, 56.3 s). |
| 2026-11-23 | `ga_l3_001` | (same) | 3126 frames (52.1 s) at generation 189, then about 1 frame per 10 generations; stopped at 216 (02:31 UTC). |
| 2026-11-23 | `goexplore_l3_001` | Seeded with the best `ga_l3_001` genome; discover mode, extended actions, room_weight 20 from the start | Started 02:33 UTC. |
| 2026-11-23 | `goexplore_l3_001` | (same) | Room 0x38 at iteration 1, room 0x26 at iteration 222 (02:39 UTC). Room 0x38 + KONG 2756 frames at iteration 199. |
| 2026-11-23 | `goexplore_l3_001` iter 486 | (same) | First complete route: both rooms + KONG, 3977 frames (66.3 s). |
| 2026-11-23 | `goexplore_l3_001` iter 1476 | (same) | Complete route 3977 to 2886 frames (48.1 s) in 990 iterations (03:02 UTC). 0 replay failures. |
| 2026-11-23 | `goexplore_l3_001` iter 6120 | (same), stopped 04:34 UTC | Complete route 2886 to 2714 frames (45.2 s) from 03:02 to 04:04, then 1 frame in 30 minutes. GA polish (category 63) from 04:34. |
| 2026-11-23 | `goexplore_l3_001` polish category 63 | GA polish 04:34 to 04:44 UTC | 2714 to 2683 frames (44.7 s) in 110 generations, then the stall stop. Go-Explore resumed until 05:00. |
| 2026-11-23 | `goexplore_l3_001` final | stopped 05:00 UTC, iteration 6911 | Complete route (both rooms + KONG) 2667 frames (44.5 s). GA (no rooms) was 3126 frames: the complete route is 7.6 s faster than the GA route without rooms. |
| 2026-11-23 | `goexplore_l4_001` (level 4, map 0x0B, vertical) | No GA seed, discover mode, extended actions, room_weight 20 | Started 05:00 UTC. |
| 2026-11-23 | `goexplore_l4_001` final | stopped 05:45 UTC, iteration 1519 | Rooms 0x2F (iteration 28) and 0x23 (iteration 397). The first finish came right after room 0x23 was found. Best: both rooms + KON-, 8705 frames (145.1 s). No cell with all four letters (G missing) in 45 minutes. Needs more time: a vertical level is slower to explore, and Go-Explore started without a GA route. |
| 2026-11-23 | `goexplore_l4_001` from iter 1560 | `selection.seen_power: 0.5` (weight (times_seen + 1)^-0.5). Backup: `goexplore_l4_001_backup`. | Before: 1519 iterations, the whole map covered, letters only in the order K, O, N; G never touched (no cell on any map has G). |
| 2026-11-23 | `goexplore_l4_001` from iter 2630 | Three changes at once (not tested apart): `seen_power` 1.0, `budget_genes` 80, actions 13 to 17 (up+right, up+left, up+A, down+right, down+left). Backup: `goexplore_l4_001_backup2`. | Before: no new position in 40 iterations; top strip (rows 1 and 2) visited only at column 8; still no G. |
| 2026-11-23 | `goexplore_l4_002` | 16 px cells, seeded with the best `goexplore_l4_001` route (both rooms + KON, 8131 frames) and its bonus maps (`seed_route.route_from`). `goexplore_l4_001` stopped at iteration ~3370 (resumable). | `goexplore_l4_001` (32 px): no new position in 730 iterations after the changes, every cell visited, G never touched. Guess: G sits in part of a cell that was visited elsewhere. |
| 2026-11-23 | `goexplore_l4_002` iter 850 | `room_weight` 20 to 60. Backup: `goexplore_l4_002_backup`. | Diagnosis (object table, not given to the agents): the missing G is a letter object in bonus room 0x23 at (384, 144), right of a gap. Runs that try to cross fall out of the room (back to the main map, no death), so the right side was never visited. Letters inside rooms are counted correctly (the cell key reads the RAM bits on every map). |
| 2026-11-23 | `goexplore_l4_003` | Fresh archive: `fall_fails_room`, `bonus_bit_weight` 8, `room_weight` 60, 16 px cells, `seen_power` 1.0, seeded with the best `goexplore_l4_002` route (re-scored: room 0x2F + KON). | Started about 08:50 UTC. Goal: both rooms completed + KONG. Level 3's "complete" route is not complete under this rule (fell out of room 0x26) and needs a re-run. |
| 2026-11-23 | `goexplore_l4_003` (restart) | Bug fix: the room floor was read only 60 frames into a room within the same run. Runs that started from a saved state inside a room and fell early kept the bit. The replay check rejected every such finish (about 40 warnings in 90 iterations). Now read on any room frame until known. Archive deleted and restarted. | |
| 2026-11-23 | `goexplore_l4_003` (restart 2) | Second bug: a saved room state can be the room's last frame; a run from it is back on the main map after one tick, with the last room y still unset. The runner now takes the room y and floor from the loaded state. Tested on 10 such states. Archive deleted and restarted. | |
| 2026-11-23 | `goexplore_l4_003` from iter ~2050 | `hold_min` 1, `hold_max` 24 (were 2 and 16). Backup: `goexplore_l4_003_backup`. | 2050 iterations (with the fall rule): room 0x23 never crossed; its cells end at x about 300, all falls. 0 replay failures. |
| 2026-11-23 | `goexplore_l4_004` | `level.room_fall_ends_run` (user idea): a fall out of a bonus room ends the run (S13), like a death. Fresh archive, same seed route (now stops at its fall out of room 0x23, frame 7899). `goexplore_l4_003` stopped at iteration 2152. | Reason: runs that failed a room went on exploring routes that cannot reach 100%; with 60x room weight most room runs fell and then spent their budget on the main map. |
| 2026-11-23 | `goexplore_l4_004` from iter ~150 | `level.require_all_rooms` and `level.require_all_letters` (user rules): a finish counts only with every known room completed and every KONG letter seen in any cell so far. On a new room or letter, finishes that miss it are dropped. Not-counted finishes show as stop `S05-incomplete`. | Resumed; the old finish (room 0x2F only, 2 letters) was dropped. |
| 2026-11-23 | `goexplore_l4_004` from iter ~460 | `selection.room_share: 0.4`: 40% of each iteration's runs start in rooms that no cell has completed (else in all rooms). | Measured before: room 0x23 cells had median times_seen 211 (main map 26), so `seen_power` cut their weight by about 8 and room 0x23 got only 10.6% of the selection weight (about 5 to 7 runs per iteration). |
| 2026-11-23 | `goexplore_l4_005` | Expresso (state 0x16) in the cell key (animal flag 2), Expresso loss on the same map = hit (S03), `selection.animal_weight: 4`. Fresh archive, seeded with the best `goexplore_l4_003` route. | User spotted an ostrich (Expresso) crate in room 0x23. 104 of the room's cells were reached riding Expresso, but without the flag they shared cells with on-foot positions, so faster on-foot arrivals replaced them (the Jungle Jaunt Rambi lesson again). State 0x16 stays set for the whole ride (checked over 350 frames of jumps). |
| 2026-11-23 | `goexplore_l4_005` iter 900 | (same) | Room 0x23: 868 cells (608 riding Expresso; every run before stayed at about 150), coverage up to the room's top edge and x about 380 at the bottom right. No proper room exit or G yet. 0 replay failures. |
| 2026-11-23 | `goexplore_l4_005` from iter ~1000 | Actions 18 to 20: right + tapped A, tapped A, left + tapped A (A pressed 4 frames, released 4, for the whole gene). Backup: `goexplore_l4_005_backup`. Determinism checked: 6 of 6 stitched runs equal to replays from the start. | User: Expresso can go much further. It flaps once per A press; a gene holds one button set, so a flap series needed many alternating genes (random play repeats the action 90% of the time). |
| 2026-11-23 | `goexplore_l4_005` iter 1689 | (tap actions) | Room 0x23 completed properly for the first time, 9 iterations after the tap actions: Expresso flies across the gap with right + tapped A. Route has K-N- (no G). Video: `data/movies/goexplore_l4_005/records/room23_first_completion.mp4`. |
| 2026-11-23 | `goexplore_l4_005` iter ~1800 | (same) | First cells with all four letters (12:41 UTC): G is in room 0x23, past the Expresso gap. 4 main-map cells already have both rooms + KONG. |
| 2026-11-23 | `goexplore_l4_005` from iter ~2360 | Removed the Expresso-loss-is-a-hit rule (kept the old Rambi rule for Jungle Jaunt). | The only 5 main-map cells with both rooms + KONG ride Expresso; all 60 test runs from them stopped with S03 when the Kong left Expresso (state 0x16 to 0x29). Losing an animal is not a death. |
| 2026-11-23 | `goexplore_l4_005` iter 2406 | (same) | **First 100% route on level 4**: both rooms completed properly + KONG, no deaths, 8513 frames (141.9 s), replay verified (13:10 UTC). 16 iterations after removing the Expresso hit rule. Video: `data/movies/goexplore_l4_005/records/level4_100pct.mp4`. |
| 2026-11-23 | `goexplore_l4_005` race | `dkl-goexplore-movies <run> --race-finish-time` (new): iteration-best 100% runs, colour `finish_seconds` with RdYlGn_r | 30 completers at 13:26 UTC, 139.2 to 157.1 s. Level 4 optimisation until 15:15, then level 3 (`configs/goexplore/level3_full.yaml`) until 17:15. |
| 2026-11-23 | `goexplore_l4_005` iter 2700 | | Process killed (out of memory, no traceback) during the 700 MB archive save while a movie rendered. Cause: 28 orphaned GA workers (7.4 GB). Killed them (12 GB free) and resumed from iteration 2690. |
| 2026-11-23 | `goexplore_l4_005` from iter ~2730 | `selection.room_share_done: 0.1` (new): once every room was completed by some cell, 10% of runs start in rooms instead of 40%. | Both rooms done; the climb (most of the route) needs the runs for speed. User: much room for improvement while climbing. |
| 2026-11-23 | `goexplore_l4_005` iter 2698 to 3340 | room_share_done 0.1 | 100% route stayed at 8352 frames for 640 iterations although about 200 cells got faster per iteration. 48 counted finishes per 100 iterations. Gains in the middle of an 8352-frame route reach the exit slowly (runs cover about 600 frames). GA polish (category 63) from 14:41. |
| 2026-11-23 | `goexplore_l4_005` polish category 63 | GA polish 14:41 to 16:22 UTC | 100% route 8352 to 8189 frames (136.5 s) in 392 generations (stall stop). Polish beat Go-Explore here: Go-Explore had no gain in 640 iterations. |
| 2026-11-23 | `goexplore_l3_002` | Level 3 with the 100% rules (`configs/goexplore/level3_full.yaml`), seeded with the `goexplore_l3_001` route | Started 16:22 UTC, 2 hours. |
| 2026-11-23 | `goexplore_l3_002` iter 42 | (100% rules) | Level 3 true 100% route: both rooms completed properly (no fall) + KONG, 4170 frames (69.5 s), 16:30 UTC. The old `goexplore_l3_001` route (2667 frames) fell out of room 0x26. |
| 2026-11-23 | `goexplore_l4_005` final race | `dkl-goexplore-replays --iteration-best 300 --with-polish 63` + `dkl-goexplore-movies --race-finish-time` | 154 unique 100% completers (39 from the polish), 136.5 to 162.4 s. Rendering 300 full routes with 3 workers took about 40 minutes next to training. |
| 2026-11-23 | `goexplore_l3_002` final | stopped 18:22 UTC, iteration 4700 | Level 3 100% route (both rooms completed properly + KONG): 4170 to 2935 frames (48.9 s). 0 replay failures. |
| 2026-11-23 | `goexplore_ff_001` polish category 61 (2nd run, fall rule on, taps) | 19:19 to 19:55 UTC, stopped by request at generation 260 | 3946 to 3940 frames (65.7 s). Small gain: the route had about 6400 Go-Explore iterations and a polish before. |
| 2026-11-23 | `goexplore_ff_001` race | `--iteration-best 300 --with-polish 61 --only-complete` (new filter: runs logged before the 100% rules include incomplete finishes; only 886 of 3473 were complete) | 300 100% runs, 65.7 to 91.8 s. |
| 2026-11-23 | `goexplore_jj_002` 5 polish passes (category 63, seeds 11 to 15, fall rule on, all actions) | 20:16 to 20:44 UTC | 2930 to 2928 frames (48.8 s): passes 1 and 2 saved 1 frame each, passes 3 to 5 nothing. The route is at the limit of local key-list edits. Driver: run the polish to its stall stop, move `polish/mask63` to `mask63_pass<n>`, repeat with a new seed. |
| 2026-11-24 | `ppo_route_jj_001` | PPO on the `goexplore_jj_002` route, 1 M steps smoke (BC warm start, reverse curriculum, archive starts) | No level-start finish yet. Frontier 234 to 144. Level-start runs reach 45% (bonus room 0x28 rope). 700 steps/s. Found the letter glitch reward (Section 5.0). |
| 2026-11-24 | `ppo_route_jj_002` | Same, letter fix, 20 M steps | Started 20:00 UTC. Frontier 243 to 134 in 2 M steps, slowing (Section 5.0). Stopped at 2 M, resumed with the local curriculum success rule: frontier 134 to 98 in 400 k steps; first 100% from the level start at 2.75 M (3918 frames, 1 of 32). Stalled at 98 (rope, Section 5.0); resumed at 3.25 M with rope waypoints; still at 98 after 500 k steps; resumed at 3.75 M with the interleaved cloning loss (too strong: memorised the demo, see Section 5.0); resumed again from 3.75 M with weight 0.1 and mid-start delays (no collapse; entropy settled at -0.8; frontier 86, level-start best 63% at 4.5 M). Resumed at 4.5 M with cloning at hard spots only: entropy back to -1.7 to -2.0, hard spots found by themselves (109 rope catch at 65 to 67%, 35 at about 32%); level-start best 83% at 4.75 M, second 100% finish at 5.25 M (4748 frames, 1 of 32), but frontier at 86 for 1.75 M steps. Resumed at 6.25 M with cloning weight 0.5 and 5% hard-spot starts (1 to 5 waypoints before a spot); hysteresis on hard spots (on above 0.3, off below 0.2). |
