# Training Strategy: What Works and What Does Not

Writing standard: ASD-STE100. Times are level frames at 60 fps. Write the result of each experiment here, with the evidence (run and measurement). The full history is in git (commit `b41275a` and before).

## 1. Recipe for a new level

1. Make a start state. Use a route with all four letters for the level before, or the new level starts with letters set. Save at the first frame that accepts input.
2. Find a route with the GA. Seed Go-Explore with it and use all 14 workers.
3. Use discover mode and `room_weight` for the bonus rooms. Put every collectible in the cell key and in the ranking. If not, Go-Explore removes it as a detour.
4. Run the GA polish when Go-Explore stops improving.
5. Train PPO on the route (Section 4). Add the level to the multi-level run (Section 5).

## 2. Search: Go-Explore and GA

| Lesson | Evidence |
|---|---|
| Go-Explore finds the bonus rooms and makes the route faster for hours. It scales almost linearly with the workers. | `goexplore_jj_001`: both rooms by iteration 141, 3178 to 3006 frames. 14 workers: 1.5 to 2 s per iteration (2 workers: 6 to 8 s). |
| The GA finds a first route, then stops improving. One changed hold time moves all later inputs. | `ga_jj_001`: first clear at generation 126, stall at 3010 frames |
| GA: use a low mutation rate in the part that works (`calm_factor` 0.02) and crossover 0.2. Stall boost and a random focus window do not help. | Phase 3 runs |
| The GA polish gives small gains (6 to 163 frames). On a long vertical level it beats Go-Explore. | Level 4: 8352 to 8189 frames |
| An animal in the cell key is necessary. Without it, a faster arrival on foot replaces the arrival on the animal. | Rambi (level 1), Expresso (level 4) |
| Tapped-A actions are necessary for Expresso. It flaps once per press. | Level 4 room 0x23: done 9 iterations after the change |
| A fall out of a bonus room fails the room. End the run there (`room_fall_ends_run`). | Level 4 room 0x23 |
| Stop a run by its full process group. Orphan workers hold memory. | 28 orphans held 7.4 GB |

## 3. Diagnosis

1. Use fixed starts and count the passes (for example 8 or 16 runs per start).
2. Make a movie of the place where runs stop. The movies found the held-A bug (level 3) and the Kritters (level 2).
3. Use scripted inputs to find the point of no return of a hard spot. Practice after that point teaches nothing.
4. Judge on many runs from the level start. One test of 24 runs is noisy.

## 4. PPO on one level (level 1)

| Lesson | Evidence |
|---|---|
| Curriculum success must be local: 36 waypoints past the start, not a full finish. Threshold 0.3, not 0.6 or 0.15. | Frontier moved again; 0.15 left half-learned jumps |
| Waypoints need a rope flag. A rope ride makes no new cells. | Level 1 rope: stuck for 750 k steps without it |
| Clone only near measured hard spots. Strong cloning of the full route memorises it, and exact demo starts hide this. | All 33 level-start runs hit at frame 100 |
| Use random delays of 0 to 8 frames before route starts. Watch the entropy (alarm above about -0.5). | `ppo_route_jj_002` |
| Use path shaping over the run-up of a hard spot (`path_back` 24) and starts from the policy's own states there (`own_back` 24, 15 to 25%). | Rope probe from waypoint 86: 1/16 to 7/16 |
| Clone the agent's own 100% runs. | Rolling 100% rate 26.6% to 42.6% |
| A change of the time reward must not change the size of the finish reward. | S1: value loss 30 to 224, 100% rate 34% to 0% |
| Clone the fastest 10% of the own passes (`pace`, weight 1.0). Do not clone the route for speed. | 74% to 91% at 100%; route cloning gave 12% |
| Momentum rewards make the agent run instead of hop. | S3, S4: mean 3275 to 3012 frames |
| Late inputs (3% of changes) are acceptable. Use learning rate 1e-4 when KL stays above about 0.02. | S6: KL 0.03 to 0.006, 59% at 100% |
| The policy reacts. It does not replay a timing. | Start delays of 0 to 120 frames make no difference |

Result (S11, 51.25 M steps): 91% at 100%, mean 46.6 s. Record 45.55 s. The Go-Explore route: 48.8 s.

## 5. One policy for several levels (`ppo_multi_002`, `configs/ppo/multi.yaml`)

| Step | Change | Result |
|---|---|---|
| — | Level 1 policy on levels 2 and 3, no training | 12% of the route. It does not transfer. |
| M1 | Levels 1 to 3 together | Level 1 fell from 92% to 58% in 250 k steps |
| M2 | Frozen teacher for level 1 (KL on level 1 states) | Level 1 stays at about 86 to 92% |
| M3 | Warm start: clone the full route of levels 2 and 3 for 300 k steps | Not enough |
| M4, M5 | Practice only from the frontier on. No speed rewards on a level that is not learned (`speed: false`). | The frontiers moved again |
| M6 | A stall is a failure (`stall` -10) | Fewer stalls on level 2 |
| M7 | The policy sees the buttons it holds (`button_inputs`) | Level 3 ran off treetops with A held: fixed. Both curricula reached the level start. |
| M8 | Level start for about 40% of the episodes | Level 2: 2.9% to 8.1% at 100%. Level 3: no gain. |
| M9 | Levels one by one: 3 / 14 / 1 workers for levels 1 / 2 / 3 (18 games) | Level 2: 10.1%, distance 37% to 45%. Level 3: 6.4% with one game. |
| M10 | Targeted practice (Section 6) | 112.0 to 115.75 M (360 runs per level): level 2 10.1% to 24.2%, distance 45% to 57%. Level 3: 6.4% to 9.2%. Level 1: 88%. It works. |
| M11 | Hard-spot mark 0.12 (was 0.2) from 129.75 M: no level 2 spot passed 0.2 after 119.6 M, so the practice had stopped | Level 2 marked 133-139 (bonus entrance) and 164-171 again. Level 3 first fell to 0 to 3% (12% mark and 1 to 4 games), then rose to 35% distance |
| M12 | 18 to 32 training games (light game workers, Section 7) | 527 to about 730 steps/s. From 134 M level 2 fell from 16/32 to 2-3/32: entropy -0.13 to -0.21, approx KL 0.007 to 0.012, value loss 80 to 99. Rolled back to 133 M; level 3 paused (all compute on level 2) |
| M12b | KL brake (`ppo.target_kl` 0.015) after the 133 M rollback | Level 2 rose from 16/32 to 78% at 100% over 147 M (100 of 128 in the last four tests). The brake stopped 7 to 11% of the rounds, most right after the restart. No new collapse |
| M13 | Level 2 learned: frozen teacher (the 147.5 M checkpoint), 6 games. Level 3 back with 22 games (state from before the rollback). Level 1: 4 games | Started at 147.5 M. Rule: replace a teacher only when a newer checkpoint has at least the same 100% rate, at least the same average distance of all runs (added 12 Dec) and a faster mean time in a 256-run race. Teacher check at 223 M (12 Dec, 256 runs each; 100%, distance, mean): level 1 teacher 92.2%, 97.0%, 46.57 s vs 223 M 89.5%, 95.7%, 46.71 s; level 2 teacher 73.4%, 84.4%, 58.91 s vs 223 M 67.2%, 83.6%, 58.91 s. Both teachers stay. 149 M: lr 7e-5 (brake in 95% of rounds). 151 M: target_kl 0.02 (brake still in 73% of rounds) |
| M14 | Level 3 hard spots (user idea). A stuck run explores: after 2 s without a new waypoint, a random action (held 4 steps) replaces the policy action with probability 0.2. The trainer stores the played action. The stall stop is 10 s (was 5 s). Level 3: more hard-spot practice (hard_spot 0.15, own_hard_spot 0.35, 8 cloning batches, hazard mark 0.07) | From 184 M. Reason: race at 183 M (128 runs, 34 at 100%): 41 runs held "run right" (99% of their actions) against the first ledge and never jumped; 12 fell out of the room with dissolving platforms; about 9 stuck after a vine fall. First hour (184.5 to 186.5 M, four tests): level 3 at 26% (was about 20%), level 2 at 65% (was 67%), level 1 at 80% (was 86%); brake in 47% of rounds (was 5%). 186.5 M (M14b): explore_probability 0.1, level 3 cloning batches 6. 190 M (M14c): level 3 cloning batches 4 (brake 31% for an hour), level 1 teacher batches 14 (level 1 at 77-81% over the tests since M14). At 190 M level 3 had 40 of 128 at 100% over four tests (31%) and its best single test (13 of 32). Interim result (race at 193.5 M, 128 runs): 40 at 100% (was 34). Stuck at the first ledge: 2 (was 48), so the agents now jump. But 32 runs are hit in the air at the same ledge (x 395, about 6 s; was 7), so the jump timing meets an enemy. Bonus room falls 13 (was 12) and vine stalls about 12 (was about 10): no change there. Four tests at 193.5 M: level 3 35% (best), level 1 89%, level 2 64%; brake 27%. 200 M: the run reached its step limit (total_steps 200 M) and stopped; the limit is now 300 M (test at 200 M: level 1 28, level 2 25, level 3 12 of 32). Result: (to do) |
| M15 | Level 2 gets more weight (user: keep level 2 above 65%). Games: level 2 6 -> 10, level 3 22 -> 18. Level 2 teacher batches 8 -> 14 (as level 1 in M14c) | From 208 M. Reason: level 2 at 59% over four tests at 207.5 M (19, 21, 19, 17 of 32; 66% over eight). Level 1 rose from 77-81% to 87-92% after the same teacher change. M15b (208.5 M): level 1 teacher batches 14 -> 10 (user: relax level 1 a little; it was at 87-92% since M14c, 77-81% with 8). M15c (208.5 M): level 2 also clones its own best runs (new switch imitate: true; before, only levels without a teacher did); levels 2 and 3 clone at every update instead of taking turns (imitate_every_update), so level 3 keeps its share; SIL batches 4 -> 8. User: show the great runs of levels 2 and 3 more often, keep level 1 above 80%. M15d (209 M): the store of own 100% finishes (cloning, SIL, teacher mix) keeps the fastest runs, not the newest (own_runs.keep: fastest). Pace = run frames / reference frames over the same stretch, because practice runs start partway. User: always teach from the fastest runs. M15d is the code default from 11 Dec (own_runs.keep: fastest), also for level 4. Result: (to do) |
| S1 | Level 3 specialist `ppo_l3_spec_001` (user, 12 Dec): the generalist trains on level 3 only (32 of 32 games, 64 runs per test) from its 226.5 M checkpoint, to 75% over four tests. Then it becomes the frozen level 3 teacher of the generalist for a few million steps. S1b (232 M): own-run store `keep: mixed` (half newest finishes at any speed, half fastest) for reliability | Start: generalist 49.2% over four tests. 226.5 to 232 M with `fastest`: 60.5% at 230 M, then 57.4% at 231.5 M while the mean full run fell from 48.7 to 47.1 s (store pace 0.88 to 0.84: the store pushed speed, not reliability). Fastest full run 45.55 s (level 3 record; was 46.17 s). S1b result: tests 48-66% before, 66-69% from 233.5 M; four-test rate 57.4% (231.5 M) to 67.6% (235 M); speed kept (record 45.25 s). Stopped at 238 M (plateau 62 to 68%). Races (256 runs; 100%, distance, mean): 233.5 M 61.7%, 75.6%, 46.84 s; 234.5 M 64.1%, 76.5%, 46.39 s; 238 M 66.0%, 75.8%, 46.62 s, best 44.85 s. Mixed store set for the generalist too (multi.yaml, multi4.yaml) from its next resume (user, 12 Dec). |
| M16 | Generalist resumes at 226.5 M with three frozen teachers: level 3 gets the specialist 238 M checkpoint (highest 100% rate of the three raced; user: reliability first), weight 1.0, 14 batches, imitate and targeted on, as level 2. Games 4 / 10 / 18 (level 3 keeps most, user). All levels: own-run store `keep: mixed` | Result: (to do) |
| M17 | Level 4 joins at a low rate (user, 12 Dec, 228 M): 2 of 32 games (level 2: 10 -> 8), reverse curriculum from the exit (frontier 380 of 393), route cloning for 300 k steps. The user rule "level 4 only when level 3 holds 65%" is set aside (level 3 at 59%). Plan (user): when the backwards practice reaches the level start (frontier 0), train a level 4 teacher, as the level 3 specialist (S1), with the Go-Explore data | Result: (to do) |
| M18 | Level 4 gets more games (user, 13 Dec, 234 M): 2 -> 4 (level 3: 18 -> 16), up to 8 in steps of 2 every 2 M steps while levels 1 to 3 hold. Reason: frontier stuck at waypoint 350 since 230.5 M; frontier success rate 5% -> 20%, bar 30% (`curriculum.threshold: 0.3`; it only acts on level 4, the other levels have finished their curriculum). The threshold stays at 0.3 (user). 236 M (M18b): levels 1 to 3 held (87.5, 77.3, 70.3% over four tests), level 4 4 -> 6 games, level 3 16 -> 14. 238 M: ramp held at 6 games: thresholds passed (92.2, 69.5, 62.5%), but levels 2 and 3 each fell about 8 points since 236 M (user: only while the other levels do not slip) | Interim: with 4 games the frontier moved 350 -> 332 within 1 M steps (stuck since 230.5 M with 2). Level 3 rose to 70% with 16 games. Result: (to do) |
| M19 | Go-Explore route as level 4 teacher (user, 13 Dec, 240 M): whole-route cloning 240 to 241 M, then 12 hard-spot cloning batches (was 4), hard-spot mark 0.07. Reason: frontier stuck at 326 for 3 M steps (frontier success 3-17%, bar 30%). New teacher rule (user): a level gets a new teacher when its four-test full-run rate passes the teacher (confirmed by a 256-run race); level 4 swaps the route for a PPO teacher at 50% | 240.5 M: level 4 furthest run from the start 2% -> 12% in the first test with route cloning. Level 2 check: four tests 74.2% > bar 73.4%, but the 256-run race of 240.5 M gave 72.3% (distance 86.1%, mean 58.96 s; teacher 73.4%, 84.4%, 58.91 s): no swap. Level 3 check at 242 M: four tests 69.5% > bar 66.0% (last test 81%), but the 256-run race gave 63.7% (distance 74.6%, mean 46.63 s; teacher 66.0%, 75.8%, 46.62 s): no swap. Both triggers so far came from one high test; the races were 1 to 6 points lower. 243 M (four tests 66.4%): race 70.7%, distance 78.9%, mean 46.63 s: first swap, the generalist's 243 M checkpoint is the new level 3 teacher (bar 70.7%), from 243.5 M. Level 4: after the whole-route cloning ended at 241 M the gain faded (average distance 4.0% -> 2.5%, furthest 12% -> 2%). M19c (244 M, user): whole-route cloning back on until level 4 gets its PPO teacher; some memorising is needed on these levels (KONG letters, secrets). Cloning loss 2.75 at 240 M, 1.55 at 244 M. Result: (to do) |

## 6. Targeted practice (M10)

Problem: the hard-spot map counted all episodes. Most episodes start from route states, and from there the agent passes spots where level-start runs fail (level 2 Kritters: 7 of 7 from the route state, but 27 of 60 level-start runs lost). Also the losses spread over many waypoints, so no waypoint passed the threshold 0.2. Thus the hard-spot starts never ran.

Solution: measure the hard spots from level-start runs only. Count the losses in the next 8 waypoints per visit (`HazardMap(span=8)`). `starts.targeted.mode`: `"on"`, or `after_stall` (no new best of the 8-test mean for 16 tests). A learned level never switches.

Result: it works (M10). `after_stall` is now the default. A new level gets targeted practice when it stalls.

Note: write `"on"` with quotes in YAML. A bare `on` is `true`.

## 7. Hardware and memory

1. Profile before you optimise (`py-spy record -p <pid>` on the trainer and one game). On `ppo_multi_002` (130 M) the CPU was 72% idle and each game waited 82% of the time: the trainer process was the limit, not the emulator.
2. Own-run screens are 2-bit packed (`screen_pack`), not zlib. zlib took 15% of the trainer. Result: 527 to 645 steps/s with 18 games (+22%).
3. Game processes must not import torch (`light_worker`, `LightSubprocVecEnv`). Do not send SB3 classes to a game (VecMonitor sends `Monitor`). Result: 630 MB to about 150 MB per game; available memory 4 GB to 15 GB.
4. Tests: every 500 k steps, 32 runs per level on 2 test games per level (since 130.5 M).
5. The trainer uses about 3 GB. WSL has 24 GB.
6. Restart right after a checkpoint to free memory. No data is lost.
