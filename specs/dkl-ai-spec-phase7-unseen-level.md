# DKL AI Project: Phase 7, Finish an Unseen Level (World 1)

| Item | Value |
|---|---|
| Status | The user approved the test level, the success rule and the start rule for hint dropout (2026-12-07). |
| Writing standard | ASD-STE100 (Simplified Technical English) |
| Goal | One PPO agent finishes a level that it did not see in training. |
| Scope | Levels of world 1 only |
| Replaces | Section "Phase 7" of `specs/future_spec.md`, when the user approves this spec |

## 1. Levels

| No. | Level | Type | Use |
|---|---|---|---|
| 1 | Jungle Jaunt | Jungle | Training (in progress) |
| 2 | Freezing Fun | Snow | Training (in progress) |
| 3 | Simian Swing | Jungle, swinging ropes | Training (in progress) |
| 4 | Deck Trek | Ship, vertical | Training (prepared: `configs/ppo/multi4.yaml`) |
| 5 | Rope Ravine | Snow, moving ropes | Training |
| 6 | Tire Trail | Jungle, tyres | Training |
| 7 | Riggin' Rumble | Ship, tyres | Training |
| 8 | Congo Carnage | Jungle, swinging ropes | **Test level** (approved) |
| 9 | Arctic Barrel Arsenal | Snow, barrel cannons | Training |

Source: Super Mario Wiki, page "Gangplank Galleon Ahoy!".

Rules for the test level:

1. Do not use the test level in training.
2. Do not make a Go-Explore route of the test level.
3. Do not select a checkpoint or a setting by its result on the test level.

## 2. Inputs that depend on a level

The agent gets the screen and 35 numbers (`RouteObservation`).

| Input | Numbers | On an unseen level |
|---|---|---|
| Offset to the next 3 route points | 9 | Not available |
| Progress on the route | 1 | Not available |
| Frames ahead of the route | 1 | Not available |
| Position in the level (x, y) | 2 | Available. The agent can memorise it. |
| Level time | 1 | Available. The agent can memorise it. |
| Other inputs: speed, state, buttons, letters, rooms, partner | 21 | Available |

The first five rows are the hints (14 numbers). The final agent must play without them. The routes can still give rewards, start states and example runs on the training levels.

## 3. Steps

| Step | Work | Start condition |
|---|---|---|
| 1 | Train levels 1 to 3. Add level 4. | Level 4: level 2 or 3 is completed reliably from the level start (Section 5). |
| 2 | Measure the agent without hints. Do not change the training. | A level 2 or 3 that is completed reliably |
| 3 | Hint dropout (Section 4) | Levels 2 and 3 are both completed reliably, and the dropout does not disturb the training of level 4 |
| 4 | Train a larger network without hints. Use the agent of step 1 or 3 as the teacher. | Step 2 |
| 5 | Add the other training levels. Use many start positions in each level. | Start states of the levels |
| 6 | Run 100 agents on the test level. Make a race movie. | Step 4. Repeat after each new level. |

## 4. Hint dropout

Idea of the user (2026-12-07). Some training runs get no hints. Thus the agent cannot depend on the hints. The method is the same as dropout in a neural network, but for inputs. Start it only when the condition of step 3 is true.

| Item | Proposal |
|---|---|
| Unit | Remove the hints for a full run, not for single steps. |
| Flag | Add one input that shows if the hints are on. |
| Groups | Remove the route inputs, the position inputs, or all hints. Select the group at random for each run. |
| Schedule | Start with 10 to 20% of the runs. Increase the part in steps. |
| First level | Level 1. It is reliable and it has a teacher. |
| Teacher | The teacher keeps the hints. The agent learns the same actions without them. |
| Test | Add a test without hints for each level. |
| Stop rule, level 1 | Decrease the part if level 1 with hints falls below 85% in four tests. |
| Stop rule, level 4 | Stop the dropout if the curriculum of level 4 slows down after the start of the dropout. Compare it with the four tests before. |

Risks:

- The agent can learn two behaviours: a good one with hints and a weak one without hints.
- The agent can still memorise the image of each level. Only more levels decrease this risk.

## 5. Evaluation

| Metric | Definition |
|---|---|
| Completed reliably (training level) | At least 50% of the runs from the level start reach 100% in four tests in sequence (96 runs) |
| Success on the test level | Part of 100 runs that reach the exit. Bonus rooms and letters are not necessary. |
| Distance on the test level | Part of the level width that a run reaches. Do not use a route. |
| Baseline | Level 1 agent on levels 2 and 3 without training: 12% of the route |

## 6. Larger network

Only about 80 000 of the 6.7 million weights are in the image layers. Step 4 uses more image layers. A short memory (recurrent layer) is an option. Measure the steps per second before the long run.

## 7. Decisions of the user (2026-12-07)

1. Congo Carnage is the test level.
2. The exit is sufficient for a success on the test level.
3. Hint dropout can start when levels 2 and 3 are both completed reliably, if it does not disturb the training of level 4.
