# CLAUDE.md

Guidance for Claude Code in this repository.

## Project

Train AI agents to play **Donkey Kong Land** (Game Boy, 1995) in the PyBoy emulator, and render
movies that show many agent runs at the same time on the full level map.

Read `SPEC.md` (goals, rules, game facts, methods, phase 7 plan) before you change code.
Read `STRATEGY.md` (what works and what does not) before you change training. Both are in
ASD-STE100 (Simplified Technical English). Environment, folder layout and commands: `setup.md`.

## Status

- Phases 1 to 5 done: memory map, framework, backgrounds, GA, Go-Explore (100% routes of levels 1 to 4), movies.
- PPO: level 1 at 91% at 100% (mean 46.6 s). One policy for levels 1 to 3 (`configs/ppo/multi.yaml`), trained
  one level at a time; level 2 first.
- Phase 7 (current): an agent that finishes Congo Carnage without training on it. Never train on Congo Carnage.

Useful helpers: `dkl_core.tools.explore` (teleport, cancel_enemy_hit, list_objects), save states in
`data/states/`.

## Commands

```bash
uv run dkl-info          # ROM check and memory map status
uv run dkl-watch         # T1 RAM watcher (game opens in the noVNC desktop, port 6080)
uv run dkl-scan          # T2 memory scanner (interactive)
uv run dkl-diff          # T3 RAM diff (interactive)
uv run dkl-render --state jj_start_dk   # full level background -> data/backgrounds/map_01
uv run dkl-sweep         # Mode T teleport sweep (gameplay capture check)
uv run dkl-play --state jj_start_dk     # Mode H: play in the noVNC desktop and capture
uv run dkl-record --state l4_world_map_ready --name world1   # play and record every input (S saves a level start)
uv run dkl-random-agent configs/capture/random_agent.yaml --set parallel.workers=4
uv run dkl-train-ga configs/ga/jungle_jaunt.yaml      # resumes from population.json
uv run dkl-ga-report ga_jj_001                         # charts -> data/runs/ga_jj_001/report.png
uv run dkl-train-goexplore configs/goexplore/jungle_jaunt.yaml   # resumes from archive.pkl
uv run dkl-goexplore-report goexplore_jj_001           # charts -> data/runs/goexplore_jj_001/report.png
uv run dkl-goexplore-video goexplore_jj_001            # best route per bonus mask -> data/movies/YYYYMMDD_<id>/
uv run dkl-goexplore-replays                           # replays for the movie tool (best routes + 128 archive paths)
uv run dkl-goexplore-movies goexplore_jj_001           # movies with the bonus rooms as panels
uv run dkl-record-route configs/goexplore/level4_rooms.yaml --room 0x23 --speed 0.5  # emulator video of a route, with keys and objects
uv run dkl-progress --goexplore goexplore_l4_004       # progress sheet (GA + Go-Explore charts)
uv run dkl-export-viewer goexplore_jj_001 --panels     # browser viewer data with panels
uv run dkl-ga-movies ga_jj_001 --generation 40         # compilation, latest best, ghosts of gen 40
uv run dkl-render-movie configs/movie/generation_ghosts.yaml
uv run dkl-export-viewer ga_jj_001 --every 5 --out apps/viewer/public/data
uv run dkl-train-ppo configs/ppo/jungle_jaunt.yaml    # GPU container
uv run dkl-train-ppo-route configs/ppo/jj_route.yaml  # PPO on the Go-Explore route (waypoints, curriculum, BC); resumes
uv run dkl-train-ppo-route configs/ppo/jj_speed.yaml  # speed stage: faster 100% runs (STRATEGY.md 4); resumes
uv run dkl-train-ppo-route configs/ppo/multi.yaml     # one policy for levels 1, 2 and 3 (STRATEGY.md 5); resumes
uv run dkl-ppo-race configs/ppo/ff_transfer.yaml --runs 100   # level 1 policy on level 2 (transfer test)
uv run dkl-ppo-monitor configs/ppo/multi.yaml --level l8 --temperature 0.5 --checkpoint <ckpt>   # level 8 without hints (never trained)
uv run dkl-ppo-examples configs/ppo/multi.yaml --level l6 --race <race id>   # full runs of a race as examples for a level
uv run tensorboard --logdir data/runs --port 6006 --bind_all   # live training charts (port 6006 is forwarded)
uv run dkl-ppo-race configs/ppo/jj_route.yaml --runs 256   # 256 runs of the latest checkpoint -> <id>_race_<N>M
uv run dkl-ppo-race-movie ppo_route_jj_002_race_30M       # race movie: colour = finish time, follows the fastest 100% run
uv run dkl-ppo-race configs/ppo/multi.yaml --level ff --runs 100   # one level of the multi-level run
uv run dkl-ppo-race-scene ppo_multi_002_ff_race_149M      # objects around one run (dkl-ppo-race does this for the fastest run)
uv run dkl-ppo-records --movie                         # speed records over the training -> record list and race movie with standings
uv run pytest            # tests; ROM tests skip when data/rom/dkl.gb is missing
uv run ruff check --fix && uv run ruff format
uv run pyright
uv run marimo edit notebooks/01_memory_hunt.py --port 2718
```

Add new commands as `[project.scripts]` in the package that owns them, then run `uv sync --all-packages`.
`uv sync --all-packages` installs torch (CUDA build), Stable-Baselines3 and tensorboard: they are in the root's
default dependency group `gpu` (setup.md 2.3). Never add `--no-group gpu` or `--no-default-groups` here: that
uninstalls torch, also under a running trainer (17 Dec 2026). CPU-only torch (`--no-group gpu --group cpu`) is
discouraged. Check after a sync: `uv run python -c "import torch"`.

## Rules

- **Keep `STRATEGY.md` up to date.** After each training experiment, write down what worked and what did not, with the evidence. It is the playbook for training on the other levels.
- **Never commit the ROM, save states or anything under `data/`.** A pre-commit hook refuses `.gb`, `.gbc`, `.state` and `.sav` files.
- **No hard-coded RAM addresses.** All reads go through `dkl_core.memory.MemoryMap` and `memory_map.yaml` (spec rule A02). When an address is verified, set `status: verified` and fill in `verified_by` with the test or procedure.
- **No hard-coded data paths.** Use `dkl_core.paths`.
- **Movie names start with the date:** `data/movies/YYYYMMDD_<name>/YYYYMMDD_<file>.mp4` (`dkl_movie.naming.dated`, `dkl_core.paths.dated`). Compressed copies keep the prefix.
- **Package boundaries:** `dkl-core` must not import `dkl-agents` or `dkl-movie`. `dkl-movie` must not need PyBoy or torch.
- **Determinism matters:** the same save state plus the same inputs must give the same result. Do not add randomness without a seed.
- Training never runs inside a notebook. Notebooks (marimo, `.py` files) are for analysis and live views.

## Hourly training updates

When training runs, the user wants a status report and a dashboard update every hour.
The helper scripts are local only (under `data/`, not in git).

- **Start or resume:** `bash data/session_files/2026-12-10/scripts/multi.sh` in the background. It resumes
  from the latest checkpoint and restarts the trainer after a crash. Stop with `stop.sh` (same folder, in the
  foreground); it writes `data/runs/ppo_multi_002/STOP`. To stop "after the next checkpoint", wait for the
  `step <N>  evals took` line in `train.log`, then run `stop.sh`, and cancel the hourly job.
- **Delegation (user, 17 Dec):** the cron prompt spawns one Sonnet subagent (effort medium) that does the routine
  update and reports; it changes nothing but the dashboard and a trainer restart. Decisions (floors, teacher races,
  level 7 trigger, config changes) stay with the main session.
- **Schedule:** CronCreate, recurring, every 2 hours at minute 13 (user, 13 Dec 2026, 20:30; before: every half hour).
  The job lives only in the Claude session. Make it again in each new session. Its prompt: follow this section.
- **Dashboard:** https://claude.ai/artifact/EsEFBosLfKhCNLgsbd9X5q ("DKL training progress", dashboard type).
  Write it with the `ArtifactData` tool only. Before you change the page (`files/index.html`), read the type's
  `artifact-type/reference/one-writer.md`.

Each update:

1. Check the trainer: `pgrep -fc "dkl-train-ppo-rout[e]"` and `tail data/runs/ppo_multi_002/train.log`.
   If it stopped and the `STOP` file does not exist, restart it with `multi.sh`.
2. In `data/session_files/2026-12-11/board`, run `python3 latest4.py` (one row per level from the last four
   tests; level 4 too since 228 M, with `covered_pct`: the share of the route its backwards practice reaches), `python3 rates.py` (writes `docs/rates.json`) and `python3 compare.py` (writes `docs/compare.json`: level 1 alone vs levels 2, 3 and 5 by steps since each level started; level 5 since 17 Dec).
3. Write one `ArtifactData` batch, with `if_version` from a read: update `data/race/rateblocks/all` from
   `docs/rates.json` and `data/race/compare/all` from `docs/compare.json`; set the three `data/race/levels` rows from `latest4.py`; update `data/race/status/now`
   (`note`: steps, time in GMT+1, last-four-test rates, fastest full run per level and its change, anything
   notable; `updated`: ISO time in UTC). Then read `data/users/me/check` and `runs`. If the page failed, fix it.
4. Report to the user in 2 to 4 lines: the current time (GMT+1), steps, the full-run rate per level, the fastest
   full run per level (last four tests and all time, from `best_target_frames / 60` in `eval.jsonl`), and the
   level floors (since 17 Dec, user: 65% over four tests for every level, levels 1, 2, 3 and 5; act at once if one is below;
   for level 3 (user, 14 Dec): take games from level 1 or 2, or make its teacher stronger, and keep level 4's games high).
   Level 4 (since 228 M): its backwards practice (`covered_pct`, frontier) and furthest run.
   Level 4 ramp (M18, user, 13 Dec): 4 games from 234 M. Every 2 M steps (236 M, 238 M), if levels 1 to 3 hold
   (level 1 four-test rate at least 83%, level 2 at least 68%, level 3 at least 55%), give level 4 two more games
   from level 3, up to 8 (ended: M22, 14 Dec, user set level 3 and level 4 to 10 games each; limits like this one
   are temporary and lapse when training stalls). If a level slips, stop the ramp and tell the user. Each change: stop at a checkpoint
   (after its tests), edit `multi.yaml`, restart with `multi.sh`.
   The curriculum threshold stays at 0.3 (user, 13 Dec): no automatic lowering when level 4 is stuck.
   Teacher replacement (M19, user, 13 Dec; replaces the 10 Dec race rule). Check at every update, per level:
   - Levels 1 to 3: when the four-test full-run rate is above the teacher's bar, race the checkpoint of the
     last of those four tests (`dkl-ppo-race configs/ppo/multi.yaml --level <l> --runs 256 --checkpoint ...`).
     If the race rate is at least the bar too, it becomes the teacher: copy it to
     `data/runs/ppo_multi_002_<l>_teacher_<steps>/checkpoints/`, set `teacher:` in `multi.yaml`, stop at a
     checkpoint, restart. The race rate is the new bar. After a swap, the next check of that level waits for four
     tests with the new teacher (level 2: from 255 M, level 3: from 245.5 M). Bars now (256-run races): level 1 92.2%
     (`ppo_route_jj_s11` 51.25 M), level 2 75.8% (`ppo_multi_002_ff_teacher_252M`, since 13 Dec 19:10), level 3 70.7% (`ppo_multi_002_l3_teacher_243M`, the generalist's own 243 M checkpoint, since 13 Dec),
     level 5 71.1% (`ppo_multi_002_l5_teacher_340M`, the level 5 specialist's 340.5 M checkpoint, since 16 Dec; next check
     after four generalist tests on level 5 from 287.5 M).
   - Level 4: its teacher is the Go-Explore route (cloning, M19). When its four-test full-run rate reaches
     50% (SPEC "reliable"), race and freeze that checkpoint as its PPO teacher, as above, set
     `interleave_batches` back to 4 and `warm_start_until` to that step (whole-route cloning is on until then). Report each swap to the user with the numbers.
   Level 4 left training at 287.5 M (M27); level 5 replaced it (M29, 16 Dec, 10 games). `latest4.py` rows: levels 1, 2, 3, 5.
   Level 5 floor (user, 15 Dec; 17 Dec): it starts when level 5's four-test full-run rate first reaches 65%; from then 65% over four tests.
   Level 7 trigger (user, 17 Dec): check at every update; see "Level 7 plan" below.
   KL brake release (M30, user, 16 Dec): `ppo.target_kl` in `multi.yaml` goes up one step per 2-hourly update:
   0.02 -> 0.03 (288.5 M) -> 0.045 -> 0.07 -> 0.1 -> null (off). Take the next step (stop at a checkpoint, edit, restart)
   only if the brake stopped more than half of the rounds since the last step (`kl brake: ... (N of M rounds)` in
   `train.log`; the count restarts with each trainer start, so add the runs since the step: 288.5-291 M at 0.03 had 205 of
   610, 291-293.5 M 131 of 608) and nothing spins out of control: no level below its floor, no level's four-test rate more than 5
   points below the value at the last step, median `train/approx_kl` below 2x the target, `train/clip_fraction` below
   0.3. If one fails: go back one step and tell the user. Report the step, brake share and KL in each update.
   Now (17 Dec, 297.5 M): back at 0.02 (level 3 stayed below its floor at 0.03; STRATEGY.md "M30 back"). Do not
   step up again until levels 2 and 3 are above their floors over four tests; ask the user before the next step.
   Keep the levels in order (1, 2, 3, 5) everywhere in the report, in tables and in notes (user, 12 Dec).
   Level 6 monitor (user, 13 Dec; level 6 only since 16 Dec, level 5 is a training level): `dkl-ppo-monitor configs/ppo/multi.yaml --watch --level l6` runs in
   the background (start: `setsid nohup nice -n 10 uv run dkl-ppo-monitor configs/ppo/multi.yaml --watch --level
   l6 --since <step> >> data/runs/ppo_multi_002_l5_monitor/watch.log 2>&1 &`). It tests one held-out level per
   new 1 M checkpoint, in turn, without hints. Check it runs; run `python3 unseen.py --mark` in the board folder and add its rows to the batch. Report
   the latest average and furthest distance, marked "monitor only". Never use it for a training decision.
   Give the combined score too: the harmonic mean of the four-test full-run rates of levels 1, 2, 3 and 5 (the
   dashboard computes it; level 5 in it since 17 Dec, user). It is for information only; no decision uses it yet (user, 12 Dec).
   End with the time of the next update (from CronList, in GMT+1) and the dashboard link.

### Stopped (user, 23 Dec 2026, about 20:25 GMT+1)

The user stopped the experiment. Nothing runs: no trainer, no Go-Explore, no level 8 tests, no hourly job. Do not start training or
reports again unless the user asks. State and open points: the "Stop" row in `STRATEGY.md`. The section below is the last plan, for reference.

### Now (user, 21 Dec 2026, 22:30 GMT+1): this section replaces the older rules where they differ

- **Plan:** level 6 specialist `ppo_l6_spec_002` done at 429 M (51.6% over four tests, race 49.2% = the level 6 bar; generalist resumed 22 Dec 13:59 GMT+1). `switch.sh` raced it, sets the level 6 teacher
  and resumes the generalist from 363 M (STRATEGY.md E1, L6i, M47). Then leave the generalist alone: no game moves on noise.
- **Level 4 (user, 23 Dec, 17:45 GMT+1):** the generalist trains (M50) and Go-Explore `goexplore_l4_006` looks for logical routes beside it
  (STRATEGY.md L4e: no bounce on leaping enemies, hardly any way back down). Once it has solid 100% routes: stop the generalist at a checkpoint and
  resume `ppo_l4_spec_002` on the new route (user, no need to ask), with new practice stretches and `max_descent`; later as level 6 (M47).
- **Reports and dashboard: every hour** (cron). One Sonnet subagent runs `python3 hour.py --mark` in `data/session_files/2026-12-11/board`
  and writes one `ArtifactData` batch (`docs/rates.json`, `docs/compare.json`, `docs/spec.json` -> `data/race/specblocks/all`, the NEW ROW lines, the note).
- **Score:** full runs at half randomness (temperature 0.5, `sharp_rate` in `eval.jsonl`), four tests = 256 runs. Floors: 65% of that score
  for levels 1, 2, 3 and 5, level 6 from its first 65%. Act only on 256 runs. Teacher swaps (M19): race both at the same temperature. Level 3 teacher since 377 M: `ppo_multi_002_l3_teacher_362M`, bar 77.7% (M48).
- **Level 8 (Congo Carnage, map 0x02) is the unseen level.** Never train on it, never make a route of it, never choose by its result.
  `l8_watch.sh` tests it every 2 M steps (`dkl-ppo-monitor --level l8 --temperature 0.5`), for the generalist and the specialist.
- **If training stalls, change it as you see fit** (user), one change per restart where possible. Do not undo the user's own changes without asking.
- Scripts: `data/session_files/2026-12-22/scripts/` (`start_spec.sh`, `start_gen.sh`, `switch.sh`, `l8_watch.sh`; logs beside them).

### Capacity test (user, 17 Dec 2026, done 19:45 GMT+1)

Result: no merit (C1); level 4 route test (C2) stopped early by the user: every size fits the route, none generalises it, so size is not level 4's problem. Generalist resumed from 321.5 M (M37: one game level 2 -> level 5; user: most training to levels 5 and 7; floors 65% everywhere; M19 teacher swaps stay). Level 7 joins once it has a start state and a Go-Explore route.

Earlier text:

The user started the capacity test before the level 7 trigger. `data/session_files/2026-12-15/capacity_run.sh` stops the
generalist at its next checkpoint, then runs `dkl-ppo-capacity collect` and `train` (log `data/runs/capacity_001/capacity.log`).
The 2-hourly generalist cron is off; a 30-minute cron spawns a Sonnet subagent that runs `capboard.py --mark` (board
folder) and writes the dashboard https://claude.ai/artifact/8tBm59SaHDELtXUDaHCuYR ("Network capacity test"; store
`data/cap/*`). When `report.json` exists: tell the user the verdict, follow "Level 7 plan" step 2 for widening, and ask
the user before the generalist restarts. Then test C2 (level 4 route, `capacity_l4_001`, `capacity_l4_run.sh`, `capboard.py --l4`) runs; report both before any restart.

### Level 7 now (user, 17 Dec 2026, 20:00 GMT+1)

The user started the level 7 plan without the trigger. Done: start state `l7_start_dk_partner` (map 0x05;
`data/session_files/2026-12-17/make_l7_state.py`), Go-Explore `goexplore_l7_001` (`configs/goexplore/level7.yaml`,
8 workers, the generalist keeps training meanwhile). Level 7 has 2 bonus rooms (user). Route quality first (user, 17 Dec 21:00): PPO cannot cope with falls and repeated parts, so keep Go-Explore (12 workers), then the GA polish (`dkl-polish-goexplore`, not while Go-Explore runs), shortening the route until it is continuous and fast. Check with `uv run python data/session_files/2026-12-17/l7_route_check.py` (falls, frames behind the furthest x; first finish 13,744 frames, 34 drops, 2,781 frames behind). Next, without asking:
route with 2 rooms and 4 letters -> stop the generalist at a checkpoint -> level 7 specialist to 60% (steps 3-4
below) -> add l7 to `multi.yaml` with most games on levels 5 and 7 (user) -> resume the generalist and add
level 7 to the dashboard. Floors are already 65% for every level. Reports: every 2 hours, Sonnet subagent (user).

### Level 7 route without the cannon shortcut (user, 18 Dec 2026, 08:50 GMT+1)

The specialist `ppo_l7_spec_001` was stuck at 1.5% from 326.5 to 347.5 M: the route's start uses a barrel-cannon shortcut (pull an enemy in, bounce on it from the post at x 59). The user: not needed for 100%, find a longer path without it. New Go-Explore `goexplore_l7_002` (`configs/goexplore/level7_no_cannon.yaml`, `forbidden_areas` [0, 0, 200, 300] -> stop S14). Specialist stopped (STOP file); generalist resumed from 326 M (M38 split) meanwhile. `data/session_files/2026-12-17/scripts/l7_handover.sh` (background) does the next steps by itself: first full finish of 002 + 200 rounds -> stop Go-Explore -> `dkl-route-check` (`rc_l7_002.txt`) -> pause the generalist at its next tests -> specialist `ppo_l7_spec_002` (`configs/ppo/l7_specialist_002.yaml`, goal 50%, stall watchdog 3 M steps: on STALLED, `spec7.sh` resumes the generalist). Then the plan below. Scripts take `SPEC=ppo_l7_spec_002`. Stalled at 340 M (frontier 704, watchdog worked); M39 (level 2 floor) at 331.5 M; resumed with practice focus 690-752 (L7g, user: as much practice there as possible) via `data/session_files/2026-12-18/scripts/l7g_switch.sh` after the generalist's next tests.

### Level 6 now (user, 19 Dec 2026, 08:45 GMT+1)

The user switched to level 6 without waiting for a level 7 stall. Level 7 is paused (`ppo_l7_spec_002` stopped at
about 358.5 M; route `goexplore_l7_002`; resume later with spec7.sh). `l6_switch_now.sh` stops Go-Explore level 6 and
the level 6 monitor and starts `ppo_l6_spec_001` (`configs/ppo/l6_specialist.yaml`) from the generalist's 336 M checkpoint.
2-hourly updates report it (scripts take `SPEC=ppo_l6_spec_001 SPEC_CONFIG=l6_specialist.yaml`).
At 50% full runs over four tests, without asking: race that checkpoint (256 runs, the level 6 bar), copy it to
`data/runs/ppo_multi_002_l6_teacher_<N>M/checkpoints/`, add an `l6` block to `multi.yaml` (as `l5`: teacher batches 14,
`interleave_batches: 4`, `warm_start_until` = 336000012, imitate and targeted on; games from the other levels so all can
hold their floors; tell the user the split), resume the generalist with `multi.sh`, dashboard rows for level 6.
No unseen-level tests from now on (monitor stopped). Level 6 floor: 65% over four tests from its first four-test 65%.

Second try (19 Dec, 20:00 GMT+1, STRATEGY.md L6c): `ppo_l6_spec_001` stalled at 360.5 M (deaths at x 420 and 668). Route `goexplore_l6_002` (`configs/goexplore/level6_left_room.yaml`: roadblock right of x 450 until room 0x38, user) and specialist `ppo_l6_spec_002` (`configs/ppo/l6_specialist_002.yaml`: same roadblock, `reward.enemy_defeat` 2.0) from spec_001's last checkpoint; `data/session_files/2026-12-19/scripts/l6c_handover.sh` starts it (200 rounds of shortening, route check, generalist paused at its next tests). Scripts take `SPEC=ppo_l6_spec_002 SPEC_CONFIG=l6_specialist_002.yaml`.
Practice focus (STRATEGY.md L6f, L6h): stretches 60-80, 100-118, 116-145 and, since 399.5 M (user), 150-268 for room 0x27 (the stretch that limits full runs). total_steps 450 M.

### Level 6 joins the generalist (user, 21 Dec 2026, 01:05 GMT+1)

At 07:00 GMT+1 on 21 Dec, without the 50% goal (user): `data/session_files/2026-12-21/scripts/l6_join.sh` stops
`ppo_l6_spec_002` after its next tests, races its last checkpoint (256 runs: the level 6 bar), copies it to
`data/runs/ppo_multi_002_l6_teacher_<N>M/`, writes `multi.yaml` from `data/session_files/2026-12-21/multi_l6_template.yaml`
(M42: jj 1, ff 5, l3 12, l5 9, l6 5) and resumes the generalist from 345 M. Dashboard: level 6 card and chart lines, combined
score with level 6, no unseen-level section (page changed 21 Dec 01:10). Board scripts `latest4.py`, `rates.py`, `compare.py`
have `l6`. Level 6 floor: 65% over four tests from its first four-test 65%. Levels in reports: 1, 2, 3, 5, 6.
Done 21 Dec 11:06 GMT+1: teacher `ppo_multi_002_l6_teacher_415M` (specialist 415 M), level 6 bar 32.0% (256-run race). M19 swaps hold for level 6 too. 2-hourly cron: generalist update with level 6. Level 5 floor active since 361.5 M (first four-test 65%: 68.0%). M46 (358.5 M, user): 39 games (1/5/14/9/10), target_kl 0.03.

### Level 6 fallback (user, 19 Dec 2026, 05:00 GMT+1)

If the level 7 specialist `ppo_l7_spec_002` fails again (its next watchdog `STALLED`), level 6 (Tire Trail, map 0x0D)
becomes a training level. `data/session_files/2026-12-19/scripts/l6_trigger.sh` (background) starts Go-Explore
`goexplore_l6_001` (`configs/goexplore/level6.yaml`, 12 workers) beside the generalist, which `spec7.sh` resumes by itself.
Then, without asking: route with all bonus rooms and all KONG letters -> pause the generalist at a checkpoint -> level 6
specialist (config from `l7_specialist_002.yaml`) to 50% full runs over four tests -> race (256 runs), teacher, `l6` block in
`multi.yaml` -> resume the generalist. From then on no unseen-level tests: stop the level 6 monitor when PPO trains on level 6.
Floors: level 6 from its first four-test 65%, as levels 5 and 7.

19 Dec 06:15 GMT+1: the trigger fired on a false stall (watchdog bug, fixed: STRATEGY.md L7n); level 7 resumed. Go-Explore level 6 keeps running as preparation. The fallback still holds on the next real `STALLED` of level 7: `data/session_files/2026-12-19/scripts/l6_handover.sh` (background, armed 08:40 GMT+1) then stops Go-Explore level 6 (route with 3 rooms 0x25, 0x27, 0x38 and KONG: 7,634 frames at round 2,795), pauses the generalist after its next tests, starts the level 6 specialist `ppo_l6_spec_001` (`configs/ppo/l6_specialist.yaml`; scripts take `SPEC=ppo_l6_spec_001 SPEC_CONFIG=l6_specialist.yaml`) and stops the level 6 monitor.

### Level 7 specialist (user, 17 Dec 2026, 22:50 GMT+1)

No better route found (Go-Explore stalled at 13,472 frames), so the user started the specialist on the current route. Goal (user): 50% full runs over four tests (was 60%). Generalist paused at 326 M (M38 split 1/5/15/11 in `multi.yaml`), Go-Explore level 7 stopped. `ppo_l7_spec_001` (`configs/ppo/l7_specialist.yaml`, max_steps 6000 for the long route). Scripts `data/session_files/2026-12-17/scripts/spec7.sh`, `spec7_stop.sh`. At 50%: steps 4-6 of the plan below.

### Level 7 plan (user, 17 Dec 2026; started 17 Dec)

Level 7 is Riggin' Rumble (SPEC 9.1: a training level; right of level 5 on the world map). It is not Congo Carnage
(level 8, the test level: never train on it, never make a route of it). Level 6 stays the only unseen level.

Trigger (check at every 2-hourly update): level 5's four-test full-run rate is at least 65% (its floor) AND at least
one level 5 test (32 runs) has 70% full runs or more. Then, without asking, in this order:

1. Make a level 7 start save state (`l7_start_dk_partner`, as `l5_start_dk_partner`) and find its main map and bonus
   maps (ROM map, memory map; Super Mario Wiki for the number of bonus rooms).
2. Go-Explore on level 7 (`configs/goexplore/level7.yaml`, from `level5.yaml`; a GA first only if Go-Explore cannot reach
   the exit, as for level 5) until it has a route to the exit with all bonus rooms and all KONG letters.
   Stop the generalist at a checkpoint while Go-Explore and the specialist run (CPU and GPU), as for the level 4 and 5
   specialists; restart the level 6 monitor with the generalist.
   Capacity test (user, 17 Dec): when Go-Explore on level 7 starts, also start the capacity test (GPU only; the
   generalist is stopped then). First `uv run dkl-ppo-capacity collect configs/ppo/multi.yaml` (30,000 states per
   level, about 20-40 min, before Go-Explore takes the CPU), then in the background `uv run dkl-ppo-capacity train
   configs/ppo/multi.yaml` (base, wide, wide_all x seeds 0, 1; 40,000 steps each, about 3 h), then `report`
   (`data/runs/capacity_001/report.json`). If the verdict is "run longer", train again with more `--steps`.
   Finish the test before step 3 (user). If a wider network has merit (the rule in `capacity.py`): widen the
   generalist first (function-preserving: new weights start at zero, so it plays as before; extend `widen.py`
   and `NetworkSettings` with `cnn_channels`), train the generalist a while longer on levels 1, 2, 3, 5 (tell the
   user how long and what it shows), and only then start step 3 from the widened generalist. Report the result
   to the user either way. Go-Explore on level 7 can go on during all of this.
3. Level 7 specialist `ppo_l7_spec_001` (`configs/ppo/l7_specialist.yaml`, from `l5_specialist.yaml`; 32 games, from the
   generalist's checkpoint at the stop; own dashboard, scripts as `spec5*.sh`). Goal: 60% full runs over four tests.
4. At 60%: race that checkpoint (256 runs; the race rate is the level 7 bar), copy it to
   `data/runs/ppo_multi_002_l7_teacher_<N>M/checkpoints/`, add an `l7` block to `multi.yaml` (as `l5`: teacher batches 14,
   `interleave_batches: 4`, `warm_start_until` = the generalist's stop step, imitate and targeted on). Games: take them
   from the other levels so that all of them can hold their floors; tell the user the split.
5. New floors from then (user): 65% over four tests for every level (levels 1, 2, 3, 5; level 7 from its first 65%, as
   level 5). Update the floor memories and this file.
6. Resume the generalist with `multi.sh`, restart the level 6 monitor, set the cron back to the generalist update.
   Dashboard: add level 7 (card, charts, combined score, comparison chart from its start step; `latest4.py`, `rates.py`,
   `compare.py`), as for level 5. Record each step in `STRATEGY.md`.

### Level 5 route (15 Dec 2026, done: GA stalled at x 4636, Go-Explore found the route)

Level 4 left training (user rule, 14 Dec): the specialist ran 287.5 to 378 M with no full run (four-test average
distance 7 to 14%, furthest about 30 to 35%, mast climb practice 0 of 32). Level 5 (Rope Ravine, map 0x0A) becomes a
training level and is no longer an unseen level; only level 6 is tested as unseen (user, 14 Dec).

1. GA `ga_l5_001` (`configs/ga/level5.yaml`): a route to the exit. Started 15 Dec 19:05 GMT+1.
2. Go-Explore on level 5 for its 3 bonus rooms (user, 15 Dec) and the KONG letters (config to write from `configs/goexplore/level3*.yaml`;
   find the bonus maps first).
Plan (user, 15 Dec), each step without asking:
   - When the GA has a route to the exit, stop it and start Go-Explore (`configs/goexplore/level5.yaml`,
     `goexplore_l5_001`). `data/session_files/2026-12-14/scripts/l5_handover.sh` does this by itself.
   - When Go-Explore has a route with all KONG letters and all 3 bonus rooms, train a level 5 specialist (as the
     level 3 and 4 specialists, from the generalist's 287.5 M checkpoint, own dashboard) to 60% full runs over four tests.
   - Then add level 5 to `multi.yaml` (level 4 out; its games to level 5) with the specialist as its frozen teacher
     (M19 rule from then on), resume the generalist from 287.5 M with `multi.sh`, and start the monitor with `--level l6` only.
   Level 5 floor (user, 15 Dec): none until the generalist completes level 5 (full runs in its tests); then the
   same as level 3 (65% over four tests).
The 2-hourly update reports the GA (generation, best max_x of 5,824 px, runs at the exit).

### Level 5 specialist (15 Dec 2026, done 16 Dec at 340.5 M)

Done (16 Dec, 19:43 GMT+1): 65.6% over four tests at 340.5 M; 256-run race 71.1% (182 of 256). Its 340.5 M
checkpoint is the level 5 teacher (`ppo_multi_002_l5_teacher_340M`) and the generalist resumed from 287.5 M (M29).
The steps below are only for a new specialist run.

Go-Explore `goexplore_l5_001` found the 100% route (both bonus rooms 0x34 and 0x38, all KONG letters, 4632 frames).
Level 5 has 2 bonus rooms (Super Mario Wiki, ROM map; user agreed 15 Dec). The specialist `ppo_l5_spec_001`
(`configs/ppo/l5_specialist.yaml`, 32 games) trains level 5 from the generalist's 287.5 M checkpoint: backwards
practice from the exit, whole-route cloning. Goal (user): 60% full runs over four tests (64 runs per test).

- **Scripts** (`data/session_files/2026-12-15/scripts`): `spec5.sh` (start or resume, background), `spec5_stop.sh`
  (stop, foreground), `spec5_setup.sh`.
- **Dashboard:** https://claude.ai/artifact/7tN68PZbgy4GAymX91b5nV ("Level 5 specialist"). Rows `data/spec/tests`,
  note `data/spec/status/now`. Board script: `python3 spec5.py --mark` in `data/session_files/2026-12-11/board`.

Waypoint 71 rule (user, 16 Dec, 13:50 GMT+1; not used: the backwards practice reached waypoint 0 at 329.1 M): at the 15:43 GMT+1 update, if backwards practice is still at waypoint 71
(there since 321 M), give the stretch more practice without asking: stop at a checkpoint (`spec5_stop.sh`, after a
`evals took` line), add `practice_focus: {first: 60, last: 125, share: 0.5}` to the `l5` block of `l5_specialist.yaml`
(as level 4, M26; route starts from waypoints 60-125 where level-start runs fail), remove `STOP`, restart with
`spec5.sh`. Record it in `STRATEGY.md`. (`route_env._draw_start` now uses the focus during the curriculum too;
before 16 Dec it did only after the curriculum was done.)

Each 2-hourly update: check the trainer (restart with `spec5.sh` if it stopped and `STOP` is absent), run
`spec5.py --mark`, write the rows and the note in one batch, read `check` and `runs`, and report time (GMT+1), steps,
backwards-practice frontier (from `train.log`), four-test full-run rate against 60%, average distance, furthest run,
fastest full run. End with the next update time and the dashboard link.

At 60% over four tests, without asking (user): race that checkpoint (256 runs; the race rate is the level 5 bar),
copy it to `data/runs/ppo_multi_002_l5_teacher_<N>M/checkpoints/`, replace level 4 in `multi.yaml` by level 5 (its
10 games; teacher: that checkpoint, batches 14; `interleave_batches: 4`; `warm_start_until: 287500012`), resume the
generalist from 287.5 M with `multi.sh`, start the monitor with `--level l6` only, and set the cron back to the
generalist update. Level 5 floor: none until the generalist completes level 5; then 65% (user).

### Level 4 specialist (14 Dec 2026, stopped 15 Dec at 378 M)

The generalist `ppo_multi_002` is paused at 287.5 M (its `STOP` file stays). The specialist `ppo_l4_spec_001`
(`configs/ppo/l4_specialist.yaml`) trains on level 4 only, with all 32 games, from that checkpoint, with the same
level 4 settings (whole-route practice, hard spots from all episodes, whole-route cloning of the Go-Explore route).
Goal (user, 14 Dec): 50% full runs over four tests (64 runs per test). The level 5/6 monitor is off while it runs (user).

- **Scripts** (`data/session_files/2026-12-14/scripts`): `spec4.sh` (start or resume, background), `spec4_stop.sh`
  (stop, foreground; writes `data/runs/ppo_l4_spec_001/STOP`; wait until the loop has exited before you remove a
  `STOP` file). `spec4_setup.sh` made the run folder. `l4_quarters.py` (from the repo root:
  `uv run python data/session_files/2026-12-14/scripts/l4_quarters.py 32 "" data/runs/ppo_l4_spec_001/checkpoints`)
  plays 32 practice runs from each quarter of the route with the newest checkpoint (about 10 min); results go to
  `data/session_files/2026-12-14/l4_checks/`.
- **Dashboard:** https://claude.ai/artifact/RMognVezgPnfDwvgjF2SvF ("Level 4 specialist", dashboard type). Rows:
  `data/spec/tests` (one per test; grey `generalist` rows from 277 M are the start), `data/spec/quarters` (practice
  per route quarter). Note: `data/spec/status/now`.

Each update while the specialist runs (instead of the generalist steps above), every 2 hours:

1. Check the trainer (`tail data/runs/ppo_l4_spec_001/train.log`). If it stopped and `STOP` does not exist,
   restart it with `spec4.sh`.
2. Run the quarter check (above), then in `data/session_files/2026-12-11/board` run `python3 spec4.py --mark`. It
   prints the new test and quarter rows as batch writes and records them in `spec4_sent.json`.
3. Write one `ArtifactData` batch to the specialist dashboard: those rows, and an update of `data/spec/status/now`
   (`note`: steps, time in GMT+1, four-test full-run rate against the 50% goal, average distance, furthest run,
   fastest full run, practice per quarter; `updated`: ISO UTC). Read `check` and `runs`; fix the page if it failed.
4. Report in a short table: time (GMT+1), steps, four-test full-run rate, average distance and furthest run
   (against the generalist's start: 0% full runs, 11.1% average distance, 31.0% furthest over its last four tests
   to 287.5 M), fastest full run, and practice per quarter. End with the next update time and the specialist
   dashboard link.

M26 (298 M, user): fall cost (`fall_shaping` 1.0), half of the route starts from the mast climb (196-345), level starts
0.2 -> 0.6. Fallback (user, 14 Dec): if level 4 has not improved by 303 M (5 M steps after M26), stop level 4 for good:
remove it from training, and make level 5 (Rope Ravine) a training level instead: its route from a GA run, then
Go-Explore for its bonus rooms and KONG letters, then add it to `multi.yaml`. Level 5 then stops being a monitor level
(user, 14 Dec): no more unseen-level tests on it; the monitor runs `--level l6` only, on every 1 M checkpoint. Improved means at least one of (against the 295 M specialist): practice from
waypoints 196-293 at 4 of 32 or more, four-test average distance above 11.1% (the generalist's start), furthest run
above 35%. At the first update after 303 M: if none holds, switch to level 5 without asking (user, 14 Dec, 17:25).

When the four-test full-run rate reaches 50% (user, 14 Dec), switch back without asking:
1. Stop the specialist at a checkpoint (after its tests). Race the checkpoint of the last of the four tests:
   `dkl-ppo-race configs/ppo/l4_specialist.yaml --level l4 --runs 256 --checkpoint <ckpt>`. The race rate is the
   level 4 bar. (If the race is far below 50%, tell the user before the switch.)
2. Copy it to `data/runs/ppo_multi_002_l4_teacher_<N>M/checkpoints/`. In `multi.yaml`, level 4: set `teacher:`
   to it (as the other levels: weight 1.0, batches 14, batch_size 256), `interleave_batches: 4`,
   `warm_start_until: 287500012` (whole-route cloning ends; the specialist is the teacher now).
3. Remove `data/runs/ppo_multi_002/STOP`, resume the generalist from its 287.5 M checkpoint with `multi.sh`,
   restart the level 5/6 monitor (`--since 288000000`), and set the 2-hourly cron back to the generalist update.
4. From then on the teacher rule (M19) holds for level 4 as for the other levels: when the generalist's
   four-test level 4 rate is above the bar, race and swap.

### Level 3 specialist (12 Dec 2026, done)

The specialist ran from 226.5 to 238 M (49.2% to 62 to 68% over four tests; goal 75% not reached). At 238 M
the user stopped it: its best checkpoint (256-run races) became the frozen level 3 teacher of the generalist,
which resumed with most games on level 3. Use the steps below only if the specialist runs again.

The generalist `ppo_multi_002` was paused at 226.5 M. The specialist `ppo_l3_spec_001`
(`configs/ppo/l3_specialist.yaml`) trains on level 3 only, from that checkpoint. Goal: 75% full runs over
four tests (64 runs per test). Then stop it at a checkpoint, set it as the frozen level 3 `teacher:` in
`multi.yaml`, and resume the generalist for a few million steps to see what the teacher does to it.
Ask the user before that switch.

- **Scripts** (`data/session_files/2026-12-12/scripts`): `spec.sh` (start or resume, background),
  `spec_stop.sh` (stop, foreground; writes `data/runs/ppo_l3_spec_001/STOP`). `spec_setup.sh` made the run folder.
- **Dashboard:** https://claude.ai/artifact/VpuSa5QqkPcNwqj7YbadmX ("Level 3 specialist"). Rows:
  `data/spec/tests` (one per test; grey `generalist` rows from 216 M are the start). Note: `data/spec/status/now`.

Each update while the specialist runs (instead of the steps above):

1. Check the trainer (`tail data/runs/ppo_l3_spec_001/train.log`). If it stopped and `STOP` does not exist,
   restart it with `spec.sh`.
2. In `data/session_files/2026-12-11/board`, run `python3 spec.py --mark`. It prints the new test rows as
   batch writes and records them in `spec_sent.json`.
3. Write one `ArtifactData` batch to the specialist dashboard: those rows, and an update of
   `data/spec/status/now` (`note`: steps, time in GMT+1, four-test full-run rate against the 75% goal, average
   distance, fastest full run and its change; `updated`: ISO UTC). Read `check` and `runs`; fix the page if it failed.
4. Report in 2 to 4 lines: time (GMT+1), steps, four-test full-run rate and distance (against the 75% goal and
   the generalist's start: 49.2% full runs, 69.4% distance over its last four tests to 226.5 M), fastest full run (four tests and all time). When the goal is
   reached, say so at once. End with the next update time and the specialist dashboard link.

## Code style

- Python 3.12, clean and readable code over the shortest solution.
- Comments explain **why**. Clear names show what and how.
- Type hints on public functions. Pydantic models for configuration, with `extra="forbid"`.
- In prose (docs, comments, commit messages), avoid em dashes where a comma or parentheses work.
- New or changed specs are written in ASD-STE100: short sentences, active voice, one instruction per sentence.

## Hardware

Windows 11 host, Docker Desktop (WSL 2), Ryzen 7 3700X (16 threads), 32 GB RAM, RTX 4080.
Default parallel workers: 14. The GPU dev container uses the `gpu` torch extra.
