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
- **Schedule:** CronCreate, recurring, every half hour at minutes 13 and 43 (user, 12 Dec 2026; before: hourly).
  The job lives only in the Claude session. Make it again in each new session. Its prompt: follow this section.
- **Dashboard:** https://claude.ai/artifact/EsEFBosLfKhCNLgsbd9X5q ("DKL training progress", dashboard type).
  Write it with the `ArtifactData` tool only. Before you change the page (`files/index.html`), read the type's
  `artifact-type/reference/one-writer.md`.

Each update:

1. Check the trainer: `pgrep -fc "dkl-train-ppo-rout[e]"` and `tail data/runs/ppo_multi_002/train.log`.
   If it stopped and the `STOP` file does not exist, restart it with `multi.sh`.
2. In `data/session_files/2026-12-11/board`, run `python3 latest4.py` (one row per level from the last four
   tests; level 4 too since 228 M, with `covered_pct`: the share of the route its backwards practice reaches) and `python3 rates.py` (writes `docs/rates.json`).
3. Write one `ArtifactData` batch, with `if_version` from a read: update `data/race/rateblocks/all` from
   `docs/rates.json`; set the three `data/race/levels` rows from `latest4.py`; update `data/race/status/now`
   (`note`: steps, time in GMT+1, last-four-test rates, fastest full run per level and its change, anything
   notable; `updated`: ISO time in UTC). Then read `data/users/me/check` and `runs`. If the page failed, fix it.
4. Report to the user in 2 to 4 lines: the current time (GMT+1), steps, the full-run rate per level, the fastest
   full run per level (last four tests and all time, from `best_target_frames / 60` in `eval.jsonl`), and the
   level floors (level 1 above 80%, level 2 above 65% over four tests; act at once if one is below).
   Level 4 (since 228 M): its backwards practice (`covered_pct`, frontier) and furthest run.
   Level 4 ramp (M18, user, 13 Dec): 4 games from 234 M. Every 2 M steps (236 M, 238 M), if levels 1 to 3 hold
   (level 1 four-test rate at least 83%, level 2 at least 68%, level 3 at least 55%), give level 4 two more games
   from level 3, up to 8. If a level slips, stop the ramp and tell the user. Each change: stop at a checkpoint
   (after its tests), edit `multi.yaml`, restart with `multi.sh`.
   The curriculum threshold stays at 0.3 (user, 13 Dec): no automatic lowering when level 4 is stuck.
   Teacher replacement (M19, user, 13 Dec; replaces the 10 Dec race rule). Check at every update, per level:
   - Levels 1 to 3: when the four-test full-run rate is above the teacher's bar, race the checkpoint of the
     last of those four tests (`dkl-ppo-race configs/ppo/multi.yaml --level <l> --runs 256 --checkpoint ...`).
     If the race rate is at least the bar too, it becomes the teacher: copy it to
     `data/runs/ppo_multi_002_<l>_teacher_<steps>/checkpoints/`, set `teacher:` in `multi.yaml`, stop at a
     checkpoint, restart. The race rate is the new bar. Bars now (256-run races): level 1 92.2%
     (`ppo_route_jj_s11` 51.25 M), level 2 73.4% (147.5 M), level 3 70.7% (`ppo_multi_002_l3_teacher_243M`, the generalist's own 243 M checkpoint, since 13 Dec).
   - Level 4: its teacher is the Go-Explore route (cloning, M19). When its four-test full-run rate reaches
     50% (SPEC "reliable"), race and freeze that checkpoint as its PPO teacher, as above, set
     `interleave_batches` back to 4 and `warm_start_until` to that step (whole-route cloning is on until then). Report each swap to the user with the numbers.
   Keep the levels in order (1, 2, 3, 4) everywhere in the report, in tables and in notes (user, 12 Dec).
   Give the combined score too: the harmonic mean of the four-test full-run rates of levels 1 to 3 (the
   dashboard computes it). It is for information only; no decision uses it yet (user, 12 Dec).
   End with the time of the next update (from CronList, in GMT+1) and the dashboard link.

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
