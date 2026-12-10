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
uv run dkl-ppo-race-scene ppo_multi_002_ff_race_149M      # replay the fastest run: its enemies and objects appear in the race movie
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

## Code style

- Python 3.12, clean and readable code over the shortest solution.
- Comments explain **why**. Clear names show what and how.
- Type hints on public functions. Pydantic models for configuration, with `extra="forbid"`.
- In prose (docs, comments, commit messages), avoid em dashes where a comma or parentheses work.
- New or changed specs are written in ASD-STE100: short sentences, active voice, one instruction per sentence.

## Hardware

Windows 11 host, Docker Desktop (WSL 2), Ryzen 7 3700X (16 threads), 32 GB RAM, RTX 4080.
Default parallel workers: 14. The GPU dev container uses the `gpu` torch extra.
