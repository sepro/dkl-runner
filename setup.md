# DKL AI Project: Setup

| Item | Value |
|---|---|
| Project | AI agent for Donkey Kong Land (Game Boy, 1995) |
| Document | Development environment and repository setup |
| Writing standard | ASD-STE100 (Simplified Technical English) |
| Applies to | Phases 1 to 4. Phases 5 to 7 use the same setup. |

## 1. Decisions

| # | Topic | Decision |
|---|---|---|
| 0 | Fixed | VS Code, Dev Container, Docker, uv, Python 3.12, PyBoy |
| 1 | Repository layout | uv workspace with several packages |
| 2 | Container | CPU configuration (default) and an optional GPU configuration |
| 3 | Game display | noVNC desktop in the browser (`desktop-lite` feature) |
| 4 | Notebooks | marimo |
| 5 | Live training view | Own metric files and a live marimo notebook. TensorBoard for PPO. |
| 6 | Generated data | `data/` folder in the repository. Git ignores it. |
| 7 | Run recording | One recorder (`ReplayRecorder`) from Phase 2. No separate trajectory logger. |
| 8 | Configuration | YAML files and Pydantic models |
| 9 | Code quality and tasks | ruff, pyright, pytest, pre-commit. Tasks are uv scripts. |
| 10 | Phase 4 viewer | Vite and TypeScript |

## 2. Repository structure

```
dkl-ai/
├─ .devcontainer/
│  ├─ Dockerfile                 shared by both configurations
│  ├─ cpu/devcontainer.json      default
│  └─ gpu/devcontainer.json      Linux host with an NVIDIA GPU only
├─ .vscode/
│  ├─ settings.json
│  └─ extensions.json
├─ pyproject.toml                workspace root, dev tools
├─ uv.lock                       one lockfile for all packages
├─ .pre-commit-config.yaml
├─ .gitignore
├─ README.md
├─ setup.md                      this document
├─ SPEC.md                       specification (ASD-STE100)
├─ STRATEGY.md                   training lessons
├─ packages/
│  ├─ dkl-core/                  memory map, emulator, environment, observers, tools
│  │  ├─ pyproject.toml
│  │  └─ src/dkl_core/
│  │     ├─ config/              Pydantic models
│  │     ├─ memory/              MemoryMap, memory_map.yaml
│  │     ├─ emu/                 DKLEmulator (PyBoy wrapper)
│  │     ├─ env/                 DKLEnv, ActionSet, StopConditions, WorkerPool
│  │     ├─ observers/           background.py, replay.py, metrics.py
│  │     ├─ tools/               T1 watcher, T2 scanner, T3 diff (Phase 1)
│  │     ├─ capture/             play_and_capture, teleport_sweep, merge (Phase 2)
│  │     └─ paths.py             all data paths (Section 6)
│  ├─ dkl-agents/                GA and PPO (Phase 3)
│  │  ├─ pyproject.toml          extras: cpu, gpu
│  │  └─ src/dkl_agents/
│  │     ├─ ga/
│  │     ├─ ppo/
│  │     └─ tile_classes/        jungle.yaml, …
│  └─ dkl-movie/                 viewer export and MP4 renderer (Phase 4)
│     ├─ pyproject.toml
│     └─ src/dkl_movie/
├─ apps/
│  └─ viewer/                    Vite + TypeScript (Phase 4)
│     ├─ package.json
│     ├─ vite.config.ts
│     └─ src/
├─ configs/
│  ├─ capture/                   Phase 2 run configurations
│  ├─ ga/                        Phase 3 GA experiments
│  ├─ ppo/                       Phase 3 PPO experiments
│  └─ movie/                     Phase 4 movie configurations
├─ notebooks/                    marimo notebooks (.py files)
├─ tests/
│  ├─ core/
│  ├─ agents/
│  └─ movie/
└─ data/                         generated data, ignored by git (Section 6)
```

### 2.1 Package rules

| Rule | Requirement |
|---|---|
| P01 | `dkl-core` must not import `dkl-agents` or `dkl-movie`. This makes spec rule A01 (Phase 2) a hard rule. |
| P02 | `dkl-movie` must not need PyBoy or torch. It reads only data files. |
| P03 | `dkl-agents` is the only package that uses torch and Stable-Baselines3. |
| P04 | Each package has its own `tests/` subfolder in the root `tests/` folder. |
| P05 | Each command is a uv script in the package that owns it (Section 9). |

### 2.2 Workspace configuration

Root `pyproject.toml`:

```toml
[project]
name = "dkl-ai"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = ["dkl-core", "dkl-agents", "dkl-movie"]

[tool.uv.workspace]
members = ["packages/*"]

[tool.uv.sources]
dkl-core = { workspace = true }
dkl-agents = { workspace = true }
dkl-movie = { workspace = true }

[dependency-groups]
dev = ["pytest", "ruff", "pyright", "pre-commit", "marimo"]
```

Package dependencies (main items):

| Package | Dependencies |
|---|---|
| `dkl-core` | `pyboy`, `gymnasium`, `numpy`, `polars`, `pyarrow`, `pillow`, `pydantic`, `pyyaml` |
| `dkl-agents` | `dkl-core`, `matplotlib`. PPO also needs `torch`, `stable-baselines3` and `tensorboard`: they are in the root's default dependency group `gpu` (2.3) |
| `dkl-movie` | `numpy`, `polars`, `pyarrow`, `pillow`, `imageio[ffmpeg]`, `pydantic`, `pyyaml` |

### 2.3 Torch (default: CUDA build)

The root `pyproject.toml` puts torch, Stable-Baselines3 and tensorboard in dependency groups. The group `gpu` is a
default group, so a plain sync installs it. Use this command for every sync:

```bash
uv sync --all-packages
```

| Group | Source | Use |
|---|---|---|
| `gpu` (default) | PyPI. The PyPI Linux wheel is the current CUDA build (torch 2.15: CUDA 13.2). It also runs on a machine without a GPU. | All containers |
| `cpu` (discouraged) | PyTorch CPU index (`download.pytorch.org/whl/cpu`) | Only a machine that has no NVIDIA GPU and not enough disk for the CUDA wheel |

The torch CUDA wheels contain the CUDA runtime. The container needs only the host driver.
Note (November 2026): the CUDA 13.0 index no longer gets the newest torch releases, so the `gpu` group uses PyPI and not a fixed CUDA index.

```toml
[dependency-groups]
gpu = ["torch>=2.11", "stable-baselines3>=2.4", "tensorboard>=2.17"]
cpu = ["torch>=2.11", "stable-baselines3>=2.4", "tensorboard>=2.17"]

[tool.uv]
default-groups = ["dev", "gpu"]
conflicts = [[{ group = "cpu" }, { group = "gpu" }]]

[tool.uv.sources]
torch = [{ index = "pytorch-cpu", group = "cpu" }]
```

CPU-only torch (discouraged): `uv sync --all-packages --no-group gpu --group cpu`. Every later sync needs the same
two flags: a plain `uv sync` then replaces the CPU wheel with the CUDA wheel. `DKL_TORCH=cpu` makes
`.devcontainer/post-create.sh` do this.

History (17 Dec 2026): before, torch was in the extras `cpu` and `gpu` of `dkl-agents`, and a sync without
`--extra gpu` uninstalled torch, Stable-Baselines3 and tensorboard while training ran. The default group prevents this.

Note: `uv sync` in a workspace installs only the root by default. `--all-packages` installs all members.

## 3. Dev container

### 3.0 Host machine

| Item | Value |
|---|---|
| OS | Windows 11 |
| CPU | AMD Ryzen 7 3700X (8 cores, 16 threads) |
| RAM | 32 GB |
| GPU | NVIDIA RTX 4080, 16 GB |
| Docker | Docker Desktop with the WSL 2 backend |

#### Host setup procedure

1. Install WSL 2 and an Ubuntu distribution: `wsl --install -d Ubuntu-24.04`.
2. Install Docker Desktop. Select the WSL 2 backend. In Settings > Resources > WSL integration, enable the Ubuntu distribution.
3. Install the NVIDIA Windows driver (Game Ready or Studio). Do not install a Linux NVIDIA driver in WSL. WSL uses the Windows driver.
4. Install VS Code on Windows with the extensions "WSL" and "Dev Containers".
5. Give WSL more resources. Create `C:\Users\<you>\.wslconfig`:

   ```ini
   [wsl2]
   memory=24GB
   processors=16
   swap=8GB
   ```

   Then run `wsl --shutdown`. The default memory limit is 50% of the RAM (16 GB). Parallel workers and PPO need more.
6. Clone the repository inside the WSL file system, for example `~/code/dkl-ai` in Ubuntu. Do not clone it on `C:\` (`/mnt/c/...`).
7. In the Ubuntu terminal, go to the folder and run `code .`. Then select "Reopen in Container".

Note: Step 6 is important. A bind mount from the WSL file system is fast. A bind mount from `C:\` is very slow. This also solves most of the `data/` speed problem (Section 6.3).

#### Default parallel settings for this host

| Parameter | Default | Reason |
|---|---|---|
| `workers` (GA, Phase 2 and 3) | 14 | 16 threads minus 2 for the system, VS Code and the noVNC desktop |
| PPO `n_envs` (CPU policy) | 12 | Leaves threads for the PPO update |
| PPO `n_envs` (GPU policy) | 14 | The update runs on the RTX 4080 |
| `torch.set_num_threads` in each worker | 1 | Prevents CPU oversubscription |

Make these values the defaults in `config.example.yaml`. Measure the throughput (Phase 2 test T19) and adjust.

### 3.1 Dockerfile

One Dockerfile for both configurations. The build argument `BASE` selects the base image.
uv installs Python 3.12. The same Python version is then used with and without CUDA.

```dockerfile
ARG BASE=mcr.microsoft.com/devcontainers/base:ubuntu-24.04
FROM ${BASE}

# SDL is needed for the PyBoy window in the noVNC desktop.
# ffmpeg is needed for the MP4 renderer (Phase 4).
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg libsdl2-2.0-0 git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Keep the virtual environment outside the bind-mounted workspace,
# so it never mixes with a host environment and stays fast on macOS.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON=3.12

RUN uv python install 3.12
```

### 3.2 CPU configuration (default)

`.devcontainer/cpu/devcontainer.json`:

```jsonc
{
  "name": "dkl-ai (CPU)",
  "build": {
    "dockerfile": "../Dockerfile",
    "args": { "BASE": "mcr.microsoft.com/devcontainers/base:ubuntu-24.04" }
  },
  "features": {
    "ghcr.io/devcontainers/features/desktop-lite:1": {},
    "ghcr.io/devcontainers/features/node:1": { "version": "lts" },
    "ghcr.io/anthropics/devcontainer-features/claude-code:1.0": {}
  },
  "forwardPorts": [6080, 6006, 2718, 5173],
  "portsAttributes": {
    "6080": { "label": "noVNC desktop" },
    "6006": { "label": "TensorBoard" },
    "2718": { "label": "marimo" },
    "5173": { "label": "Viewer (Vite)" }
  },
  "mounts": [
    "source=dkl-uv-cache,target=/home/vscode/.cache/uv,type=volume",
    "source=dkl-venv,target=/opt/venv,type=volume"
  ],
  "containerEnv": { "DKL_DATA": "${containerWorkspaceFolder}/data" },
  "postCreateCommand": "bash .devcontainer/post-create.sh",
  "remoteUser": "vscode",
  "customizations": {
    "vscode": {
      "extensions": [
        "ms-python.python",
        "ms-python.vscode-pylance",
        "charliermarsh.ruff",
        "marimo-team.vscode-marimo",
        "redhat.vscode-yaml",
        "dbaeumer.vscode-eslint"
      ],
      "settings": {
        "python.defaultInterpreterPath": "/opt/venv/bin/python"
      }
    }
  }
}
```

This snippet is shortened. The full files are in `.devcontainer/`. They also mount a volume for the Claude Code login (`/home/vscode/.claude`).

`.devcontainer/post-create.sh` runs `uv sync --all-packages` (with `DKL_TORCH=cpu`: the CPU-only wheel, 2.3), makes the `data/` folders, installs the pre-commit hooks if `.git` exists, and runs `npm ci` for the viewer only when `apps/viewer/package.json` exists (Phase 4).

### 3.3 GPU configuration

`.devcontainer/gpu/devcontainer.json` is equal to the CPU file, with these changes:

| Field | Value |
|---|---|
| `name` | `dkl-ai (GPU)` |
| `build.args.BASE` | Same as the CPU configuration. A CUDA base image is not necessary, because the torch wheels contain the CUDA runtime. |
| `runArgs` | `["--gpus", "all"]` |
| venv volume | `dkl-venv-gpu` (separate from the CPU venv, so a switch does not reinstall torch each time) |

GPU host: RTX 4080, 16 GB.

Requirements:

1. Windows 11 host with Docker Desktop and the WSL 2 backend (Section 3.0). Docker Desktop gives GPU access to containers. A separate NVIDIA Container Toolkit installation is not necessary.
2. A current NVIDIA Windows driver. Run `nvidia-smi` in a Windows terminal or in the Ubuntu WSL terminal. The "CUDA Version" in the output must be 13.0 or higher. If `torch.cuda.is_available()` is False in the container, update the driver first.

Verify in the container:

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The expected output is `True NVIDIA GeForce RTX 4080`.

### 3.4 Game display (noVNC)

1. Open port 6080 in a browser, or in the VS Code Simple Browser.
2. The default password of the `desktop-lite` feature is `vscode`.
3. Start PyBoy from the VS Code terminal. The window opens in the noVNC desktop. The feature sets `DISPLAY`.
4. All training runs headless (`window="null"`). Training does not need the desktop.

## 4. Configuration (YAML + Pydantic)

| Rule | Requirement |
|---|---|
| CF01 | Each config section is a Pydantic model in `dkl_core.config`. Agent and movie sections are in their own packages. |
| CF02 | A run reads one YAML file from `configs/`. |
| CF03 | A command-line option `--set key.subkey=value` changes one value. Example: `--set ga.population=200`. |
| CF04 | The run writes the resolved configuration to `data/runs/<experiment_id>/config.yaml` (spec rule A06). |
| CF05 | Unknown keys cause an error (`extra="forbid"`). |
| CF06 | Paths in a configuration are relative to `data/`. `dkl_core.paths` resolves them. |

## 5. Run recording (merged recorder)

This decision changes the Phase 2 specification.

| Item | Change |
|---|---|
| Phase 2 `TrajectoryLogger` | Removed. `ReplayRecorder` replaces it. |
| Phase 2 behavior | `ReplayRecorder` with `capture_sprites = false` |
| Phase 3 behavior | `ReplayRecorder` with `capture_sprites = true` |
| Interval | `record_every`: 1 for tests and debugging, 4 by default |
| Schema | The Phase 3 replay frame (Section 9.3), plus `map_id`, `reward` and `stop` |
| Phase 2 tests | T20 tests `ReplayRecorder` |

Status: done. The Phase 2 and Phase 3 specs are updated.

## 6. Data folder

### 6.1 Structure

```
data/                          ignored by git
├─ rom/
│  └─ dkl.gb                   your own cartridge dump. Never commit.
├─ states/                     save states (Phase 1, T4)
├─ backgrounds/
│  └─ map_01/                  indices.png, coverage.png, conflicts.png, background.png, meta.json
├─ sprites/                    atlas.png, index.json
├─ runs/
│  └─ <experiment_id>/
│     ├─ config.yaml
│     ├─ run.json
│     ├─ episodes.parquet
│     ├─ actions.parquet
│     ├─ metrics/              part-00000.parquet, … (Section 7)
│     ├─ replays/              gen_0000.parquet or ckpt_0250000.parquet
│     ├─ tensorboard/          PPO only
│     └─ checkpoints/          PPO only
├─ viewer_exports/
│  └─ <export_name>/
└─ movies/
```

### 6.2 Rules

| Rule | Requirement |
|---|---|
| DA01 | `.gitignore` contains `data/`. Make sure that no file under `data/` is committed. |
| DA02 | All code gets paths from `dkl_core.paths`. Do not write `data/` in other code. Then a later move of the data folder needs one change only. |
| DA03 | `memory_map.yaml` and the tile class tables are code, not data. They are in the packages and in git. |
| DA04 | The startup checks the ROM SHA-1. The expected SHA-1 is in `memory_map.yaml`. |
| DA05 | Save states contain RAM from the game. Keep them in `data/states/`. If you share save states, record their SHA-1 in the configurations. |
| DA06 | Back up `data/states/` and `data/backgrounds/`. The other folders can be made again, but it takes time. |

### 6.3 Performance on Windows

`data/` is in the bind-mounted workspace.
If the repository is in the WSL file system (Section 3.0, step 6), the bind mount is fast. This is the expected setup.
If the replay writes still make training slow:

1. Add a named volume for `data/runs` in `devcontainer.json`:
   `"source=dkl-runs,target=${containerWorkspaceFolder}/data/runs,type=volume"`
2. The path stays the same. The code does not change.
3. The files are then not visible on the host. Copy finished runs out with `docker cp`, if necessary.

## 7. Live training view

### 7.1 Metric files

| Rule | Requirement |
|---|---|
| LT01 | A `MetricsWriter` observer writes metrics to `data/runs/<experiment_id>/metrics/`. |
| LT02 | It writes one new Parquet part file for each GA generation, or each 50 000 PPO steps. |
| LT03 | It writes to a temporary name first and then renames the file. A reader never sees an incomplete file. |
| LT04 | Do not use one DuckDB file for live data. DuckDB does not allow one writer process and other reader processes at the same time. |

Note: Parquet files cannot be appended. This is the reason for the part files.

GA metric fields: `generation`, `best_fitness`, `mean_fitness`, `best_max_x`, `median_max_x`, `completed_count`, `stop_counts`, `seconds`.
PPO metric fields: `step`, `ep_reward_mean`, `ep_len_mean`, `max_x_mean`, `eval_success_rate`.

### 7.2 Live notebook

`notebooks/03_training_live.py` (marimo):

1. Select an experiment from `data/runs/`.
2. Read `metrics/part-*.parquet` with Polars.
3. Refresh each 5 seconds with `mo.ui.refresh`.
4. Show: fitness curves, a max X histogram of the last generation, the stop condition counts.
5. Draw the trajectories of the last generation on `background.png` (an early version of Phase 4).

Start: `uv run marimo edit notebooks/03_training_live.py --port 2718`.

### 7.3 TensorBoard (PPO)

1. Stable-Baselines3 writes to `data/runs/<experiment_id>/tensorboard/`.
2. Start: `uv run tensorboard --logdir data/runs --bind_all --port 6006`.

## 8. Notebooks (marimo)

| Notebook | Phase | Purpose |
|---|---|---|
| `01_memory_hunt.py` | 1 | Step the emulator, show the screen and the registry variables, mark candidate addresses |
| `02_capture_coverage.py` | 2 | Show the background, the coverage map and the conflict map of each map |
| `03_training_live.py` | 3 | Live training view (Section 7.2) |
| `03_ga_analysis.py` | 3 | Compare GA experiments: fitness, generations to completion, best time |
| `03_ppo_analysis.py` | 3 | PPO evaluation batches, success rate by checkpoint |
| `04_run_browser.py` | 4 | Search runs, play one replay, send a selection to the viewer export |

Rules:

| Rule | Requirement |
|---|---|
| NB01 | Notebooks do not start training. Training runs from the terminal with a uv script. |
| NB02 | Notebooks import the packages. Move reusable code into a package. |
| NB03 | Notebooks read data only through `dkl_core.paths`. |
| NB04 | marimo stores notebooks as `.py` files. Commit them like normal code. |

## 9. Commands (uv scripts)

Each package defines its commands in `[project.scripts]`. Run them with `uv run <command>`.

| Command | Package | Phase | Purpose |
|---|---|---|---|
| `dkl-watch` | core | 1 | Tool T1, RAM watcher |
| `dkl-scan` | core | 1 | Tool T2, memory scanner |
| `dkl-diff` | core | 1 | Tool T3, RAM snapshot diff |
| `dkl-render` | core | 2 | Render a full level background from game data |
| `dkl-play` | core | 2 | Mode H, play and capture |
| `dkl-sweep` | core | 2 | Mode T, teleport sweep |
| `dkl-merge-backgrounds` | core | 2 | Merge worker canvases |
| `dkl-random-agent` | core | 2 | Framework test with a random agent |
| `dkl-train-ga` | agents | 3 | GA training (resumes; `--rerecord-best`, `--rerecord-all`) |
| `dkl-ga-report` | agents | 3 | GA training charts |
| `dkl-train-goexplore` | agents | 5 | Go-Explore training (resumes from `archive.pkl`) |
| `dkl-goexplore-report` | agents | 5 | Go-Explore charts |
| `dkl-goexplore-video` | agents | 5 | Emulator video of the best route per bonus mask |
| `dkl-goexplore-replays` | agents | 5 | Replay files of the best routes and archive paths |
| `dkl-goexplore-movies` | movie | 5 | Movies with the bonus rooms as panels |
| `dkl-train-ppo` | agents | 3 | PPO training |
| `dkl-eval-ppo` | agents | 3 | Evaluation batch for one checkpoint |
| `dkl-ga-movies` | movie | 4 | Best-run compilation, latest best run, ghost movie of a generation |
| `dkl-export-viewer` | movie | 4 | Viewer data export |
| `dkl-render-movie` | movie | 4 | MP4 renderer |

Development commands:

| Task | Command |
|---|---|
| Tests | `uv run pytest` |
| Lint | `uv run ruff check` |
| Format | `uv run ruff format` |
| Types | `uv run pyright` |
| All hooks | `uv run pre-commit run --all-files` |
| Viewer development | `npm --prefix apps/viewer run dev` |
| Viewer build | `npm --prefix apps/viewer run build` |

Note: uv scripts can only start Python programs. The viewer uses npm scripts in `apps/viewer/package.json`.

## 10. Code quality

| Tool | Configuration |
|---|---|
| ruff | In the root `pyproject.toml`. Rules: `E`, `F`, `I`, `B`, `UP`, `SIM`. Line length 100. |
| pyright | Mode `standard`. Pylance uses the same settings in VS Code. |
| pytest | Test paths: `tests/`. Mark slow emulator tests with `@pytest.mark.slow`. Tests that need the ROM skip when `data/rom/dkl.gb` is missing. |
| pre-commit | Hooks: `ruff`, `ruff-format`, `check-yaml`, `check-added-large-files` (max 1 MB), `end-of-file-fixer`. Plus a local hook that refuses `*.gb`, `*.gbc` and `*.state` files. |

## 11. Git

`.gitignore` (main lines):

```
data/
*.gb
*.gbc
*.state
*.sav
.venv/
__pycache__/
.pytest_cache/
.ruff_cache/
__marimo__/
apps/viewer/node_modules/
apps/viewer/dist/
```

Keep the repository private while it contains save states or memory dumps.

## 12. First setup procedure

1. Do the host setup procedure (Section 3.0).
2. Create the repository in the WSL file system with the structure in Section 2.
3. Open the folder in VS Code from the Ubuntu terminal (`code .`). Select "Reopen in Container". Select the GPU configuration (this host has the RTX 4080). Use the CPU configuration if the GPU setup is not ready.
4. Make sure that `uv run python --version` shows Python 3.12.
5. Put your ROM dump in `data/rom/dkl.gb`. From Windows, open the WSL folder in Explorer at `\\wsl$\Ubuntu-24.04\home\<you>\code\dkl-ai\data\rom\`.
6. Open the noVNC desktop (port 6080).
7. Run `uv run dkl-watch` (a first version is sufficient). Make sure that the game shows in the desktop and that the keyboard works.
8. Run `uv run pytest`. The first test checks the ROM SHA-1.
9. Start Phase 1.

## 13. Open items

| ID | Item | Action |
|---|---|---|
| O01 | WSL resources | Check memory use during a 14-worker run. Change `.wslconfig` if WSL uses all 24 GB. |
| O02 | CUDA version | The `gpu` extra follows PyPI (CUDA 13.2 with torch 2.15). If CUDA is not available in the container, update the Windows driver. Check https://pytorch.org/get-started/locally/ when you upgrade torch. |
| O03 | Spec update | Done: the Phase 2 and Phase 3 specs use the merged recorder (Section 5). |
| O04 | Bind mount speed | Measure the replay write speed in Phase 3. Use Section 6.3 if necessary. |
