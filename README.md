# dkl-ai

Train AI agents to play Donkey Kong Land (Game Boy) in PyBoy, and make movies of many runs at once.

Full details: [setup.md](setup.md). Spec: [SPEC.md](SPEC.md). Lessons: [STRATEGY.md](STRATEGY.md). Guidance for Claude Code: [CLAUDE.md](CLAUDE.md).

## Quick start (Windows 11 + Docker Desktop + WSL 2)

1. **One-time host setup:** WSL 2 with Ubuntu, Docker Desktop (WSL 2 backend, Ubuntu integration on),
   NVIDIA Windows driver, VS Code with the "WSL" and "Dev Containers" extensions,
   and a `.wslconfig` with more memory (setup.md, Section 3.0).
2. **Extract inside WSL, not on C:\\** (a project on `C:\` is very slow in the container):
   ```bash
   # in the Ubuntu terminal
   mkdir -p ~/code && cd ~/code
   unzip /mnt/c/Users/<you>/Downloads/dkl-ai.zip
   cd dkl-ai
   git init && git add . && git commit -m "Initial project skeleton"
   code .
   ```
3. In VS Code: **Reopen in Container**, pick **GPU** (or **CPU** if the GPU setup is not ready).
   The first build takes a few minutes. It installs Python 3.12, all packages and Claude Code.
4. **ROM:** this copy already contains `data/rom/dkl.gb`, the save states, the rendered backgrounds, the sprite cache and the GA training run (all under `data/`, ignored by git).
   For a fresh clone, copy your own dump to `data/rom/dkl.gb`
   (from Windows Explorer: `\\wsl$\Ubuntu-24.04\home\<you>\code\dkl-ai\data\rom\`).
5. Check everything:
   ```bash
   uv run dkl-info     # ROM check (the SHA-1 of your ROM is already in memory_map.yaml)
   uv run pytest
   ```
6. Open the game: browse to port 6080 (noVNC, password `vscode`), then run `uv run dkl-watch`.
7. Start Claude Code in the container terminal with `claude` (log in once; the login is kept in a volume),
   and ask it to read `SPEC.md`.

If you ran `git init` after the container was built, also run `uv run pre-commit install` once.
