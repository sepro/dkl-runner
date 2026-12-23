#!/usr/bin/env bash
# Runs once after the container is created. Safe to run again.
set -euo pipefail

# Named volumes are created as root; give them to the container user.
sudo chown -R "$(id -u):$(id -g)" /opt/venv "$HOME/.cache/uv" "$HOME/.claude" 2>/dev/null || true

# torch (CUDA build from PyPI), Stable-Baselines3 and tensorboard are in the default "gpu" group:
# a plain `uv sync --all-packages` installs them. The CUDA wheel also runs on a machine without a GPU.
# DKL_TORCH=cpu takes the smaller CPU-only wheel instead. Discouraged: every later sync then needs
# `--no-group gpu --group cpu`, or it puts the CUDA wheel back (setup.md 2.3).
if [ "${DKL_TORCH:-gpu}" = "cpu" ]; then
  echo ">> uv sync (CPU-only torch; discouraged, see setup.md 2.3)"
  uv sync --all-packages --no-group gpu --group cpu
else
  echo ">> uv sync"
  uv sync --all-packages
fi

# The data folder is ignored by git, so a fresh clone does not have it.
mkdir -p data/{rom,states,backgrounds,sprites,runs,viewer_exports,movies}

if [ -d .git ]; then
  echo ">> installing pre-commit hooks"
  uv run pre-commit install
else
  echo ">> no git repository yet: run 'git init' and then 'uv run pre-commit install'"
fi

# The viewer only exists from Phase 4 on.
if [ -f apps/viewer/package.json ]; then
  echo ">> installing viewer dependencies"
  npm --prefix apps/viewer ci
fi

if [ ! -f data/rom/dkl.gb ]; then
  echo ">> REMINDER: put your ROM dump in data/rom/dkl.gb"
fi
echo ">> done"
