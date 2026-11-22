#!/usr/bin/env bash
# Runs once after the container is created. Safe to run again.
set -euo pipefail

# Named volumes are created as root; give them to the container user.
sudo chown -R "$(id -u):$(id -g)" /opt/venv "$HOME/.cache/uv" "$HOME/.claude" 2>/dev/null || true

TORCH_EXTRA="${DKL_TORCH_EXTRA:-cpu}"
echo ">> uv sync (torch extra: ${TORCH_EXTRA})"
uv sync --all-packages --extra "${TORCH_EXTRA}"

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
