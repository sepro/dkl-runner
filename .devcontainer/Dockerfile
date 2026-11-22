# One image for both the CPU and the GPU configuration.
# The torch CUDA wheels bring their own CUDA runtime, so no CUDA base image is needed:
# the GPU configuration only adds "--gpus all" (Docker Desktop passes the Windows driver through).
ARG BASE=mcr.microsoft.com/devcontainers/base:ubuntu-24.04
FROM ${BASE}

# SDL: the PyBoy window in the noVNC desktop. ffmpeg: the MP4 renderer (Phase 4).
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg libsdl2-2.0-0 git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Python and the virtual environment live outside the bind-mounted workspace:
# a venv on the mount is slow and could clash with a host environment.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON=3.12 \
    UV_PYTHON_PREFERENCE=only-managed

RUN uv python install 3.12 \
    && mkdir -p /opt/venv \
    && chown -R vscode:vscode /opt/uv-python /opt/venv
