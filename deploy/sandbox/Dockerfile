# Forge sandbox image: the toolchain an approved command runs with when
# `--sandbox docker` is selected (docs/M6_EXECUTION_ISOLATION_DESIGN.md §4.10).
#
#   docker build -t forge-sandbox:latest deploy/sandbox
#
# Forge never pulls this image. It runs the exact image ID shown in the
# approval prompt, and refuses an image without the org.forge.sandbox label.
# The image holds no credentials and no Forge code; the command's user,
# network, mounts and limits are set by Forge at run time, not here.
#
# Same pinned base as backend/Dockerfile (python:3.12-slim on Debian 13, whose
# nodejs is Node 20). Update deliberately:
#   docker buildx imagetools inspect python:3.12-slim
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# The allowlisted executables: git, python, python3, pytest, ruff, uv, node, npm.
# pytest and ruff match backend/uv.lock.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git nodejs npm \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.13.9 pytest==9.2.0 ruff==0.17.8 \
    && rm -rf /root/.cache

LABEL org.forge.sandbox="1"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Forge overrides the user at run time (the invoking uid on Linux, 65534 on
# Docker Desktop); this default only keeps a manual `docker run` unprivileged.
USER 65534:65534
WORKDIR /workspace
