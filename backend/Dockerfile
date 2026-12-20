# Pinned by multi-arch index digest (python:3.12-slim as of 2026-11-24) so the
# M5 verifier's base layers cannot change silently. Update deliberately:
#   docker buildx imagetools inspect python:3.12-slim
# A new digest changes verifier image IDs, which compare-coding-reports flags.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY backend/pyproject.toml backend/uv.lock /app/backend/
COPY backend/src /app/backend/src

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.13.9 \
    && cd /app/backend \
    && uv sync --locked --no-dev \
    && groupadd --system --gid 10001 forge \
    && useradd --system --uid 10001 --gid forge --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin forge

# The API runs unprivileged. A mounted workspace must be writable by uid 10001
# for Forge's .forge/ state (sessions, research, checkpoints). Snapshot
# verification overrides the user (65534) and disables this health check.
USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["/app/backend/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)"]

# Start uvicorn straight from the synced environment: `uv run` would re-check
# the lock and may try to write a cache at startup.
CMD ["/app/backend/.venv/bin/uvicorn", "forge.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
