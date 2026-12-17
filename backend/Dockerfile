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
    && uv sync --locked --no-dev

EXPOSE 8000

CMD ["uv", "run", "--project", "/app/backend", "uvicorn", "forge.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
