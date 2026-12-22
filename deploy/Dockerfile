# syntax=docker/dockerfile:1.7
# Multi-stage production image for the Google Drive DAM app + local worker.
# Build from the repository root:
#   docker build -f deploy/Dockerfile -t film-dam:latest .

FROM node:22-bookworm-slim AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    DERIVED_ROOT=/srv/derived \
    BACKUP_DIR=/srv/backups \
    BURST_SCRATCH_ROOT=/srv/burst-scratch

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        age \
        bash \
        ca-certificates \
        ffmpeg \
        postgresql-client \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --system --create-home --home-dir /app --shell /usr/sbin/nologin dam \
    && mkdir -p /app /srv/derived /srv/backups /srv/models /srv/burst-scratch /srv/secrets \
    && chown -R dam:dam /app /srv/derived /srv/backups /srv/burst-scratch \
    && chmod 700 /srv/backups /srv/burst-scratch

WORKDIR /app
COPY pyproject.toml alembic.ini ./
COPY app ./app
COPY scripts ./scripts
COPY --from=frontend-build /build/app/static/dist ./app/static/dist

RUN pip install --no-cache-dir . \
    && chmod +x /app/scripts/backup.sh /app/scripts/restore_smoke.sh /app/scripts/benchmark_sample.py \
    && chown -R dam:dam /app

USER dam
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).read()" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--no-access-log"]
