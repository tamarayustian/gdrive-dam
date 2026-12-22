#!/usr/bin/env bash
# Start the pgvector test database, run Alembic migrations, then pytest.
# Usage: ./scripts/test_backend.sh [pytest args...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    for candidate in python3.12 python3.13 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            version="$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
            major="${version%%.*}"
            minor="${version##*.}"
            if [ "$major" -eq 3 ] && [ "$minor" -ge 12 ]; then
                PYTHON_BIN="$(command -v "$candidate")"
                break
            fi
        fi
    done
fi
if [ -z "$PYTHON_BIN" ]; then
    echo "error: Python 3.12+ is required (set PYTHON_BIN to override)" >&2
    exit 1
fi

if [ ! -x .venv/bin/python ]; then
    "$PYTHON_BIN" -m venv .venv
fi
if ! .venv/bin/python -c "import fastapi, sqlalchemy, alembic, psycopg, pgvector, pydantic_settings, pytest, httpx, PIL" >/dev/null 2>&1; then
    .venv/bin/python -m pip install -q --upgrade pip
    .venv/bin/python -m pip install -q -e ".[dev]"
fi

export TEST_DATABASE_URL="${TEST_DATABASE_URL:-postgresql+psycopg://postgres:postgres@localhost:55432/google_drive_dam_test}"

if [ "${SKIP_DOCKER:-0}" != "1" ] && command -v docker >/dev/null 2>&1; then
    docker compose up -d db >/dev/null
fi

# Wait for Postgres, create the test database if needed, and reset its public
# schema so every run proves the Alembic migration from an empty database.
DATABASE_URL="$TEST_DATABASE_URL" .venv/bin/python - <<'PY'
import os
import re
import time

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

url = make_url(os.environ["DATABASE_URL"])
db_name = url.database
if not db_name or not re.fullmatch(r"[A-Za-z0-9_]+", db_name):
    raise SystemExit(f"invalid test database name: {db_name!r}")

admin_engine = create_engine(
    url.set(database="postgres"), isolation_level="AUTOCOMMIT", pool_pre_ping=True
)
last_error = None
for _ in range(60):
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": db_name}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{db_name}"'))
        break
    except OperationalError as exc:
        last_error = exc
        time.sleep(1)
else:
    raise SystemExit(f"PostgreSQL did not become ready: {last_error}")
admin_engine.dispose()

test_engine = create_engine(url, isolation_level="AUTOCOMMIT")
with test_engine.connect() as conn:
    conn.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
    conn.execute(text("CREATE SCHEMA public"))
test_engine.dispose()
PY

export DATABASE_URL="$TEST_DATABASE_URL"
# Test isolation: never autostart the background Drive sync loop from a
# developer shell's GOOGLE_SERVICE_ACCOUNT_FILE/GOOGLE_DRIVE_ACCESS_TOKEN.
export DRIVE_SYNC_ENABLED=false
.venv/bin/alembic upgrade head
.venv/bin/python -m pytest "$@"
