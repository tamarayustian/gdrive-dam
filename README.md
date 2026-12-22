# Google Drive DAM

Lightweight search, curation, mapping, and sharing layer beside a Google Drive
media library. Google Drive remains the single canonical copy of originals; the
app stores only derived metadata, embeddings, thumbnails/proxies, mappings,
audience links, and history.

## Requirements

- Python 3.12+
- Docker + Docker Compose (for the local PostgreSQL 16 + pgvector database)

## Local setup

```bash
docker compose up -d db
./scripts/test_backend.sh -q
```

`scripts/test_backend.sh` creates `.venv` if needed, starts the `pgvector/pgvector:pg16`
service on host port `55432` (override with `TEST_DATABASE_URL` and `SKIP_DOCKER=1`
for an external PostgreSQL), creates the `google_drive_dam_test` database, resets
its `public` schema, runs `alembic upgrade head` against `TEST_DATABASE_URL`, and
runs pytest. Pass any pytest args, e.g. `./scripts/test_backend.sh tests/test_models.py -q`.

Run the local app:

```bash
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:55432/google_drive_dam \
  .venv/bin/uvicorn app.main:app --reload --port 8000
curl http://localhost:8000/healthz
```

## Schema and migrations

Alembic migrations in `app/alembic/versions/` are the source of truth. The
initial migration `0001_initial` enables the `vector` extension and creates:
`users`, `drive_sync_state`, `drive_items`, `media_artifacts`, `auto_annotations`,
`face_observations`, `face_clusters`, `face_cluster_members`, `master_entities`,
`entity_aliases`, `item_tags`, `audience_links`, `audience_link_items`,
`change_events`, `jobs`, and `app_settings`. Do not use `create_all` against app
or test databases.

Apply migrations to the dev database:

```bash
.venv/bin/alembic upgrade head
```

## Configuration

`app.config.Settings` loads environment variables (and an optional untracked
`.env`). Secrets have empty defaults and must be supplied in deployment.

- `DATABASE_URL` — PostgreSQL SQLAlchemy URL (default local compose DB)
- `DERIVED_ROOT` — directory for derived thumbnails/proxies (default `derived`)
- `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`
- `DRIVE_IDS` — watched Drive IDs, comma-separated or JSON list
- `GOOGLE_SERVICE_ACCOUNT_FILE` — optional service-account JSON path
- `GOOGLE_DRIVE_ACCESS_TOKEN` — optional read-only OAuth access token fallback
- `DRIVE_POLL_SECONDS` — automatic Drive polling cadence (default `300`)
- `DRIVE_SYNC_ENABLED` — set `false` to disable background polling
- `BURST_SHARED_TOKEN`, `SESSION_SECRET` — required in deployment
- `MODEL_EMBEDDING_ID`, `MODEL_EMBEDDING_VERSION`, `MODEL_CAPTION_ID`,
  `MODEL_CAPTION_PROMPT_VERSION`, `MODEL_FACE_ID`, `MODEL_FACE_VERSION`,
  `MODEL_DEVICE` — local model identifiers/versions (no external AI calls)
- `EMBEDDING_DIM=512`, `FACE_EMBEDDING_DIM=512`, `THUMBNAIL_MAX_PX=480`,
  `PROXY_MAX_HEIGHT=720`

The local `docker-compose.yml` credentials are for development/testing only.
