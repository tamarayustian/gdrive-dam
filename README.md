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

## Frontend

The React 19 + Vite + TypeScript SPA lives in `frontend/`. It uses the
authenticated FastAPI session cookie and sends the CSRF token from
`/api/auth/me` as `X-CSRF-Token` on mutations.

```bash
cd frontend
npm install
npm test -- --run          # Vitest + React Testing Library
npm run typecheck          # tsc --noEmit
npm run dev                # Vite dev server, proxies /api, /auth, /healthz to :8000
npm run build              # builds to app/static/dist (gitignored)
```

Run the backend on port `8000` alongside `npm run dev`. For production,
`npm run build` emits `app/static/dist/`; FastAPI serves `/assets/*` from that
directory and serves `index.html` for `/`, `/login`, `/admin/users`, `/people`,
`/entities`, `/history`, `/links`, `/links/new`, `/links/{id}`, and
`/s/{token}` without shadowing `/api/*`, `/auth/*`, `/healthz`, or docs. If the
build is missing, those SPA routes return a JSON `404` (`frontend_not_built`)
rather than crashing the server. Built assets are not committed; run
`npm run build` as part of deployment.

Public gallery routes (`/s/{token}`) render outside the authenticated app shell:
the public client uses `credentials: "omit"`, never loads/attaches a CSRF token
or `/api/auth/me`, and shows only snapshot-scoped gallery/search items, safe
facets (people, speakers, ministry groups, event tags), pagination/load-more
(`has_more`), and download controls when the link enables downloads. Links and
mappings/history pages require the corresponding roles/capabilities.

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
  (empty/whitespace `GOOGLE_REDIRECT_URI` falls back to the localhost development
  callback, never an empty URL)
- `DRIVE_IDS` — watched Drive IDs, comma-separated or JSON list (Shared Drive
  IDs, normally `0A...`, not folder IDs)
- `DRIVE_FOLDER_IDS` — optional watched folder roots (comma-separated or JSON
  list); all descendant subfolders are included. Leave empty to watch the whole
  Shared Drive via the change feed. When set, the app polls the recursive
  folder tree (read-only), so a service account with Viewer access at the
  folder level is sufficient; each watched Drive needs at least one matching
  folder root.
- `GOOGLE_SERVICE_ACCOUNT_FILE` — optional service-account JSON path; empty or
  whitespace means unset so the OAuth access-token fallback can be used
- `GOOGLE_DRIVE_ACCESS_TOKEN` — optional read-only OAuth access token fallback
- `DRIVE_POLL_SECONDS` — automatic Drive polling cadence (default `300`)
- `DRIVE_SYNC_ENABLED` — set `false` to disable background polling (test
  scripts force this so developer shell Drive credentials cannot autostart the
  loop)
- `BURST_SHARED_TOKEN`, `SESSION_SECRET` — required in deployment
- `BURST_SCRATCH_ROOT`, `BURST_POLL_SECONDS`, `BURST_REQUEST_TIMEOUT_SECONDS`,
  `BURST_API_URL` — burst worker scratch directory/loop/HTTP settings (empty
  `BURST_SCRATCH_ROOT` means unset);
  `/internal/burst/*` is enabled only when `BURST_SHARED_TOKEN` is set
  (constant-time `X-Burst-Token` header; lease returns a generated
  `worker_id` required as `X-Burst-Worker-Id` for uploads/complete/fail).
- `FACE_CLUSTER_SIMILARITY_THRESHOLD=0.6` (cosine similarity, `(0, 1]`),
  `FACE_CLUSTER_MIN_SCORE=0.6` (`[0, 1]`),
  `FACE_CLUSTER_MIN_BBOX_FRACTION=0.02` (`[0, 1]`) — quality gates for
  automatic unnamed candidate face clustering on local embeddings; faces below
  a gate stay inspectable as observations but are not suggested.
- `ALLOWED_HOSTS` — optional comma/JSON host allowlist for
  `TrustedHostMiddleware` (empty locally); `BACKUP_DIR`,
  `INDEXING_BUDGET_CAP_HKD=12000`, `MONTHLY_BUDGET_THRESHOLD_HKD=300` — ops
  defaults; `MODEL_PROVIDER=local` only (external providers refused).
- `MODEL_EMBEDDING_ID`, `MODEL_EMBEDDING_VERSION`, `MODEL_CAPTION_ID`,
  `MODEL_CAPTION_PROMPT_VERSION`, `MODEL_FACE_ID`, `MODEL_FACE_VERSION`,
  `MODEL_DEVICE` — local model identifiers/versions (no external AI calls).
  `LocalModelAnalyzer` loads models from local paths/HF cache with
  `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` and `local_files_only=True`,
  refuses URL/external-endpoint IDs, and fails closed with a configuration
  error when local model files/dependencies are missing. `MODEL_FACE_ID` must
  point to a provisioned local InsightFace model pack directory containing
  `.onnx` files (standard `<root>/models/<pack>` layout or direct pack path;
  the exact directory is validated locally before `FaceAnalysis` is created so
  no model download occurs). Pillow is installed via project dependencies;
  provision model files (and `torch`/`transformers`, optional `insightface`)
  in the deployment image before enabling analysis; unit tests use
  `FakeAnalyzer` and never download weights.
- `EMBEDDING_DIM=512`, `FACE_EMBEDDING_DIM=512`, `THUMBNAIL_MAX_PX=480`,
  `PROXY_MAX_HEIGHT=720`
- `HMCC_VIDEO_FRAME_COUNT=6` (also `VIDEO_FRAME_COUNT`) — evenly spaced video
  frames sampled for annotations/face evidence; deterministic midpoints
- `JOB_STALE_SECONDS=1800` — stale running lease threshold for job reclaim
- `JOB_RETRY_BACKOFF_SECONDS=60,300,1800` — retry backoff schedule (comma list
  or JSON list)
- `ARTIFACT_MAX_BYTES=104857600` — maximum size for a derived artifact
  (thumbnails/posters/sampled frames/video proxies only; originals are never
  stored by the app)

## Worker interfaces

`app/worker/` provides the indexing building blocks used by later tasks:

- `queue.JobQueue(db)` — PostgreSQL job queue with idempotent dedupe keys,
  `FOR UPDATE SKIP LOCKED` claims, retry backoff, stale lease reclaim and
  retained terminal failures. `enqueue` participates in the caller's
  transaction; `claim`/`complete`/`fail` commit their own transaction.
- `artifacts.ArtifactStore(root)` — derived-only atomic artifact store
  (`<item_id>/<kind>/...` legacy layout or generation-scoped
  `<item_id>/<generation>/<kind>/...` for concurrent jobs) with path traversal
  guards, allowed kind/suffix validation, size limits,
  `open`/`read_bytes`/`exists`/`list_item`/`kinds`, generation-scoped
  `delete_item`, `save_stream` (chunked, bounded-memory derived writes for large
  video proxies) and cleanup helpers.
- `analyzer.MediaAnalyzer` — `embed_image`/`embed_text` (512-d normalized),
  `caption`, `detect_faces`; deterministic `FakeAnalyzer` for tests and
  lazy/fail-closed `LocalModelAnalyzer(settings)`. `analyzer.ArtifactUpload`/
  `BurstTransport` define the derived upload/complete/fail protocol for the
  future burst worker.
- `media` — local `MediaProbe` metadata extraction (EXIF `DateTimeOriginal` for
  photos; ffprobe `creation_time` UTC for videos; no mtime guessing),
  `make_thumbnail`, H.264/AAC ≤720p `make_video_proxy`, and deterministic
  `extract_video_frames`. Requires local `ffprobe`/`ffmpeg` executables and
  Pillow (installed via project dependencies); no network/model downloads occur
  during processing. Standard Pillow decodes JPEG/PNG/WebP/TIFF/GIF/BMP;
  `.heic`/`.heif` extensions are recognized for type detection, but real
  HEIC/HEIF (and camera RAW) decoding is **not** included in the base image and
  remains a PENDING pilot gate — production HEIC/RAW support needs a validated
  local plugin/build step (e.g. pillow-heif/libheif) or a documented conversion
  path before full-library backfill.
- `pipeline.process_file(item, stream, analyzer, artifact_sink)` — pure
  burst-reusable processing contract: streams the original into a per-job temp
  directory (always removed in `finally`), derives metadata/thumbnail/poster/
  proxy/embeddings/captions/faces, and sends only derived artifacts to the
  sink. Video proxies are streamed from the job temp file via the optional
  `save_artifact_path` sink method (bounded memory, chunked
  `ArtifactStore.save_stream`, `-maxrate` cap); oversized proxies and
  deterministic transcode/frame timeouts raise `MediaTooLargeError`/
  `MediaProcessingTimeoutError` (`InvalidMediaError` subclasses). The sink
  interface receives derived bytes only; originals never reach it.
  `pipeline.process_media(job, ctx)` is the local persistence wrapper: skips
  deleted/superseded items, purges prior derived rows and cleans old
  generation-scoped artifacts via `ArtifactStore.delete_item` on
  reprocess/deletion, guards final publish and failure cleanup with an item row
  lock so deleted/trashed or newer-revision state is never resurrected or
  overwritten, marks invalid/unsupported/oversized media `failed` with
  `last_error`, and cleans partial state on transient failures so the queue job
  remains retryable. Original Drive bytes are never persisted in the database,
  artifact store, derived root or backups.
- `local_worker.LocalWorker(db, source, analyzer, artifacts, settings=...)` —
  resolves source/analyzer/artifact dependencies before claiming a job (so
  setup/configuration errors do not orphan a running job), then claims
  `index_media` jobs with `JobQueue`, runs `process_media`, completes or fails
  the job with retry/permanent classification (`run_once`), and provides
  `run_forever` with graceful `SIGTERM`/`SIGINT`/`stop()` handling (including
  an injected `stop_event`). `python -m app.worker.local_worker` runs the VPS
  worker loop.
- `burst_worker.BurstWorker(api_url, token, drive_source, analyzer)` —
  temporary local-GPU burst worker: HTTP transport (`BurstHttpTransport`,
  stdlib streaming `http.client`) leases only `index_media` jobs from
  `/internal/burst/jobs/lease`, downloads Drive originals directly into unique
  temp scratch, reuses pure `pipeline.process_file`, uploads only derived
  artifacts over authenticated streaming `PUT`, retries idempotent
  `/complete`, records `/fail` retry/permanent errors, and removes temp
  originals/frames/scratch in `finally` (including interrupt/SIGTERM). Local
  models only; tests inject an in-process transport and never use network.
- Internal burst API (`app/api/burst.py`): disabled (404) unless
  `BURST_SHARED_TOKEN` is configured; constant-time `X-Burst-Token`; no user/
  management auth bypass; derived-only uploads with kind/suffix/size/traversal
  checks; strict complete validation (finite metadata, 512-d normalized
  embeddings, artifact generation/path checks) and transactional import of
  derived rows under item row/advisory locks; no `ChangeEvent` or audience
  link writes.
- `cleanup.cleanup_orphan_artifacts` — safe orphan derived-artifact sweep:
  sync delete/trash cleans targeted item artifacts after commit, and
  `DriveSyncLoop.run_once` runs a periodic full sweep after each poll. It
  deletes only unreferenced generations/legacy files under the derived root
  while holding the existing generation advisory lock, keeps rows referenced
  by `media_artifacts`, protects active burst generations, skips locked/
  concurrent work, logs failures without breaking sync, and never touches
  originals.
- Provision the first maintainer/allowlist user with
  `DATABASE_URL=postgresql+psycopg://... ./scripts/bootstrap_maintainer.py --email maintainer@example.org [--name "Name"] [--role maintainer|leader|team_member|regular_member]`
  (idempotent by case-insensitive email; active/approved; Google-only, no
  password options; default role `maintainer`). Later allowlist changes use
  `/api/admin/users`.
- Deployment/ops: `deploy/Dockerfile` (uvicorn `--no-access-log`),
  `deploy/docker-compose.vps.yml` (also `--no-access-log` so public link
  tokens never appear in app container access logs), `deploy/.env.example`,
  `deploy/ops-runbook.md`, plus
  `scripts/backup.sh` (age-encrypted `pg_dump` + optional config/derived
  manifest), `scripts/restore_smoke.sh` (temp DB schema/row-count check,
  refuses production targets) and `scripts/benchmark_sample.py --sample N`
  (offline extrapolation and HKD 12,000 one-time / HKD 300 monthly budget
  gate; estimates only, non-zero refusal). Root `.dockerignore` keeps
  `node_modules`, `.venv`, `.git`, `derived`, `.superpowers`, build output,
  caches and real `.env*` secrets out of Docker build contexts (template
  `deploy/.env.example` stays reachable for reference, not copied into the
  image).
- `scripts/check_all.sh` is the offline acceptance runner: it fails fast with
  clear errors unless `ffmpeg`, `ffprobe`, `node` and `npm` are available,
  forces offline HF env and `DRIVE_SYNC_ENABLED=false`, runs the backend suite
  (excluding E2E), then frontend Vitest/typecheck/build, then the E2E flow once
  and fails if E2E tests were skipped.
- Real production gates remain **PENDING** until executed on staging with
  witnesses and recorded evidence: real Google Workspace/Shared Drive admin
  access and read-only service/OAuth verification, real Google OAuth
  login/allowlist/admin provisioning checks, local model licensing/weights/
  runtime (CLIP/caption/InsightFace) offline verification, real HEIC/RAW
  handling, sample throughput and measured index/derived-proxy storage,
  VPS sizing/disk/TLS/proxy checks, real `age` backup/restore smoke on the VPS,
  and the GPU sample benchmark/backfill plan within the hard HKD 12,000
  one-time cap and HKD 150–300/month ongoing cost target.

The local `docker-compose.yml` credentials are for development/testing only.
