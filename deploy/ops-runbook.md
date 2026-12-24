# Google Drive DAM VPS Operations Runbook

This runbook covers the production single-VPS deployment (FastAPI app + local
indexing worker + pgvector PostgreSQL), the temporary local-GPU burst
backfill, the HKD budget gate, encrypted backups/restore smoke, monitoring,
secrets and shared-link handling.

**Status of production gates: PENDING.** This repository contains local
offline tests and packaging only. No real Google Workspace/Shared Drive
credentials, real OAuth login, real GPU/model provider run, real 11 TB
backfill, Wasabi/B2/Drive integration, or production restore smoke has been
executed. Do not claim a pilot pass until the real sample benchmark, restore
smoke and security checks below are run on staging/VPS and their evidence
files are recorded.

## 1. Architecture and sizing

- `db`: `pgvector/pgvector:pg16`, internal Compose network only, persistent
  `pgdata` volume. No published database port.
- `app`: FastAPI serving `/api/*`, `/auth/*`, `/healthz` and the built SPA;
  only bound to `127.0.0.1:${APP_PORT:-8000}` for a TLS reverse proxy/tunnel.
  Runs `alembic upgrade head` before starting uvicorn.
- `worker`: same image running `python -m app.worker.local_worker`; claims
  `index_media` jobs, streams originals from Google Drive, writes derived-only
  artifacts to `/srv/derived`, and persists metadata/embeddings/annotations.
- Volumes: `pgdata` (database), `derived` (`/srv/derived`, thumbnails/posters/
  video proxies), `backups` (`/srv/backups`, encrypted DB dumps), `models`
  (`/srv/models:ro`, provisioned local model weights), host `/srv/secrets:ro`
  (Google service account JSON; never committed), and `burst_scratch` for
  temporary spill/scratch use.

Sizing target: one 4 vCPU / 16 GB RAM / SSD VPS for ~10 concurrent viewers
and ~50 gallery users. This is a planning assumption to validate after the
pilot: video proxy storage and CPU caption/face/embedding throughput are the
main variables. Single VPS, no HA; Google Drive remains the canonical copy of
originals. If measured index size, CPU or egress pushes recurring cost outside
the HKD 150–300/month target, report the trade-off before full backfill.

## 2. Prerequisites and Google Workspace access (PENDING real setup)

### 2.1 Google Workspace / Drive read-only prerequisite

1. Google Workspace admin (or delegated admin) confirms the Shared Drive that
   holds the library and its total size/file count.
2. Create/choose a Google Cloud project, enable the **Google Drive API**, and
   create a service account with a JSON key. Keep the key on the VPS only at
   `/srv/secrets/google-service-account.json` (`chmod 600`, owned by root/dam;
   mounted read-only).
3. Give the service-account email **Viewer** access on the Shared Drive (or at
   minimum the library folder). The app uses only
   `https://www.googleapis.com/auth/drive.readonly`; never grant editor/write
   access. Drive writes are never performed; originals stay in Drive.
4. Shared Drive scope: the implementation uses `supportsAllDrives=true`,
   `includeItemsFromAllDrives=true`, `corpora=drive` and `driveId=...`.
   `DRIVE_IDS` must list Shared Drive IDs (comma-separated or JSON list).
   Optional folder scoping: set `DRIVE_FOLDER_IDS` to one or more root folder
   IDs (comma-separated or JSON list; find the value after `/folders/` in a
   folder URL) and all descendant subfolders are watched recursively. Leave
   `DRIVE_FOLDER_IDS` empty to watch the whole Shared Drive via the change
   feed. When folder scoping is enabled:
   - The app polls the recursive folder tree with read-only `files.list` calls
     (`'<folderId>' in parents and trashed = false`, `corpora=allDrives`,
     `supportsAllDrives=true`) instead of using the Shared Drive change feed.
     New uploads appear within `DRIVE_POLL_SECONDS`, and moves out of the
     watched tree are soft-deleted by the full scan.
   - Folder-level **Viewer** access for the service account is sufficient;
     Shared Drive membership is not required. If a configured folder is
     missing, trashed, not a folder, or belongs to a different drive, sync
     fails safely without soft-deleting the library.
   - Each watched Shared Drive must have at least one configured folder root.
     Do not put folder IDs in `DRIVE_IDS`.
5. If Workspace policy prevents adding a service account to a Shared Drive
   (or admin requires user-owned access): use the OAuth read-only fallback.
   Create an OAuth client, obtain a read-only user token
   (`drive.readonly`) for a dedicated service user, and set
   `GOOGLE_DRIVE_ACCESS_TOKEN` at runtime (prefer mounting a short-lived/
   refreshed token via a local helper; never commit it). Verify the chosen
   identity can see the Shared Drive with `files.list` before the pilot.
6. Network egress from the VPS/burst host to Google Drive API/download must be
   allowed. No external AI providers or third-party analytic endpoints are
   used for media.

### 2.2 User sign-in, allowlist and roles

- Create a separate Google OAuth **web** client for user sign-in; set
  `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and redirect URI
  `https://<dam-host>/auth/google/callback`.
- Users cannot self-register. Provision the first maintainer/allowlist row with
  the idempotent Google-only CLI (no passwords accepted):
  ```bash
  DATABASE_URL=postgresql+psycopg://... ./scripts/bootstrap_maintainer.py \
    --email maintainer@example.org --name "Library Maintainer" --role maintainer
  ```
  `--name` is optional (omitted preserves an existing display name) and
  `--role` defaults to `maintainer` (also accepts `leader`, `team_member`,
  `regular_member`). Re-running updates the same case-insensitive email to
  active/approved. There are **no** built-in admin trigger/bootstrap endpoints;
  after bootstrap, a maintainer/leader approves Google accounts through
  `/api/admin/users` by exact email and assigns roles:
  - maintainer: all content, system, allowlist, links, undo
  - leader: content, links, allowlist help (cannot modify maintainers), undo
  - team_member: content, links, undo
  - regular_member: whole library, descriptive tags/master mappings, no links/
    allowlist/system/undo
- Roles and active status are enforced server-side on every API; disabled or
  unapproved accounts are rejected at login. Shared-link viewers are
  token-only and never need an account.
- Set `ALLOWED_HOSTS` to the public hostname plus `app,localhost,127.0.0.1`
  (the worker calls the app through Compose DNS). Terminate TLS at a reverse
  proxy/tunnel; never expose port 8000, PostgreSQL, or worker/debug ports
  publicly.

### 2.3 Local-only models and offline provisioning

- No external AI provider or URL model endpoint is accepted. `MODEL_PROVIDER`
  must remain `local`; `LocalModelAnalyzer` rejects `http(s)://`/other URLs
  and forces `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `local_files_only=True`.
- Provision model weights ahead of deployment in `/srv/models` (or the
  `models` volume):
  - CLIP image/text embedding directory for `MODEL_EMBEDDING_ID`
    (512-d vector schema; `EMBEDDING_DIM=512` fixed).
  - Local VLM/caption directory for `MODEL_CAPTION_ID`.
  - InsightFace pack directory containing `.onnx` detection+recognition models
    for `MODEL_FACE_ID` (layout `<root>/models/<pack>` or exact pack path;
    `FACE_EMBEDDING_DIM=512`).
- Install optional local runtime packages (`torch`, `transformers`,
  `insightface`/onnxruntime as appropriate) during image/model provisioning
  in a private build step or local wheelhouse; do not download weights at
  runtime. `ffmpeg`/`ffprobe` and Pillow are included in the image for local
  metadata/thumbnail/proxy/frame extraction. Standard Pillow handles
  JPEG/PNG/WebP/TIFF/GIF/BMP; `.heic`/`.heif` extensions are recognized for
  classification, but real HEIC/HEIF (and camera RAW) decoding is not included
  in the base image and is a **PENDING** production gate requiring a validated
  local plugin/build step (e.g. pillow-heif/libheif) or documented conversion
  path.
- Candidate face clustering defaults are configurable via
  `FACE_CLUSTER_SIMILARITY_THRESHOLD=0.6` (`(0, 1]`),
  `FACE_CLUSTER_MIN_SCORE=0.6` (`[0, 1]`) and
  `FACE_CLUSTER_MIN_BBOX_FRACTION=0.02` (`[0, 1]`); faces below a gate remain
  inspectable observations but are not suggested as unnamed candidates.
- Optional path/env settings treat empty/whitespace values safely:
  `GOOGLE_SERVICE_ACCOUNT_FILE=` / `BURST_SCRATCH_ROOT=` mean unset (allowing
  OAuth access-token fallback / worker defaults), and `GOOGLE_REDIRECT_URI=`
  falls back to `http://localhost:8000/auth/google/callback`.
- Verify offline model loading and a small sample end-to-end before enabling
  production sync; `MODEL_DEVICE=cpu` is the VPS default.

## 3. Initial pilot: sample benchmark, budget gate, backfill

Run the sample benchmark **before** any full-library backfill:

1. Deploy staging/Compose with a representative sample (mixed photos/videos,
   real HEIC/RAW if present, long/typical videos) and run the real pipeline on
   an approved temporary GPU/compute host or CPU sample. Measure per-sample
   wall time, original bytes, derived thumbnail/poster/proxy bytes, DB/index
   bytes, failure rate and quality.
2. Put the aggregates in a JSON file, e.g. `sample-metrics.json`:
   ```json
   {
     "sample_files": 500,
     "sample_seconds": 3600,
     "sample_original_bytes": 107374182400,
     "sample_derived_bytes": 21474836480,
     "sample_index_bytes": 104857600,
     "total_files": 150000,
     "total_original_bytes": 11811160064000,
     "gpu_hourly_hkd": 25,
     "vps_monthly_hkd": 120,
     "backup_monthly_hkd": 15,
     "storage_hkd_per_gb_month": 0.6
   }
   ```
   (Replace with real measured values; the numbers above are only an example
   format. The tool itself never calls Drive/providers and always marks output
   `"measured": false` — it is an estimate, not fabricated GPU evidence.)
3. Run the gate:
   ```bash
   python3 scripts/benchmark_sample.py --sample 500 \
     --metrics-file sample-metrics.json --output evidence.json \
     --monthly-budget-hkd 300 --one-time-cap-hkd 12000
   ```
   - Hard one-time cap: **HKD 12,000**. Monthly threshold defaults to
     **HKD 300** (target range HKD 150–300; pass a lower threshold if policy
     requires). The cap cannot be raised above HKD 12,000.
   - Output includes JSON evidence keys `estimated_burst_cost_hkd`,
     `estimated_storage_gb`, `estimated_total_hours`, `monthly_cost_hkd`,
     `gate` (`GO`/`REFUSE`), `status` (`PASS`/`REFUSE`) and
     `refusal_reasons`. Exit code is non-zero on `REFUSE`.
   - If `REFUSE`, stop and revise scope/model/throughput with the budget
     owner; do not start the full backfill.
4. Only after `PASS` and explicit approval of the recorded estimate, run the
   full backfill via the burst worker (section 4), monitoring actual spend
   and stopping before HKD 12,000. Report actual one-time cost and measured
   ongoing cost; extra burst runs require explicit approval.

## 4. GPU burst setup, operation and teardown

The burst worker is temporary compute that accelerates the one-time backfill;
it is destroyed after backfill (no permanent GPU). No external AI provider is
used: models run locally on the rented burst host.

### Setup

1. Rent temporary GPU/private compute in an approved nearby region (prefer
   Singapore/Hong Kong; record provider/region/cost and confirm PDPO/
   Workspace terms). Use scratch disk sized for largest originals/proxies and
   provider VPC firewall rules that allow only private access to the VPS.
2. Build/run the same image or a venv on the burst host with `ffmpeg`/
   `ffprobe`, Pillow, local model weights, and the repository code. Do not
   bake credentials into the image.
3. Make the internal burst API reachable **only over a private path**
   (WireGuard/Tailscale/private VPC network, SSH tunnel, or Cloudflare Tunnel
   with an access policy limited to the burst host). Do not publish
   `/internal/burst/*` on the public internet.
4. Configure runtime secrets/config on the burst host (not committed):
   - `BURST_SHARED_TOKEN` — same long random token as the VPS app; rotate if
     exposed.
   - `BURST_API_URL` — private internal burst API base URL.
   - `GOOGLE_SERVICE_ACCOUNT_FILE` or `GOOGLE_DRIVE_ACCESS_TOKEN` — read-only
     Drive identity (same as VPS; never reuse production OAuth client rows).
   - `MODEL_PROVIDER=local`, local model paths, `MODEL_DEVICE=cuda` (or
     urgent CPU), `DERIVED_ROOT` unused locally, `BURST_SCRATCH_ROOT` on the
     ephemeral scratch disk.
5. Start the worker and watch logs/queue:
   ```bash
   python -m app.worker.burst_worker --api-url "$BURST_API_URL" \
     --scratch-root /mnt/burst-scratch --poll-seconds 5
   ```
   The worker:
   - leases only queued `index_media` jobs via `POST /internal/burst/jobs/lease`
   - receives item metadata + a generated `worker_id` (sent as
     `X-Burst-Worker-Id` with `X-Burst-Token` on all uploads/complete/fail)
   - downloads original bytes directly from Drive into a unique scratch dir,
     runs the same pure `process_file` pipeline (models local-only), uploads
     only derived artifacts (`thumbnail`, `poster`, `video_proxy`,
     `sampled_frame`) via `PUT /internal/burst/jobs/{id}/artifacts/{kind}/{filename}`,
     then `POST .../complete` or `.../fail`
   - removes temporary originals/frames/scratch in `finally` on success,
     failure, interrupt and SIGTERM; completes are idempotent on retry.
   The API rejects originals/unknown kinds/bad suffixes/path traversal/oversize
   bodies, validates finite metadata/embeddings/artifact paths/generation, and
   imports derived rows transactionally (no `ChangeEvent`/audience-link writes).

### Monitoring during backfill

- `docker compose -f deploy/docker-compose.vps.yml logs -f app worker`
- Query PostgreSQL job counts by status/attempts (do not print tokens):
  `SELECT status, count(*) FROM jobs WHERE type='index_media' GROUP BY status;`
- Watch derived disk (`du -sh /srv/derived` per named volume/container),
  scratch disk on burst host, and actual provider spend against HKD 12,000.
- Stop immediately if spend approaches the cap, derived storage/estimate
  diverges materially, or error rate is high. Failed jobs remain in `jobs`
  with `last_error` for retry/inspection.

### Teardown (mandatory after backfill)

1. Stop the burst worker (`SIGTERM`/stop) and confirm it is not running.
2. Record final job counts/errors, actual spend and storage size.
3. Wipe/delete the burst scratch disk and any temporary VM disks/snapshots;
   verify no original media or derived temp files remain locally.
4. Rotate/revoke `BURST_SHARED_TOKEN` and delete Google read-only credentials
   used only by the burst host; remove cloud firewall/tunnel access for it.
5. Terminate GPU/VM instances and verify no lingering billing resources.
6. Confirm the VPS local worker handles ongoing incremental indexing; no
   permanent GPU remains.

## 5. Upload and index lifecycle

- Drive sync is an in-process background loop started by the app lifespan only
  when `DRIVE_SYNC_ENABLED=true`, `DRIVE_IDS` is non-empty and a service-account
  file or read-only access token is configured; it polls at `DRIVE_POLL_SECONDS`.
  With `DRIVE_FOLDER_IDS` unset it scans Shared Drive media and the change feed.
  With `DRIVE_FOLDER_IDS` set it recursively polls the configured folder roots
  and their subfolders (read-only `files.list`, no change feed required; a
  folder-level Viewer service account works), and each poll is a full scan for
  move/trash reconciliation. There is no manual/admin sync trigger endpoint.
  Originals are never downloaded into persistent storage by sync. Test runners
  force `DRIVE_SYNC_ENABLED=false` so local developer credentials cannot
  autostart polling in TestClient lifespan.
- Sync creates/updates `drive_items` and enqueues `index_media` jobs with
  payload `{drive_file_id, drive_id, revision}` and dedupe keys
  `index_media:{file_id}:{revision}` (reprocess uses `:reprocess:N`).
- Status flow: `active/indexing` → `ready` after derived import, or `failed`
  with `last_error`; deleted/trashed files are marked `deleted` and stale
  derived rows are purged. Revision changes purge stale derived rows and
  reindex.
- `JobQueue`: `FOR UPDATE SKIP LOCKED` claim, attempts, stale lease reclaim
  (`JOB_STALE_SECONDS`), retry backoff (`JOB_RETRY_BACKOFF_SECONDS`), terminal
  failures retained. Burst lease uses the same queue restricted to
  `index_media`.
- Originals stream only into per-job temp directories and are deleted in
  `finally`; derived-only store accepts `thumbnail`, `poster`, `video_proxy`,
  `sampled_frame` with size cap `ARTIFACT_MAX_BYTES`. DB stores metadata,
  embeddings, annotations, face observations and artifact relpaths.
- Tags/entity/face-cluster/undo changes are human-only `ChangeEvent` rows;
  indexing never creates `ChangeEvent` or modifies audience links.
- Orphan derived-artifact cleanup: deleting/trashing an item triggers a
  targeted cleanup after commit, and each successful sync poll runs a full
  sweep (`cleanup_orphan_artifacts`). It deletes only unreferenced generation
  directories/legacy files inside the resolved derived root while holding the
  existing generation advisory lock, keeps `media_artifacts`-referenced
  generations, protects active burst generations, skips locked/in-flight work,
  is idempotent, logs failures without failing sync, and never touches
  originals or non-artifact paths. The full sweep walks all derived item
  directories each poll (acceptable for pilot scale; throttle later if the
  derived root becomes large).

## 6. Backups and restore smoke

- Backups are **encrypted** with `age`. Generate a keypair offline:
  ```bash
  age-keygen -o ~/dam-backup-identity.txt   # keep private key offline/secure
  # Store the age1... public recipient in deploy/.env or backup env
  ```
  Never keep the private identity on the same VPS as the backups; back up
  `db-*.dump.age` off-host (cheap object storage/other encrypted copy).
- Backup payload: custom-format `pg_dump` of the app DB (users/mappings/
  links/history/settings/derived metadata), optional `BACKUP_CONFIG_FILE`
  encrypted (if it contains secrets, protect the identity key accordingly),
  and optional encrypted `DERIVED_ROOT` file-count/size manifest. Originals are
  in Drive and are never backed up here; derived files are regenerable.
- Run from the app container or a host with `age`, `pg_dump`,
  `postgresql-client` (both installed in the image):
  ```bash
  docker compose -f deploy/docker-compose.vps.yml --env-file deploy/.env \
    exec app bash scripts/backup.sh
  ```
  Required env: `DATABASE_URL`, `AGE_RECIPIENT`; optional `BACKUP_DIR`
  (default `/srv/backups`), `BACKUP_CONFIG_FILE`, `DERIVED_ROOT`. The script
  creates a private 0700 staging dir, fails clearly if `age`/`pg_dump` are
  missing, removes plaintext via trap, encrypts, writes SHA256SUMS and moves
  files atomically with 0600 permissions.
- Schedule daily backups (host cron or systemd timer calling the container),
  keep at least 7–14 days plus periodic offsite copy, and monitor latest
  timestamp/size.
- Restore smoke (run after first backup and periodically; required before
  go-live):
  ```bash
  docker compose -f deploy/docker-compose.vps.yml --env-file deploy/.env \
    exec -e AGE_IDENTITY_FILE=/srv/secrets/dam-backup-identity.txt \
    -e BACKUP_FILE=/srv/backups/db-YYYYMMDDTHHMMSSZ.dump.age \
    app bash scripts/restore_smoke.sh
  ```
  with `BACKUP_FILE`, `AGE_IDENTITY_FILE` (mounted only during test),
  `DATABASE_URL`/`RESTORE_ADMIN_URL` (admin URL database must be `postgres`).
  If backup.sh's sibling `SHA256SUMS-<timestamp>` exists it verifies the dump
  checksum before decrypting. It refuses production targets, decrypts
  to a private temp dir, creates a temporary
  `google_drive_dam_restore_smoke_*` database, restores with
  `pg_restore --exit-on-error`, verifies all expected tables plus
  `alembic_version` and row counts, then drops the temp DB and removes
  plaintext via trap. Real VPS restore smoke evidence is **PENDING** until run
  on the deployed stack with real `age`/PostgreSQL.
- Disaster recovery: provision a fresh VPS, restore latest encrypted dump to
  the real DB (after explicit confirmation of target), restore derived
  artifacts if desired or allow workers to regenerate them, re-provision
  secrets/models, then start app/worker. Drive originals remain untouched.

## 7. Monitoring, logs and health

- Health: `curl -fsS http://127.0.0.1:8000/healthz` returns `{"status":"ok",
  "database":"ok"}`; Compose healthchecks cover app and db.
- Logs: `docker compose -f deploy/docker-compose.vps.yml logs -f app worker db`.
  The Compose app command and Dockerfile default start uvicorn with
  `--no-access-log`, so public link tokens in `/s/<token>` and
  `/api/public/links/<token>` are not written to app container access logs.
  Access logs are still produced at the reverse proxy/tunnel; mask `/s/` and
  `/api/public/links/` tokens there (disable or redact access logging for
  those paths). App logs never log `BURST_SHARED_TOKEN`, session cookies, CSRF
  tokens, Google secrets or public link tokens.
- Alert/monitor: disk usage on PostgreSQL/derived/backups (and `/tmp` for
  proxy uploads), container restarts, healthcheck failures, failed/stale job
  counts, backup age/checksum, TLS certificate expiry, repeated 401/429/5xx.
- Log rotation: configure Docker `logging` driver limits and host logrotate;
  do not ship raw request headers/query strings to third-party analytics.

## 8. Secrets handling

- `deploy/.env` is untracked (`.gitignore` ignores `.env`/`.env.*` except
  `.env.example`), `chmod 600`, never committed, pasted in tickets, or baked
  into images. Root `.dockerignore` also excludes `.env*`/secrets, `.git`,
  `.venv`, `node_modules`, `derived`, `.superpowers`, build output and caches
  from the Docker build context; `deploy/.env.example` contains placeholders
  only and is not copied into the image.
- Generate `SESSION_SECRET` and `BURST_SHARED_TOKEN` with at least 32–64
  random bytes (`openssl rand -base64 48`); use distinct values per
  environment. Rotate burst token after backfill/teardown or on suspicion.
- Google service-account JSON lives in `/srv/secrets` (host-only, 0600,
  mounted `:ro`) or Docker secrets; OAuth client secret only in `.env`/secret
  manager. Delete burst-only credentials when GPU instances are destroyed.
- `age` private identity stays offline; public recipient on VPS. Never print
  env values in scripts/logs; `backup.sh` prints paths only and never the
  database URL/password.

## 9. Shared-link token handling

- Public viewer links use a random capability token in `/s/<token>` and
  `/api/public/links/<token>`. Invalid/disabled links return a uniform
  `404 link_unavailable` without echoing/token enumeration. Tokens are never
  logged or included in rate-limit keys (rate limit keys use a hash).
- Downloads are disabled per-link by default policy toggle as needed
  (`download_enabled=false` hides download controls and returns `403` on the
  `/download` endpoint while metadata/thumbnail/stream/detail routes continue
  to work); disable/re-enable keeps the same link ID and token regeneration is
  not implicit. Links use a frozen snapshot of ready items unless explicitly
  replaced; link edits never create `ChangeEvent` rows. Link management counts/
  items show only ready-visible snapshot items and report
  `unavailable_item_count` for trashed/deleted hidden rows without exposing
  their metadata; the internal membership list is only rewritten by an explicit
  snapshot replace.
- Public gallery/search facets (people, speakers, ministry groups, event tags)
  are computed from the ready snapshot only; outside-snapshot entities/tags,
  aliases and library-wide counts are never returned. Public search accepts
  `q`, `person_ids`, `speaker_ids`, `ministry_group_ids`, `event_tags`,
  `media_type`, `date_from`, `date_to`, `page`, `per_page` and the server
  overwrites any caller scope with the link snapshot. The viewer paginates with
  `has_more`/Load more for gallery and search instead of truncating at 48.
- Serve only over HTTPS; uvicorn access logging is disabled in Compose/
  Dockerfile and reverse-proxy access logs must also mask `/s/` and
  `/api/public/links/` paths; share URLs through appropriate channels; disable
  compromised links.
- In-memory public search rate limiting is per-process and resets on restart;
  add reverse-proxy/WAF rate limits for internet-facing production if needed.
  `download_enabled` and link snapshots do not make originals public beyond
  the intended audience.

## 10. Known limits and pre-pilot checklist

- Single VPS, no HA; PostgreSQL/derived/backups on one host until offsite copy
  is configured. Recurring cost target depends on measured derived proxy
  storage.
- Tests verify burst API/worker roundtrip offline with fake Drive/analyzer,
  benchmark math/gate boundaries, script syntax and actionable missing-tool/
  refused-production errors. Deferred pilot scalability/HEIC handling is
  explicit: real HEIC/HEIF/RAW decoding requires additional local build/plugin
  work and real sample validation; the orphan derived-artifact sweep scans all
  derived item directories per poll; public search rate limiting is in-memory
  per process; and the public viewer loads 48 items per page with Load more.
  Real Google Workspace/Shared Drive admin setup and credentials, real Google
  OAuth/allowlist/admin login checks, local model licensing/weights/runtime
  offline verification, real HEIC/RAW handling, sample throughput and measured
  storage, GPU provider/region/benchmark/backfill, real Wasabi/B2/Drive storage
  gate, real `age` backup/restore smoke on VPS and real TLS/domain/reverse
  proxy remain **PENDING** production gates. Record evidence before go-live;
  never fabricate a pilot pass.
- Checklist before full backfill: Workspace/Shared Drive read-only access
  verified; OAuth/allowlist roles tested; local models offline-verified;
  sample benchmark JSON evidence recorded with `gate=GO` (≤ HKD 12,000
  one-time and ≤ approved monthly threshold); VPS sizing/disk monitored;
  daily encrypted backup + restore smoke passed with real `age`/temp DB;
  secrets rotated/protected; links/token logging masked; burst teardown plan
  approved; actual costs reported.

## 11. Offline acceptance verification (local/CI)

The complete offline acceptance suite for the Drive DAM workflow is run with:

```bash
./scripts/check_all.sh
```

The runner fails fast with clear errors if `ffmpeg`, `ffprobe`, `node` or
`npm` are unavailable, forces offline HF env and `DRIVE_SYNC_ENABLED=false`,
can be run from any working directory, and performs in order (without running
E2E twice):

1. **Backend suite:** `./scripts/test_backend.sh -q
   --ignore=tests/test_e2e_flow.py` — starts/uses the local pgvector test
   database, resets only its `google_drive_dam_test` public schema, runs
   Alembic, and runs all backend pytest tests except the E2E flow.
2. **Frontend:** from `frontend/`, `npm test -- --run` (Vitest), then
   `npx tsc --noEmit`, then `npm run build`.
3. **End-to-end acceptance flow:** `./scripts/test_backend.sh
   tests/test_e2e_flow.py -q -rs` (or `./scripts/e2e_smoke.sh` for this step
   alone). The runner fails if E2E tests were skipped (e.g. missing
   ffmpeg/ffprobe) so it cannot report a false green. It exercises the real
   FastAPI HTTP API against the migrated test database with offline fakes only:
   - fake Google OAuth callback login, allowlist provisioning via `/api/admin/users`,
     role/capability matrix, CSRF enforcement, unapproved/disabled rejection;
   - fake Drive full scan + delta changes and the local worker pipeline with a
     deterministic offline analyzer: automatic captions/embeddings/faces with
     no manual tags, natural-language search, new-upload auto-indexing,
     trash/delete removal, and assertion that no original bytes/filenames are
     persisted under `DERIVED_ROOT` (derived kinds only);
   - approved regular member whole-library search/read, bulk event/action/person
     tags, speaker/group mappings, person/group merges, immediate team search
     visibility, and denied link/admin/undo/system capabilities;
   - team tags/mappings kept separate from audience-link snapshots, snapshot
     stability across tag edits/replacements/new uploads, disable/re-enable
     preserving token/snapshot/settings, and unauthenticated token-scoped
     public gallery/search/detail/stream/thumbnail/download with the download
     toggle, uniform unavailable 404s and no library-wide leaks;
   - history/undo of one bulk tag action, later-change 409 conflicts, merge
     undo restoring mapping in search, history before/after/actor fields,
     absence of link/system/index mutations from history, and regular-member
     read-only history.

The run is offline: tests use fake OAuth/Drive/analyzer implementations,
synthetic JPEG/MP4 media generated locally with ffmpeg, and no external
network, credentials, model downloads or GPU. The test database is reset and
each test truncates its rows; the dev/demo database `google_drive_dam` is not
touched by these checks.

**Production gates remain PENDING after an offline pass.** Passing
`./scripts/check_all.sh` proves repository wiring and offline behavior only;
it is not pilot/production evidence. The following still require real staging
execution and recorded evidence before go-live:

- real Google Workspace/Shared Drive admin access and read-only service/OAuth
  verification, plus real Google OAuth login, allowlist/admin provisioning and
  role-matrix checks;
- local model licensing (CLIP/caption/InsightFace), caption/embedding/face
  quality, provisioned weights and offline runtime verification (no external
  AI providers);
- real HEIC/HEIF and camera RAW decoding/handling validation (base image
  Pillow does not include a HEIC plugin; HEIC/RAW remain unsupported until a
  plugin/conversion path is provisioned and verified);
- real sample throughput and measured index/derived-proxy storage on
  representative media (including long videos);
- enforcement and measured spend against the hard HKD 12,000 one-time cap and
  the HKD 150–300/month ongoing cost target;
- VPS sizing/disk monitoring, TLS/domain/reverse proxy, real encrypted `age`
  backup/restore smoke, and the approved GPU burst provider/region/pricing/
  teardown plan (temporary GPU destroyed after backfill).
