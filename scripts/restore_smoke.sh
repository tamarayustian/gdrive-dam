#!/usr/bin/env bash
# Restore-smoke check: decrypt an age-encrypted pg_dump into a temporary
# database, restore it, verify schema and row counts, then drop the temporary
# database. Never restores into a production database target.
#
# Required env:
#   BACKUP_FILE          path to an age-encrypted pg_dump created by backup.sh
#   AGE_IDENTITY_FILE    age private identity file used to decrypt the backup
#   DATABASE_URL         existing PostgreSQL URL used to derive the admin URL
#     OR RESTORE_ADMIN_URL  explicit admin URL (database must be "postgres")
# Optional env:
#   RESTORE_DATABASE_URL explicit temporary DB URL; must be a
#                        google_drive_dam_restore_smoke_* database and must not
#                        equal DATABASE_URL (any other target is refused)
#   AGE_BIN, PG_RESTORE, PSQL  binary overrides (defaults: age, pg_restore, psql)
#
# If a sibling SHA256SUMS-<timestamp> file from backup.sh exists next to
# BACKUP_FILE, its checksum is verified before decrypting.
set -euo pipefail
umask 077

die() {
    echo "restore smoke error: $*" >&2
    exit 1
}

AGE_BIN="${AGE_BIN:-age}"
PG_RESTORE="${PG_RESTORE:-pg_restore}"
PSQL="${PSQL:-psql}"

normalize_url() {
    local url="$1"
    url="${url/+psycopg/}"
    url="${url/postgres:\/\//postgresql:\/\/}"
    printf '%s' "$url"
}

url_db_name() {
    local url="$1"
    local tail="${url##*/}"
    printf '%s' "${tail%%\?*}"
}

url_with_db() {
    local url="$1"
    local db="$2"
    local prefix="${url%/*}"
    printf '%s/%s' "$prefix" "$db"
}

# Reject production targets before checking tools or files so an accidental
# production restore URL is stopped immediately.
if [ -n "${RESTORE_DATABASE_URL:-}" ]; then
    TARGET_URL="$(normalize_url "$RESTORE_DATABASE_URL")"
    case "$TARGET_URL" in
        postgresql://*|postgres://*) ;;
        *) die "RESTORE_DATABASE_URL must be a PostgreSQL URL (postgresql://...)" ;;
    esac
    TARGET_DB="$(url_db_name "$TARGET_URL")"
    case "$TARGET_DB" in
        google_drive_dam_restore_smoke_*) ;;
        *)
            die "Refusing to restore into production/non-smoke target database '$TARGET_DB'; RESTORE_DATABASE_URL must use a google_drive_dam_restore_smoke_* name"
            ;;
    esac
    if [ -n "${DATABASE_URL:-}" ]; then
        EXISTING_URL="$(normalize_url "$DATABASE_URL")"
        if [ "$TARGET_URL" = "$EXISTING_URL" ]; then
            die "Refusing to restore into the production DATABASE_URL target"
        fi
    fi
else
    if [ -z "${DATABASE_URL:-}" ] && [ -z "${RESTORE_ADMIN_URL:-}" ]; then
        die "DATABASE_URL or RESTORE_ADMIN_URL is required to create a temporary restore database"
    fi
fi

if [ -n "${RESTORE_DATABASE_URL:-}" ]; then
    TEMP_URL="$(normalize_url "$RESTORE_DATABASE_URL")"
    TEMP_DB="$(url_db_name "$TEMP_URL")"
    if [ -n "${RESTORE_ADMIN_URL:-}" ]; then
        ADMIN_URL="$(normalize_url "$RESTORE_ADMIN_URL")"
    else
        [ -n "${DATABASE_URL:-}" ] || die "DATABASE_URL or RESTORE_ADMIN_URL is required with RESTORE_DATABASE_URL"
        ADMIN_URL="$(url_with_db "$(normalize_url "$DATABASE_URL")" "postgres")"
    fi
else
    if [ -n "${RESTORE_ADMIN_URL:-}" ]; then
        ADMIN_URL="$(normalize_url "$RESTORE_ADMIN_URL")"
    else
        ADMIN_URL="$(url_with_db "$(normalize_url "$DATABASE_URL")" "postgres")"
    fi
    TEMP_DB=""
    TEMP_URL=""
fi

case "$ADMIN_URL" in
    postgresql://*|postgres://*) ;;
    *) die "admin/restore URL must be a PostgreSQL URL (postgresql://...)" ;;
esac
ADMIN_DB="$(url_db_name "$ADMIN_URL")"
if [ "$ADMIN_DB" != "postgres" ]; then
    die "RESTORE_ADMIN_URL/admin database must be 'postgres' (got '$ADMIN_DB'); refusing unsafe admin target"
fi

if [ -z "$TEMP_DB" ]; then
    TEMP_DB="google_drive_dam_restore_smoke_$$_$(date -u +%Y%m%d%H%M%S)"
    TEMP_URL="$(url_with_db "$ADMIN_URL" "$TEMP_DB")"
fi

case "$TEMP_DB" in
    google_drive_dam_restore_smoke_*) ;;
    *) die "Refusing to restore: temporary database name '$TEMP_DB' is not a smoke target" ;;
esac
case "$TEMP_DB" in
    *[!a-z0-9_]*) die "Refusing to restore: temporary database name contains unsafe characters" ;;
esac
case "$TEMP_URL" in
    postgresql://*|postgres://*) ;;
    *) die "temporary restore URL must be a PostgreSQL URL (postgresql://...)" ;;
esac

command -v "$AGE_BIN" >/dev/null 2>&1 || die "age is required to decrypt backups (install age or set AGE_BIN)"
command -v "$PG_RESTORE" >/dev/null 2>&1 || die "pg_restore is required (install postgresql-client or set PG_RESTORE)"
command -v "$PSQL" >/dev/null 2>&1 || die "psql is required (install postgresql-client or set PSQL)"

[ -n "${BACKUP_FILE:-}" ] || die "BACKUP_FILE is required"
[ -f "$BACKUP_FILE" ] || die "BACKUP_FILE not found: $BACKUP_FILE"
[ -n "${AGE_IDENTITY_FILE:-}" ] || die "AGE_IDENTITY_FILE is required"
[ -f "$AGE_IDENTITY_FILE" ] || die "AGE_IDENTITY_FILE not found: $AGE_IDENTITY_FILE"

# Verify the encrypted dump checksum when backup.sh's sibling checksum file is
# present (best-effort for ad-hoc backups copied without SHA256SUMS).
BACKUP_BASE="$(basename "$BACKUP_FILE")"
BACKUP_DIR_NAME="$(dirname "$BACKUP_FILE")"
TIMESTAMP=""
case "$BACKUP_BASE" in
    db-*.dump.age)
        TIMESTAMP="${BACKUP_BASE#db-}"
        TIMESTAMP="${TIMESTAMP%.dump.age}"
        ;;
esac
if [ -n "$TIMESTAMP" ]; then
    SUMS_FILE="${BACKUP_DIR_NAME}/SHA256SUMS-${TIMESTAMP}"
    if [ -f "$SUMS_FILE" ]; then
        EXPECTED_SHA=""
        while read -r hash name _; do
            if [ "$name" = "$BACKUP_BASE" ]; then
                EXPECTED_SHA="$hash"
                break
            fi
        done < "$SUMS_FILE"
        if [ -n "$EXPECTED_SHA" ]; then
            ACTUAL_SHA=""
            if command -v sha256sum >/dev/null 2>&1; then
                read -r ACTUAL_SHA _ <<< "$(sha256sum "$BACKUP_FILE")"
            elif command -v shasum >/dev/null 2>&1; then
                read -r ACTUAL_SHA _ <<< "$(shasum -a 256 "$BACKUP_FILE")"
            elif command -v python3 >/dev/null 2>&1; then
                ACTUAL_SHA="$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$BACKUP_FILE")"
            else
                echo "warning: no sha256 tool available; skipping backup checksum verification" >&2
            fi
            if [ -n "$ACTUAL_SHA" ] && [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
                die "backup checksum mismatch for $BACKUP_BASE; refusing restore"
            fi
        fi
    fi
fi

STAGING=""
DB_CREATED=0
cleanup() {
    if [ "$DB_CREATED" -eq 1 ]; then
        "$PSQL" "$ADMIN_URL" -v ON_ERROR_STOP=1 -q \
            -c "DROP DATABASE IF EXISTS \"$TEMP_DB\" WITH (FORCE)" >/dev/null 2>&1 || true
    fi
    if [ -n "$STAGING" ] && [ -d "$STAGING" ]; then
        chmod -R u+rwX "$STAGING" 2>/dev/null || true
        rm -rf "$STAGING"
    fi
}
trap cleanup EXIT INT TERM

STAGING="$(mktemp -d "${TMPDIR:-/tmp}/dam-restore-smoke.XXXXXX")"
chmod 700 "$STAGING"
DUMP_PLAIN="$STAGING/db.dump"

echo "Decrypting backup into private temporary staging..."
"$AGE_BIN" -d -i "$AGE_IDENTITY_FILE" -o "$DUMP_PLAIN" "$BACKUP_FILE"
chmod 600 "$DUMP_PLAIN"

echo "Creating temporary restore database $TEMP_DB..."
"$PSQL" "$ADMIN_URL" -v ON_ERROR_STOP=1 -q \
    -c "CREATE DATABASE \"$TEMP_DB\""
DB_CREATED=1

echo "Restoring dump into temporary database..."
"$PG_RESTORE" --no-owner --no-privileges --exit-on-error \
    --dbname="$TEMP_URL" "$DUMP_PLAIN"

EXPECTED_TABLES="app_settings change_events audience_link_items audience_links item_tags face_cluster_members face_clusters face_observations auto_annotations media_artifacts drive_items entity_aliases master_entities jobs drive_sync_state users"
MISSING_TABLES=""
for table in $EXPECTED_TABLES; do
    exists="$("$PSQL" "$TEMP_URL" -At -v ON_ERROR_STOP=1 -c "SELECT to_regclass('public.${table}') IS NOT NULL")"
    if [ "$exists" != "t" ]; then
        MISSING_TABLES="$MISSING_TABLES $table"
    fi
done
if [ -n "$MISSING_TABLES" ]; then
    die "schema verification failed; missing tables:$MISSING_TABLES"
fi

ALEMBIC_COUNT="$("$PSQL" "$TEMP_URL" -At -v ON_ERROR_STOP=1 -c "SELECT count(*) FROM public.alembic_version")"
if [ "${ALEMBIC_COUNT:-0}" -lt 1 ]; then
    die "schema verification failed; alembic_version is empty"
fi

COUNTS=""
for table in $EXPECTED_TABLES; do
    count="$("$PSQL" "$TEMP_URL" -At -v ON_ERROR_STOP=1 -c "SELECT count(*) FROM public.${table}")"
    case "$count" in
        ''|*[!0-9]*) die "row count verification failed for $table" ;;
    esac
    COUNTS="${COUNTS}${table}=${count} "
done

echo "Restore smoke PASS: schema verified (all expected tables + alembic_version present); row counts: ${COUNTS}"
