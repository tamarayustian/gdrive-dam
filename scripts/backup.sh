#!/usr/bin/env bash
# Encrypted PostgreSQL backup for the Google Drive DAM VPS.
#
# Required env:
#   DATABASE_URL      PostgreSQL SQLAlchemy/psycopg URL (password is never printed)
#   AGE_RECIPIENT     age public key (age1...) used to encrypt the dump
# Optional env:
#   BACKUP_DIR            destination directory (default: /srv/backups)
#   BACKUP_CONFIG_FILE    optional app config/env file to encrypt alongside the dump
#   DERIVED_ROOT          optional derived-artifact root; writes an encrypted manifest
#   AGE_BIN               age executable (default: age)
#   PG_DUMP               pg_dump executable (default: pg_dump)
#
# The script writes atomically through a private staging directory and always
# removes plaintext dumps/staging via trap. It never stores media originals:
# only the database dump (metadata/mappings/links/history), optional config and
# an optional derived-file inventory are encrypted.
set -euo pipefail
umask 077

die() {
    echo "backup error: $*" >&2
    exit 1
}

AGE_BIN="${AGE_BIN:-age}"
PG_DUMP="${PG_DUMP:-pg_dump}"
BACKUP_DIR="${BACKUP_DIR:-/srv/backups}"

command -v "$AGE_BIN" >/dev/null 2>&1 || die "age is required for encrypted backups (install age or set AGE_BIN)"
command -v "$PG_DUMP" >/dev/null 2>&1 || die "pg_dump is required (install postgresql-client or set PG_DUMP)"

[ -n "${DATABASE_URL:-}" ] || die "DATABASE_URL is required"
[ -n "${AGE_RECIPIENT:-}" ] || die "AGE_RECIPIENT (age public key) is required"

DB_URL="${DATABASE_URL/+psycopg/}"
case "$DB_URL" in
    postgresql://*|postgres://*) ;;
    *) die "DATABASE_URL must be a PostgreSQL URL (postgresql://...)" ;;
esac

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR" 2>/dev/null || true

STAGING=""
cleanup() {
    if [ -n "$STAGING" ] && [ -d "$STAGING" ]; then
        chmod -R u+rwX "$STAGING" 2>/dev/null || true
        rm -rf "$STAGING"
    fi
}
trap cleanup EXIT INT TERM

STAGING="$(mktemp -d "$BACKUP_DIR/.tmp-backup.XXXXXX")"
chmod 700 "$STAGING"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"

DB_PLAIN="$STAGING/db.dump"
DB_ENC="$STAGING/db-${TIMESTAMP}.dump.age"

echo "Dumping database (encrypted output only; plaintext exists briefly in private staging)..."
"$PG_DUMP" --format=custom --no-owner --no-privileges \
    --dbname="$DB_URL" --file="$DB_PLAIN"
chmod 600 "$DB_PLAIN"

"$AGE_BIN" -r "$AGE_RECIPIENT" -o "$DB_ENC" "$DB_PLAIN"
rm -f "$DB_PLAIN"
chmod 600 "$DB_ENC"

FINAL_FILES=("$DB_ENC")

if [ -n "${BACKUP_CONFIG_FILE:-}" ]; then
    [ -r "$BACKUP_CONFIG_FILE" ] || die "BACKUP_CONFIG_FILE is not readable: $BACKUP_CONFIG_FILE"
    CONFIG_ENC="$STAGING/config-${TIMESTAMP}.age"
    "$AGE_BIN" -r "$AGE_RECIPIENT" -o "$CONFIG_ENC" "$BACKUP_CONFIG_FILE"
    chmod 600 "$CONFIG_ENC"
    FINAL_FILES+=("$CONFIG_ENC")
fi

if [ -n "${DERIVED_ROOT:-}" ]; then
    if [ -d "$DERIVED_ROOT" ]; then
        MANIFEST_PLAIN="$STAGING/derived-manifest.json"
        if command -v python3 >/dev/null 2>&1; then
            python3 - "$DERIVED_ROOT" "$MANIFEST_PLAIN" <<'PY'
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = 0
total = 0
kinds = {}
if root.exists():
    for path in root.rglob("*"):
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        files += 1
        try:
            total += path.stat().st_size
        except OSError:
            pass
        kind = path.parent.name if path.parent.parent != root else path.parent.name
        kinds[kind] = kinds.get(kind, 0) + 1
with open(sys.argv[2], "w", encoding="utf-8") as handle:
    json.dump(
        {
            "root": str(root),
            "file_count": files,
            "total_bytes": total,
            "by_directory": kinds,
            "note": "Inventory only; derived files are regenerable and not backed up here.",
        },
        handle,
        indent=2,
        sort_keys=True,
    )
PY
        else
            {
                echo "derived root inventory (derived files are regenerable)"
                find "$DERIVED_ROOT" -type f | wc -l | tr -d ' '
            } > "$MANIFEST_PLAIN"
        fi
        MANIFEST_ENC="$STAGING/derived-manifest-${TIMESTAMP}.json.age"
        "$AGE_BIN" -r "$AGE_RECIPIENT" -o "$MANIFEST_ENC" "$MANIFEST_PLAIN"
        rm -f "$MANIFEST_PLAIN"
        chmod 600 "$MANIFEST_ENC"
        FINAL_FILES+=("$MANIFEST_ENC")
    else
        echo "warning: DERIVED_ROOT does not exist; skipping derived manifest" >&2
    fi
fi

# Write checksums for the encrypted artifacts, then move everything into place.
(
    cd "$STAGING"
    : > SHA256SUMS
    for file in "${FINAL_FILES[@]}"; do
        base="$(basename "$file")"
        if command -v sha256sum >/dev/null 2>&1; then
            sha256sum "$base" >> SHA256SUMS
        elif command -v shasum >/dev/null 2>&1; then
            shasum -a 256 "$base" >> SHA256SUMS
        elif command -v python3 >/dev/null 2>&1; then
            python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()+"  "+sys.argv[2])' "$base" "$base" >> SHA256SUMS
        fi
    done
)
chmod 600 "$STAGING/SHA256SUMS"

for file in "${FINAL_FILES[@]}"; do
    mv "$file" "$BACKUP_DIR/$(basename "$file")"
    chmod 600 "$BACKUP_DIR/$(basename "$file")"
done
mv "$STAGING/SHA256SUMS" "$BACKUP_DIR/SHA256SUMS-${TIMESTAMP}"
chmod 600 "$BACKUP_DIR/SHA256SUMS-${TIMESTAMP}"

# Remove plaintext leftovers if any path failed before trap.
cleanup
STAGING=""
echo "Backup complete: $BACKUP_DIR/db-${TIMESTAMP}.dump.age"
