#!/usr/bin/env bash
# Run only the offline end-to-end acceptance flow against the test database.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for tool in ffmpeg ffprobe; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: required tool '$tool' is not available (install ffmpeg)" >&2
        exit 1
    fi
done

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export DRIVE_SYNC_ENABLED=false

echo "==> Backend end-to-end acceptance flow (tests/test_e2e_flow.py)"
E2E_LOG="$(mktemp)"
trap 'rm -f "$E2E_LOG"' EXIT
./scripts/test_backend.sh tests/test_e2e_flow.py -q -rs | tee "$E2E_LOG"
if grep -Eq '[0-9]+ skipped' "$E2E_LOG"; then
    echo "error: E2E acceptance tests were skipped; all E2E checks must run" >&2
    exit 1
fi
