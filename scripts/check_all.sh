#!/usr/bin/env bash
# Offline verification runner for the Google Drive DAM project.
# Runs the full backend suite (excluding the E2E flow), frontend
# Vitest/typecheck/build, then the end-to-end acceptance flow once. Uses only
# the test database and offline fakes; no external network, credentials, model
# downloads or GPU are required.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

require_tool() {
    local tool="$1"
    local hint="$2"
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: required tool '$tool' is not available ($hint)" >&2
        exit 1
    fi
}

# Fail fast with actionable errors instead of letting media/frontend/E2E tests
# skip or fail obscurely.
require_tool ffmpeg "install ffmpeg (macOS: brew install ffmpeg; Debian: apt-get install ffmpeg)"
require_tool ffprobe "install ffmpeg/ffprobe (macOS: brew install ffmpeg; Debian: apt-get install ffmpeg)"
require_tool node "install Node.js 20+ to run frontend tests/build"
require_tool npm "install npm/Node.js 20+ to run frontend tests/build"

# Keep any accidental model runtime strictly offline and never let a developer
# shell's Drive credentials autostart the background sync loop in tests.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export DRIVE_SYNC_ENABLED=false

echo "==> Backend test suite (./scripts/test_backend.sh -q --ignore=tests/test_e2e_flow.py)"
./scripts/test_backend.sh -q --ignore=tests/test_e2e_flow.py

echo "==> Frontend tests, typecheck and build"
(
    cd frontend
    npm test -- --run
    npx tsc --noEmit
    npm run build
)

echo "==> Backend end-to-end acceptance flow (tests/test_e2e_flow.py)"
E2E_LOG="$(mktemp)"
trap 'rm -f "$E2E_LOG"' EXIT
./scripts/test_backend.sh tests/test_e2e_flow.py -q -rs | tee "$E2E_LOG"
if grep -Eq '[0-9]+ skipped' "$E2E_LOG"; then
    echo "error: E2E acceptance tests were skipped; all E2E checks must run (ffmpeg/ffprobe and test database required)" >&2
    exit 1
fi

echo "==> All checks passed"
