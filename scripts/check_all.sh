#!/usr/bin/env bash
# Offline verification runner for the Google Drive DAM project.
# Runs the full backend suite, frontend Vitest/typecheck/build, then the
# end-to-end acceptance flow. Uses only the test database and offline fakes;
# no external network, credentials, model downloads or GPU are required.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Keep any accidental model runtime strictly offline.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "==> Backend test suite (./scripts/test_backend.sh -q)"
./scripts/test_backend.sh -q

echo "==> Frontend tests, typecheck and build"
(
    cd frontend
    npm test -- --run
    npx tsc --noEmit
    npm run build
)

echo "==> Backend end-to-end acceptance flow (tests/test_e2e_flow.py)"
./scripts/test_backend.sh tests/test_e2e_flow.py -q

echo "==> All checks passed"
