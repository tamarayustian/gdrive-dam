#!/usr/bin/env bash
# Run only the offline end-to-end acceptance flow against the test database.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "==> Backend end-to-end acceptance flow (tests/test_e2e_flow.py)"
./scripts/test_backend.sh tests/test_e2e_flow.py -q
