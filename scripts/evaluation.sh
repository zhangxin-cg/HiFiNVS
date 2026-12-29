#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
echo '[run-start] DL3DV evaluation'
exec python -u -m scripts.evaluation.cli "$@"
