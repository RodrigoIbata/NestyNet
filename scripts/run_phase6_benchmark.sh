#!/usr/bin/env bash
# Legacy wrapper — prefer: ./scripts/run_lm_benchmark.sh fit_simple "$@"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${ROOT}/scripts/run_lm_benchmark.sh" fit_simple "$@"
