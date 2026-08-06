#!/bin/bash
# Run the noisy canonical-prior benchmark across AI Feynman datasets in parallel.
#
# This mirrors the xargs-based fan-out used by ../NestyNet_SR/scripts/run_allstages_all.sh,
# but keeps each dataset in its own worker output directory and merges the results at the end.
#
# Optional env vars:
#   JOBS=8                    Number of parallel workers (default: 8)
#   START_ID=0                First pb id (default: 0)
#   END_ID=119                Last pb id (default: 119)
#   SKIP_IDS="101 111"        IDs to skip (also accepts pb101,pb111)
#   OUTPUT_DIR=...            Final merged output directory
#   OUTPUT_STEM=...           Output stem shared by workers and merger
#   PYTHON_BIN=python         Python executable to use

set -euo pipefail

cd "$(dirname "$0")/../.."

JOBS="${JOBS:-8}"
START_ID="${START_ID:-0}"
END_ID="${END_ID:-119}"
SKIP_IDS="${SKIP_IDS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-examples/canonical_prior_errors/results_0.01}"
OUTPUT_STEM="${OUTPUT_STEM:-aifeynman_canonical_prior_errors_benchmark}"
WORKER_ROOT="${OUTPUT_DIR}/workers"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$WORKER_ROOT"

seq -f "pb%03g" "$START_ID" "$END_ID" \
  | awk -v skip_ids="$SKIP_IDS" '
BEGIN {
  n = split(skip_ids, raw, /[ ,]+/)
  for (i = 1; i <= n; i++) {
    if (raw[i] == "") continue
    if (raw[i] ~ /^pb[0-9][0-9][0-9]$/) {
      skip[raw[i]] = 1
    } else if (raw[i] ~ /^[0-9]+$/) {
      skip[sprintf("pb%03d", raw[i])] = 1
    }
  }
}
!($0 in skip) { print }
' \
  | xargs -P "$JOBS" -I {} \
    "$PYTHON_BIN" examples/canonical_prior_errors/benchmark_aifeynman.py \
      --datasets {} \
      --output-dir "${WORKER_ROOT}/{}" \
      --output-stem "$OUTPUT_STEM" \
      "$@"

"$PYTHON_BIN" examples/canonical_prior_errors/merge_benchmark_results.py \
  --input-root "$WORKER_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --output-stem "$OUTPUT_STEM"
