#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONNOUSERSITE=1
if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${ROOT}:${PYTHONPATH}"
else
  export PYTHONPATH="${ROOT}"
fi

TARGET="${1:-fit_simple}"
if [[ "$#" -gt 0 ]]; then
  shift
fi

case "${TARGET}" in
  fit_simple)
    SCRIPT="${ROOT}/examples/fitting/benchmark_fit_simple.py"
    ;;
  fit_ras)
    SCRIPT="${ROOT}/examples/fitting/benchmark_fit_ras.py"
    ;;
  *)
    echo "Unknown benchmark target: ${TARGET}" >&2
    echo "Valid targets: fit_simple, fit_ras" >&2
    exit 2
    ;;
esac

exec python "${SCRIPT}" "$@"
