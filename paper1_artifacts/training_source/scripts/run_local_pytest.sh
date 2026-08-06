#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONNOUSERSITE=1
if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${ROOT}:${PYTHONPATH}"
else
  export PYTHONPATH="${ROOT}"
fi

exec pytest "$@"
