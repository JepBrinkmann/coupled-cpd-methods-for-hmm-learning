#!/usr/bin/env bash
# Promising-panel overnight (axis sweeps + optional combo hard screen).
#
# Usage:
#   nohup bash tests/overnight/run_overnight_promising.sh >> tests/output/data/overnight/promising_plan.log 2>&1 &
#   tail -F tests/output/data/overnight/promising_plan.log

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export PYTHONUNBUFFERED=1
export THESIS_CP_METHODS="${THESIS_CP_METHODS:-Uncoupled,1a,1b,1h,2b,2h,3b,3h}"
export INCLUDE_BW="${INCLUDE_BW:-1}"
export BW_RUNS="${BW_RUNS:-3}"
export BW_MAX_TRIAL_SEC="${BW_MAX_TRIAL_SEC:-300}"
export BW_MAX_SAMPLES="${BW_MAX_SAMPLES:-500000}"
export RUNS="${RUNS:-20}"
export M="${M:-1000000}"
export MAX_ITER="${MAX_ITER:-1000}"
export SKIP_LEGACY_BCD=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

exec bash tests/overnight/run_overnight.sh --phase "${PHASE:-1}" "$@"
