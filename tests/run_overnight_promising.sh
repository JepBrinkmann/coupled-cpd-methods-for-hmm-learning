#!/usr/bin/env bash
# Overnight plan (promising methods, no BW):
#   1) sweeps not done yet  → channels, samples
#   2) defining axes        → noise (fresh promising panel), emission_spread finish
#   3) combo hard screen    → which fit×coupling wins under hard regimes
#
# Usage (from repo root):
#   nohup bash tests/run_overnight_promising.sh >> tests/output/overnight/promising_plan.log 2>&1 &
#   tail -F tests/output/overnight/promising_plan.log

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

export PYTHONUNBUFFERED=1
export THESIS_CP_METHODS=promising
export INCLUDE_BW=0
export RUNS="${RUNS:-20}"
export M="${M:-1000000}"
export MAX_ITER="${MAX_ITER:-1000}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

mkdir -p tests/output/overnight tests/output/sweeps
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tests/output/overnight/promising_plan_${STAMP}.log"
# Also keep a stable symlink-style latest path via tee target below.

exec > >(tee -a "tests/output/overnight/promising_plan.log" | tee -a "$LOG") 2>&1

echo "================================================================"
echo "Promising overnight started: $(date)"
echo "Python: $PYTHON"
echo "THESIS_CP_METHODS=$THESIS_CP_METHODS  INCLUDE_BW=$INCLUDE_BW"
echo "RUNS=$RUNS  M=$M  MAX_ITER=$MAX_ITER"
echo "Log: $LOG"
echo "================================================================"

step() {
  local name="$1"; shift
  echo ""
  echo "================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] START: $name"
  echo "================================================================"
  "$@"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE:  $name"
}

# --- 1) Not done yet --------------------------------------------------------
step "sweep_channels (never run)" \
  "$PYTHON" -m tests.sweeps.sweep_channels \
    --N-min 2 --N-max 200 --num-points 20 --scale log --runs "$RUNS" --m "$M" \
    --epsilon 0.1 --emission-spread 2.0 --max-iter "$MAX_ITER" --resume --no-progress

step "sweep_samples (was only 5 points / 10 trials)" \
  "$PYTHON" -m tests.sweeps.sweep_samples \
    --m-min 10000 --m-max 10000000 --num-points 20 --runs "$RUNS" \
    --epsilon 0.1 --emission-spread 2.0 --max-iter "$MAX_ITER" --resume --no-progress

# --- 2) Defining axes (promising panel) -------------------------------------
# Fresh JSON so we don't mix with old PINV-containing noise panel.
step "sweep_noise (promising methods, defining)" \
  "$PYTHON" -m tests.sweeps.sweep_noise \
    --var-ratio-min 0 --var-ratio-max 5 --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon 0.1 --max-iter "$MAX_ITER" --resume --no-progress \
    --results-json tests/output/sweeps/sweep_noise_promising.json

step "sweep_emission_spread (finish / extend promising panel)" \
  "$PYTHON" -m tests.sweeps.sweep_emission_spread \
    --spread-min 0.5 --spread-max 2.5 --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon 0.1 --max-iter "$MAX_ITER" --resume --no-progress

# --- 3) Combo hard screen (which fit×coupling wins) -------------------------
step "sweep_combo_hard (11 promising combos × spread/noise/K)" \
  "$PYTHON" -m tests.sweeps.sweep_combo_hard --runs 5 --m "$M" --max-iter "$MAX_ITER"

echo ""
echo "================================================================"
echo "Promising overnight finished: $(date)"
echo "Combo results: tests/output/sweeps/sweep_combo_hard.json"
echo "================================================================"
