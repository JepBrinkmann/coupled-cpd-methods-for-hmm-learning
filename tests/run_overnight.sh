#!/usr/bin/env bash
# Overnight batch: large-run recipes from tests/sweeps/*.py and tests/analysis/*.py
#
# Target wall time: ~9–12 h with sweep defaults (RUNS=20, m=250k).
#
# Usage (from repo root):
#   bash tests/run_overnight.sh
#   nohup bash tests/run_overnight.sh >> tests/output/overnight/nohup.log 2>&1 &
#
# Environment overrides (match sweep script defaults unless noted):
#   RUNS=20              trials per sweep point
#   M=250000             fixed sample size (not swept)
#   MAX_ITER=1000        CP max iterations
#   EPSILON=0.1          Dirichlet prior strength (not swept on epsilon sweep)
#   EMISSION_SPREAD=2.0  fixed spread (omit on spread-axis sweeps)
#   SKIP_CHANNELS=1      skip sweep_channels (heaviest: N up to 200)
#   SKIP_SAMPLES=1       skip sweep_samples (heavy at m=1e7)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUNS="${RUNS:-20}"
M="${M:-250000}"
MAX_ITER="${MAX_ITER:-1000}"
EPSILON="${EPSILON:-0.1}"
EMISSION_SPREAD="${EMISSION_SPREAD:-2.0}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="$ROOT/tests/output/overnight"
LOG="$OUT_DIR/run_${STAMP}.log"
mkdir -p "$OUT_DIR"

export PYTHONUNBUFFERED=1

step() {
  local name="$1"
  shift
  echo ""
  echo "================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] START: $name"
  echo "================================================================"
  "$@"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE:  $name"
}

exec > >(tee -a "$LOG") 2>&1

echo "Overnight run started: $(date)"
echo "Repo: $ROOT"
echo "Log:  $LOG"
echo "RUNS=$RUNS  M=$M  MAX_ITER=$MAX_ITER  EPSILON=$EPSILON  EMISSION_SPREAD=$EMISSION_SPREAD"
echo "Est. total: ~8–12 h with defaults (RUNS=20, m=250k)"

# --- Standard CP sweeps ------------------------------------------------------
# Spread-axis sweeps omit fixed --emission-spread; others use EMISSION_SPREAD.

step "sweep_states" \
  python -m tests.sweeps.sweep_states \
    --K-values 2 3 4 5 6 7 8 9 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER"

step "sweep_emissions" \
  python -m tests.sweeps.sweep_emissions \
    --D-min 10 --D-max 150 --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER"

step "sweep_epsilon" \
  python -m tests.sweeps.sweep_epsilon \
    --epsilon-min 1e-5 --epsilon-max 1.0 --num-points 20 --runs "$RUNS" --m "$M" \
    --emission-spread "$EMISSION_SPREAD" --max-iter "$MAX_ITER"

step "sweep_emission_spread" \
  python -m tests.sweeps.sweep_emission_spread \
    --spread-min 0.5 --spread-max 2.5 --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER"

step "sweep_lambda_T" \
  python -m tests.sweeps.sweep_lambda_T \
    --lambda-min 1e-4 --lambda-max 1.0 --num-points 20 --runs "$RUNS" \
    --emission-spread "$EMISSION_SPREAD" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER"

# --- Heavier sweeps (save for later in the batch) ----------------------------

if [[ "${SKIP_SAMPLES:-0}" != "1" ]]; then
  step "sweep_samples (m up to 1e7)" \
    python -m tests.sweeps.sweep_samples \
      --m-min 10000 --m-max 10000000 --num-points 20 --runs "$RUNS" \
      --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
      --max-iter "$MAX_ITER"
fi

if [[ "${SKIP_CHANNELS:-0}" != "1" ]]; then
  step "sweep_channels (N up to 200)" \
    python -m tests.sweeps.sweep_channels \
      --N-min 2 --N-max 200 --num-points 20 --scale log --runs "$RUNS" --m "$M" \
      --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
      --max-iter "$MAX_ITER"
fi

# --- Pseudoinverse block-coordinate variant sweeps (cold start; spread on x-axis) ---

step "sweep_hard_variants" \
  python -m tests.sweeps.sweep_hard_variants \
    --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs "$RUNS" \
    --m "$M" --epsilon "$EPSILON" --max-iter "$MAX_ITER" --lambda-T 0.1

step "sweep_spread_lambda (9 curves per trial)" \
  python -m tests.sweeps.sweep_spread_lambda \
    --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER"

echo ""
echo "================================================================"
echo "Overnight run finished: $(date)"
echo "Log: $LOG"
echo "Figures: tests/output/sweeps/"
echo "================================================================"
