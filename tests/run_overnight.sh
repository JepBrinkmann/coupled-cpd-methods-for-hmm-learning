#!/usr/bin/env bash
# Overnight batch: large-run recipes from tests/sweeps/*.py
#
# Target wall time: ~10–14 h full run with defaults (RUNS=20, m=250k).
# Split across two sessions with --phase 1 / --phase 2 (~half each).
#
# Usage (from repo root)::
#
#   bash tests/run_overnight.sh --list
#   bash tests/run_overnight.sh --phase 1          # first half (~today)
#   bash tests/run_overnight.sh --phase 2          # second half (~tomorrow)
#   bash tests/run_overnight.sh --only noise,states
#   bash tests/run_overnight.sh                   # everything
#   nohup bash tests/run_overnight.sh --phase 1 >> tests/output/overnight/nohup.log 2>&1 &
#
# Environment overrides (also accepted as flags where noted):
#   PHASE=1|2            same as --phase
#   ONLY=a,b,c           same as --only (job ids; see --list)
#   RUNS=20              trials per sweep point (extend later with --resume)
#   M=1000000            fixed sample size (not swept)
#   MAX_ITER=1000        CP max iterations
#   EPSILON=0.1          Dirichlet prior strength
#   EMISSION_SPREAD=2.0  fixed spread (omit on spread-axis sweeps)
#   PYTHON=...           interpreter (default: .venv/bin/python)
#   SKIP_CHANNELS=1      skip channels even if selected
#   SKIP_SAMPLES=1       skip samples even if selected
#   SKIP_ALPHA_LAMBDA=1  skip α×λ heatmap even if selected
#   SKIP_NOISE=1         skip noise even if selected
#   INCLUDE_BW=1         also fit BW_multistream on every trial (default on)
#   BW_MAX_ITER=100      EM iters for BW
#   BW_MAX_SAMPLES=500000  cap BW sequence length (full m is very slow)
#
# Every 1-D step passes --resume so a crash (or a later --runs bump) can
# continue from tests/output/sweeps/*.json.  Default batch: m=1e6, 10 runs,
# 20 grid points.  Re-run with RUNS=20 --resume to append another 10 trials.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  cat <<'EOF'
Usage: bash tests/run_overnight.sh [options]

Options:
  --phase 1|2     Run only that half of the batch (see --list).
  --only IDS      Comma-separated job ids (e.g. noise,states,samples).
  --list          Print jobs, phases, and exit.
  -h, --help      Show this help.

Env: PHASE, ONLY, RUNS, M, MAX_ITER, EPSILON, EMISSION_SPREAD, PYTHON,
     SKIP_CHANNELS, SKIP_SAMPLES, SKIP_ALPHA_LAMBDA, SKIP_NOISE,
     INCLUDE_BW, BW_MAX_ITER, BW_MAX_SAMPLES.

Examples:
  bash tests/run_overnight.sh --phase 1
  bash tests/run_overnight.sh --phase 2
  ONLY=noise,emission_spread bash tests/run_overnight.sh
EOF
}

PHASE="${PHASE:-}"
ONLY="${ONLY:-}"
LIST_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase)
      [[ $# -ge 2 ]] || { echo "error: --phase needs 1 or 2" >&2; exit 1; }
      PHASE="$2"
      shift 2
      ;;
    --only)
      [[ $# -ge 2 ]] || { echo "error: --only needs a comma-separated list" >&2; exit 1; }
      ONLY="$2"
      shift 2
      ;;
    --list)
      LIST_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -n "$PHASE" && "$PHASE" != "1" && "$PHASE" != "2" ]]; then
  echo "error: --phase / PHASE must be 1 or 2 (got '$PHASE')" >&2
  exit 1
fi

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

RUNS="${RUNS:-20}"
M="${M:-1000000}"
MAX_ITER="${MAX_ITER:-1000}"
EPSILON="${EPSILON:-0.1}"
EMISSION_SPREAD="${EMISSION_SPREAD:-2.0}"
# BW multistream baseline: on by default for overnight comparisons.
INCLUDE_BW="${INCLUDE_BW:-1}"
BW_MAX_ITER="${BW_MAX_ITER:-100}"
BW_MAX_SAMPLES="${BW_MAX_SAMPLES:-500000}"

BW_ARGS=()
if [[ "$INCLUDE_BW" == "1" ]]; then
  BW_ARGS=(--include-bw --bw-max-iter "$BW_MAX_ITER")
  if [[ -n "$BW_MAX_SAMPLES" && "$BW_MAX_SAMPLES" != "0" ]]; then
    BW_ARGS+=(--bw-max-samples "$BW_MAX_SAMPLES")
  fi
fi

# Job registry: id|phase|description
# Phase 1 ≈ lighter/medium axis sweeps; phase 2 ≈ heavy + multi-curve jobs.
JOBS=(
  "states|1|K = 2..9"
  "emissions|1|D log-ish grid 10..150"
  "epsilon|1|ε log grid"
  "emission_spread|1|spread 0.5..2.5"
  "noise|1|σ_n²/σ_sig² ∈ [0,5]"
  "lambda_T|1|PINV_BCD λ_T grid"
  "samples|2|m log grid to 1e7"
  "channels|2|N log grid to 200"
  "hard_variants|2|BCD variants vs spread"
  "spread_lambda|2|PINV_BCD λ_T curves vs spread"
  "spread_lambda_structured|2|Structured_BCD λ_T curves vs spread"
  "alpha_lambda_structured|2|Structured α×λ heatmap"
)

job_field() {
  local entry="$1" field="$2"
  case "$field" in
    id)   echo "${entry%%|*}" ;;
    phase)
      local rest="${entry#*|}"
      echo "${rest%%|*}"
      ;;
    desc) echo "${entry##*|}" ;;
  esac
}

only_matches() {
  local id="$1"
  [[ -z "$ONLY" ]] && return 0
  local IFS=','
  local tok
  for tok in $ONLY; do
    tok="${tok// /}"
    [[ -z "$tok" ]] && continue
    if [[ "$tok" == "$id" ]]; then
      return 0
    fi
  done
  return 1
}

should_run() {
  local id="$1" phase="$2"

  only_matches "$id" || return 1

  if [[ -n "$PHASE" && "$PHASE" != "$phase" ]]; then
    return 1
  fi

  case "$id" in
    channels)
      [[ "${SKIP_CHANNELS:-0}" == "1" ]] && return 1
      ;;
    samples)
      [[ "${SKIP_SAMPLES:-0}" == "1" ]] && return 1
      ;;
    noise)
      [[ "${SKIP_NOISE:-0}" == "1" ]] && return 1
      ;;
    alpha_lambda_structured)
      [[ "${SKIP_ALPHA_LAMBDA:-0}" == "1" ]] && return 1
      ;;
  esac
  return 0
}

if [[ "$LIST_ONLY" == "1" ]]; then
  echo "Overnight jobs (id  phase  description)"
  echo "----------------------------------------"
  local_entry=""
  for local_entry in "${JOBS[@]}"; do
    id="$(job_field "$local_entry" id)"
    ph="$(job_field "$local_entry" phase)"
    desc="$(job_field "$local_entry" desc)"
    mark=" "
    if should_run "$id" "$ph"; then
      mark="*"
    fi
    printf "  %s %-28s  phase=%s  %s\n" "$mark" "$id" "$ph" "$desc"
  done
  echo ""
  echo "* = would run with current PHASE/ONLY/SKIP_* filters"
  echo "PHASE=${PHASE:-all}  ONLY=${ONLY:-all}"
  exit 0
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="$ROOT/tests/output/overnight"
PHASE_TAG=""
[[ -n "$PHASE" ]] && PHASE_TAG="_phase${PHASE}"
[[ -n "$ONLY" ]] && PHASE_TAG="${PHASE_TAG}_only"
LOG="$OUT_DIR/run_${STAMP}${PHASE_TAG}.log"
mkdir -p "$OUT_DIR" "$ROOT/tests/output/sweeps"

export PYTHONUNBUFFERED=1
# Cap BLAS/OpenMP threads — 16-way OpenBLAS temporary buffers were OOM-killing
# the machine (~13GB RSS) and taking Cursor down with them.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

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

maybe_step() {
  local id="$1"
  local phase="$2"
  local title="$3"
  shift 3
  if should_run "$id" "$phase"; then
    step "$title" "$@"
  else
    echo "[skip] $id (filtered out by PHASE/ONLY/SKIP_*)"
  fi
}

# Redirect after --list handling so --list stays clean on the terminal.
exec > >(tee -a "$LOG") 2>&1

echo "Overnight run started: $(date)"
echo "Repo: $ROOT"
echo "Python: $PYTHON"
echo "Log:  $LOG"
echo "PHASE=${PHASE:-all}  ONLY=${ONLY:-all}"
echo "RUNS=$RUNS  M=$M  MAX_ITER=$MAX_ITER  EPSILON=$EPSILON  EMISSION_SPREAD=$EMISSION_SPREAD"
echo "INCLUDE_BW=$INCLUDE_BW  BW_MAX_ITER=$BW_MAX_ITER  BW_MAX_SAMPLES=$BW_MAX_SAMPLES"
echo "Est. full batch: ~12–18 h at m=1e6 / 10 runs; one phase: ~6–9 h (+BW overhead)"

# --- Phase 1: standard axis sweeps ------------------------------------------

maybe_step states 1 "sweep_states" \
  "$PYTHON" -m tests.sweeps.sweep_states \
    --K-values 2 3 4 5 6 7 8 9 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step emissions 1 "sweep_emissions" \
  "$PYTHON" -m tests.sweeps.sweep_emissions \
    --D-min 10 --D-max 150 --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step epsilon 1 "sweep_epsilon" \
  "$PYTHON" -m tests.sweeps.sweep_epsilon \
    --epsilon-min 1e-5 --epsilon-max 1.0 --num-points 20 --runs "$RUNS" --m "$M" \
    --emission-spread "$EMISSION_SPREAD" --max-iter "$MAX_ITER" --resume --no-progress \
    "${BW_ARGS[@]}"

maybe_step emission_spread 1 "sweep_emission_spread" \
  "$PYTHON" -m tests.sweeps.sweep_emission_spread \
    --spread-min 0.5 --spread-max 2.5 --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step noise 1 "sweep_noise" \
  "$PYTHON" -m tests.sweeps.sweep_noise \
    --var-ratio-min 0 --var-ratio-max 5 --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step lambda_T 1 "sweep_lambda_T" \
  "$PYTHON" -m tests.sweeps.sweep_lambda_T \
    --lambda-min 1e-4 --lambda-max 1.0 --num-points 20 --runs "$RUNS" \
    --emission-spread "$EMISSION_SPREAD" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

# --- Phase 2: heavy + multi-curve / 2-D -------------------------------------

maybe_step samples 2 "sweep_samples (m up to 1e7)" \
  "$PYTHON" -m tests.sweeps.sweep_samples \
    --m-min 10000 --m-max 10000000 --num-points 20 --runs "$RUNS" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step channels 2 "sweep_channels (N up to 200)" \
  "$PYTHON" -m tests.sweeps.sweep_channels \
    --N-min 2 --N-max 200 --num-points 20 --scale log --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step hard_variants 2 "sweep_hard_variants" \
  "$PYTHON" -m tests.sweeps.sweep_hard_variants \
    --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs "$RUNS" \
    --m "$M" --epsilon "$EPSILON" --max-iter "$MAX_ITER" --lambda-T 0.1 \
    --resume --no-progress "${BW_ARGS[@]}"

maybe_step spread_lambda 2 "sweep_spread_lambda (PINV_BCD λ_T curves)" \
  "$PYTHON" -m tests.sweeps.sweep_spread_lambda \
    --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step spread_lambda_structured 2 \
  "sweep_spread_lambda_structured (Structured_BCD λ_T curves)" \
  "$PYTHON" -m tests.sweeps.sweep_spread_lambda_structured \
    --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

# α×λ heatmap is Structured-only (no --include-bw CLI).
maybe_step alpha_lambda_structured 2 "sweep_alpha_lambda_structured (α×λ heatmap)" \
  "$PYTHON" -m tests.sweeps.sweep_alpha_lambda_structured \
    --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER" --no-progress

echo ""
echo "================================================================"
echo "Overnight run finished: $(date)"
echo "Log: $LOG"
echo "Figures / JSON: tests/output/sweeps/"
echo "================================================================"
