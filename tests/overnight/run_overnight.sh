#!/usr/bin/env bash
# Overnight batch: promising-panel axis sweeps (tests/sweeps/*.py)
#
# Panel (default): Uncoupled, 1a, 1b, 1h, 2b, 2h, 3b, 3h + optional BW.
# Set: export THESIS_CP_METHODS=Uncoupled,1a,1b,1h,2b,2h,3b,3h
#
# Usage (from repo root)::
#
#   bash tests/overnight/run_overnight.sh --list
#   bash tests/overnight/run_overnight.sh --phase 1
#   bash tests/overnight/run_overnight.sh --only states,emission_spread
#   nohup bash tests/overnight/run_overnight.sh --phase 1 >> tests/output/data/overnight/weekend.log 2>&1 &
#
# Environment overrides:
#   THESIS_CP_METHODS   method panel (see above)
#   RUNS=20             trials per grid point (CP methods; resume to add more)
#   M=1000000           default sample size (not swept on samples axis)
#   INCLUDE_BW=1        fit BW_multistream (default on)
#   BW_RUNS=3           only first N trials per point run BW (resume to extend)
#   BW_MAX_SAMPLES=500000
#   BW_MAX_TRIAL_SEC=300  skip BW for m >= threshold once a BW trial exceeds this
#   SKIP_LEGACY_BCD=1   skip experimental BCD λ sweeps (default 1)
#   SKIP_SCALED=1       skip *_scaled companion sweeps (default 0)
#
# Every step uses --resume; stop anytime and restart later.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

usage() {
  cat <<'EOF'
Usage: bash tests/overnight/run_overnight.sh [options]

Options:
  --phase 1|2     Run only that half of the batch (see --list).
  --only IDS      Comma-separated job ids.
  --list          Print jobs and exit.
  -h, --help      Show this help.

Env: THESIS_CP_METHODS, RUNS, M, INCLUDE_BW, BW_RUNS, BW_MAX_SAMPLES,
     BW_MAX_TRIAL_SEC, SKIP_SCALED, SKIP_LEGACY_BCD, SKIP_* (see script header).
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

# --- Promising panel (competitive overnight / taxonomy v2) ----------------
export THESIS_CP_METHODS="${THESIS_CP_METHODS:-Uncoupled,1a,1b,1h,2b,2d,3b,3h,4b,4h}"

RUNS="${RUNS:-20}"
M="${M:-1000000}"
MAX_ITER="${MAX_ITER:-1000}"
EPSILON="${EPSILON:-0.1}"
EMISSION_SPREAD="${EMISSION_SPREAD:-2.0}"

INCLUDE_BW="${INCLUDE_BW:-1}"
BW_MAX_ITER="${BW_MAX_ITER:-100}"
BW_MAX_SAMPLES="${BW_MAX_SAMPLES:-500000}"
BW_RUNS="${BW_RUNS:-3}"
BW_MAX_TRIAL_SEC="${BW_MAX_TRIAL_SEC:-300}"
SKIP_SCALED="${SKIP_SCALED:-0}"
SKIP_LEGACY_BCD="${SKIP_LEGACY_BCD:-1}"

BW_ARGS=()
if [[ "$INCLUDE_BW" == "1" ]]; then
  BW_ARGS=(--include-bw --bw-max-iter "$BW_MAX_ITER" --bw-runs "$BW_RUNS")
  if [[ -n "$BW_MAX_SAMPLES" && "$BW_MAX_SAMPLES" != "0" ]]; then
    BW_ARGS+=(--bw-max-samples "$BW_MAX_SAMPLES")
  fi
  if [[ -n "$BW_MAX_TRIAL_SEC" && "$BW_MAX_TRIAL_SEC" != "0" ]]; then
    BW_ARGS+=(--bw-max-trial-sec "$BW_MAX_TRIAL_SEC")
  fi
fi

# Job registry: id|phase|description
# Order = run order. Finish incomplete states (+ scaled) after other fixed-budget axes.
JOBS=(
  "emissions|1|D=10..150 isolated (m fixed — sparse JPT at high D)"
  "epsilon|1|ε log grid"
  "emission_spread|1|spread 0.5..2.5"
  "noise|1|SNR log [0.5,4096] + clean σ_n=0 (NSR≤2)"
  "lambda_T|1|legacy PINV_BCD λ_T (SKIP_LEGACY_BCD)"
  "samples|2|m log grid to 1e7"
  "channels|2|N log grid to 200"
  "hard_variants|2|legacy BCD variants (SKIP_LEGACY_BCD)"
  "spread_lambda|2|legacy PINV λ curves (SKIP_LEGACY_BCD)"
  "spread_lambda_structured|2|legacy Structured λ (SKIP_LEGACY_BCD)"
  "alpha_lambda_structured|2|Structured α×λ heatmap (SKIP_LEGACY_BCD)"
  "noise_scaled|1|SNR log grid with m∝(1+1/SNR) — late"
  "states|1|K=2..9 isolated (resume: finish K=9 / BW) — late"
  "states_scaled|1|K=2..9 with D≥5K and m scaled — last"
  "emissions_scaled|1|D=10..150 with m∝D³ — last"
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
    noise|noise_scaled)
      [[ "${SKIP_NOISE:-0}" == "1" ]] && return 1
      ;;
    states_scaled|emissions_scaled|noise_scaled)
      [[ "$SKIP_SCALED" == "1" ]] && return 1
      ;;
    lambda_T|hard_variants|spread_lambda|spread_lambda_structured|alpha_lambda_structured)
      [[ "$SKIP_LEGACY_BCD" == "1" ]] && return 1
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
  echo "* = would run with current filters"
  echo "THESIS_CP_METHODS=$THESIS_CP_METHODS"
  echo "PHASE=${PHASE:-all}  ONLY=${ONLY:-all}  SKIP_SCALED=$SKIP_SCALED  SKIP_LEGACY_BCD=$SKIP_LEGACY_BCD"
  exit 0
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="$ROOT/tests/output/data/overnight"
PHASE_TAG=""
[[ -n "$PHASE" ]] && PHASE_TAG="_phase${PHASE}"
[[ -n "$ONLY" ]] && PHASE_TAG="${PHASE_TAG}_only"
LOG="$OUT_DIR/run_${STAMP}${PHASE_TAG}.log"
mkdir -p "$OUT_DIR" \
  "$ROOT/tests/output/data/sweeps" \
  "$ROOT/tests/output/plots/sweeps" \
  "$ROOT/tests/output/data/jpt_cache"

export PYTHONUNBUFFERED=1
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
  if ! should_run "$id" "$phase"; then
    echo "[skip] $id (filtered)"
    return 0
  fi
  step "$title" "$@"
}

exec > >(tee -a "$LOG") 2>&1

echo "Overnight run started: $(date)"
echo "Repo: $ROOT"
echo "Python: $PYTHON"
echo "Log:  $LOG"
echo "THESIS_CP_METHODS=$THESIS_CP_METHODS"
echo "RUNS=$RUNS  M=$M  MAX_ITER=$MAX_ITER  EPSILON=$EPSILON  EMISSION_SPREAD=$EMISSION_SPREAD"
echo "INCLUDE_BW=$INCLUDE_BW  BW_RUNS=$BW_RUNS  BW_MAX_SAMPLES=$BW_MAX_SAMPLES  BW_MAX_TRIAL_SEC=$BW_MAX_TRIAL_SEC"
echo "SKIP_SCALED=$SKIP_SCALED  SKIP_LEGACY_BCD=$SKIP_LEGACY_BCD"
echo "PHASE=${PHASE:-all}  ONLY=${ONLY:-all}"

# --- Phase 1 (states deferred: already mostly done; finish K=9 late) --------

maybe_step emissions 1 "sweep_emissions (isolated)" \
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

maybe_step noise 1 "sweep_noise (SNR, log, +clean)" \
  "$PYTHON" -m tests.sweeps.sweep_noise \
    --snr-min 0.5 --snr-max 4096 --num-points 20 --scale log --include-clean \
    --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step lambda_T 1 "sweep_lambda_T (legacy BCD)" \
  "$PYTHON" -m tests.sweeps.sweep_lambda_T \
    --lambda-min 1e-4 --lambda-max 1.0 --num-points 20 --runs "$RUNS" \
    --emission-spread "$EMISSION_SPREAD" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

# --- Phase 2 ----------------------------------------------------------------

maybe_step samples 2 "sweep_samples (m up to 1e7)" \
  "$PYTHON" -m tests.sweeps.sweep_samples \
    --m-min 10000 --m-max 10000000 --num-points 20 --runs "$RUNS" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

# Truncated at N=97 (was log grid to 200). N=123/157/200 dropped — too slow
# at m=1e6; resume JSON must match this exact --N-values list.
maybe_step channels 2 "sweep_channels (N up to 97)" \
  "$PYTHON" -m tests.sweeps.sweep_channels \
    --N-values 2 3 4 5 7 9 11 14 18 23 29 37 47 60 76 97 \
    --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step hard_variants 2 "sweep_hard_variants (legacy)" \
  "$PYTHON" -m tests.sweeps.sweep_hard_variants \
    --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs "$RUNS" \
    --m "$M" --epsilon "$EPSILON" --max-iter "$MAX_ITER" --lambda-T 0.1 \
    --resume --no-progress "${BW_ARGS[@]}"

maybe_step spread_lambda 2 "sweep_spread_lambda (legacy)" \
  "$PYTHON" -m tests.sweeps.sweep_spread_lambda \
    --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step spread_lambda_structured 2 \
  "sweep_spread_lambda_structured (legacy)" \
  "$PYTHON" -m tests.sweeps.sweep_spread_lambda_structured \
    --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step alpha_lambda_structured 2 "sweep_alpha_lambda_structured" \
  "$PYTHON" -m tests.sweeps.sweep_alpha_lambda_structured \
    --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER" --no-progress

# --- Late: scaled + finish states (K=9 gaps / BW resume) --------------------

maybe_step noise_scaled 1 "sweep_noise (SNR scaled m, +clean)" \
  "$PYTHON" -m tests.sweeps.sweep_noise \
    --snr-min 0.5 --snr-max 4096 --num-points 20 --scale log --include-clean \
    --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --companion-scaling scaled \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step states 1 "sweep_states (isolated; resume)" \
  "$PYTHON" -m tests.sweeps.sweep_states \
    --K-values 2 3 4 5 6 7 8 9 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step states_scaled 1 "sweep_states (scaled D,m companions)" \
  "$PYTHON" -m tests.sweeps.sweep_states \
    --K-values 2 3 4 5 6 7 8 9 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --companion-scaling scaled \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

maybe_step emissions_scaled 1 "sweep_emissions (scaled m∝D³)" \
  "$PYTHON" -m tests.sweeps.sweep_emissions \
    --D-min 10 --D-max 150 --num-points 20 --runs "$RUNS" --m "$M" \
    --epsilon "$EPSILON" --emission-spread "$EMISSION_SPREAD" \
    --companion-scaling scaled \
    --max-iter "$MAX_ITER" --resume --no-progress "${BW_ARGS[@]}"

echo ""
echo "================================================================"
echo "Overnight run finished: $(date)"
echo "Log: $LOG"
echo "JSON / fits: tests/output/data/sweeps/   figures: tests/output/plots/sweeps/"
echo "================================================================"
