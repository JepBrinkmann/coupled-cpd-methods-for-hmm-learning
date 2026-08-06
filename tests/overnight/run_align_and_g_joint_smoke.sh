#!/usr/bin/env bash
# Align-reference smoke (fit 1 × all couplings × {prev_T, medoid, first})
# plus heatmap smoke for coupling g and joint fit.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
OUT="$ROOT/tests/output/data/analysis"
mkdir -p "$OUT" "$ROOT/tests/output/plots/analysis"

RUNS="${RUNS:-5}"
M="${M:-1000000}"
MAX_ITER="${MAX_ITER:-1000}"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"

echo "=== Align-reference comparison (cpd_als × all couplings) ==="
for REF in prev_T medoid first; do
  echo "--- align_reference=$REF ---"
  "$PYTHON" tests/smoke/smoke_coupled_combos.py \
    --fits cpd_als \
    --runs "$RUNS" \
    --m "$M" \
    --max-iter "$MAX_ITER" \
    --align-reference "$REF" \
    --output "$OUT/align_ref_${REF}_fit1.txt"
done

echo ""
echo "=== Side-by-side align summary ==="
"$PYTHON" - <<'PY'
from pathlib import Path
import re
out = Path("tests/output/data/analysis")
row_re = re.compile(
    r"^(?P<fit>\w+)\+(?P<coup>\w+)\s+"
    r"(?P<em>[0-9.]+)\s*±\s*(?P<es>[0-9.]+)\s+"
    r"(?P<tm>[0-9.]+)\s*±\s*(?P<ts>[0-9.]+)",
    re.M,
)
refs = ["prev_T", "medoid", "first"]
data = {}
for ref in refs:
    text = (out / f"align_ref_{ref}_fit1.txt").read_text(encoding="utf-8")
    for m in row_re.finditer(text):
        data[(m["coup"], ref)] = (
            float(m["em"]), float(m["es"]), float(m["tm"]), float(m["ts"])
        )
coups = sorted({c for c, _ in data})
header = f"{'coupling':20s}" + "".join(
    f"  {ref + ' C':>14s}  {ref + ' t':>10s}" for ref in refs
)
lines = ["=" * len(header), header, "-" * len(header)]
for c in coups:
    row = f"{c:20s}"
    for ref in refs:
        em, es, tm, ts = data[(c, ref)]
        row += f"  {em:6.4f}±{es:<5.3f}  {tm:6.2f}±{ts:<4.2f}"
    lines.append(row)
lines.append("-" * len(header))
summary = "\n".join(lines)
print(summary)
(out / "align_ref_compare_fit1.txt").write_text(summary + "\n", encoding="utf-8")
print(f"\nWrote {out / 'align_ref_compare_fit1.txt'}")
PY

echo ""
echo "=== Heatmap smoke: joint × all couplings + all fits × probe_consensus ==="
"$PYTHON" tests/smoke/smoke_coupled_combos.py \
  --fits joint \
  --runs "$RUNS" \
  --m "$M" \
  --max-iter "$MAX_ITER" \
  --align-reference prev_T \
  --output "$OUT/coupled_combo_joint_smoke.txt"

"$PYTHON" tests/smoke/smoke_coupled_combos.py \
  --couplings probe_consensus \
  --fits cpd_als cpd_als_delay bcd hybrid joint \
  --runs "$RUNS" \
  --m "$M" \
  --max-iter "$MAX_ITER" \
  --align-reference prev_T \
  --output "$OUT/coupled_combo_consensus_smoke.txt"

# Merge into one table for the panel plotter
cat "$OUT/coupled_combo_joint_smoke.txt" \
    "$OUT/coupled_combo_consensus_smoke.txt" \
  > "$OUT/coupled_combo_g_joint_smoke.txt"

"$PYTHON" tests/analysis/plot_coupled_combo_panel.py \
  "$OUT/coupled_combo_g_joint_smoke.txt" \
  --output-dir "$OUT" \
  --prefix coupled_combo_g_joint

echo "Done. See $OUT/align_ref_compare_fit1.txt and $OUT/coupled_combo_g_joint*"
