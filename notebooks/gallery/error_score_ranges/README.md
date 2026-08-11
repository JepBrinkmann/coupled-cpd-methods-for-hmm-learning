# HMM error score ranges (gallery)

What does paper HMM error \(C_{\mathrm{total}} = C(T)+C(O)\) *look like*
on parameter heatmaps? This gallery is a visual ruler for interpreting
coupled-method scores (after label alignment).

## How the PNGs are made

```bash
python tests/demos/demo_error_score_ranges.py
```

Outputs under `tests/output/plots/demos/error_score_ranges/`:

| File | Content |
|------|---------|
| `00_ground_truth_hmm.png` | Ground-truth \(\pi\), \(T\), \(O[n]\) |
| `01_T_strip_by_C_total.png` | Compact \(T\) strip across targets |
| `C_total_0p01.png` … `C_total_2.png` | True vs synthetic estimate at each target |
| `summary.txt` | Measured \(C(T)\), \(C(O)\), \(C_{\mathrm{total}}\) |

Targets: **0.01, 0.05, 0.1, 0.5, 1, 2**.

Estimates are **not** coupled-solver fits. They are convex mixes of the
true HMM with a fixed distractor (column-stochastic projected), tuned so
`hmm_error` hits each target. That isolates the meaning of the score from
solver / sampling quirks. Real coupled runs use the same metric after
`align_fit_result` — see [`../fit_vs_truth/`](../fit_vs_truth/).

Formula: [`docs/math/norms.md`](../../docs/math/norms.md).

## Reading the panels

- **0.01–0.05** — near-perfect; heatmaps look almost identical to truth.
- **~0.1** — mild demos / good coupled fits often land here.
- **~0.5** — clear distortion in \(T\) and/or \(O\); still recognisable structure.
- **1–2** — parameters essentially wrong after alignment (failed / hard regime).

Open from a notebook:

```python
from notebooks.nb_util import bootstrap, show_images
from pathlib import Path
bootstrap()
root = Path("tests/output/plots/demos/error_score_ranges")
show_images(sorted(root.glob("*.png")), cols=2)
```
