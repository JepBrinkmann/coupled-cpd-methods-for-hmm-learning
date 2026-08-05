# Fit vs truth (gallery)

Single-run **true vs estimated** heatmaps from the demo pipeline. These are
useful for debugging one fit; they are **not** the high-level method
comparison (that lives in [`../03_solvers.ipynb`](../03_solvers.ipynb)).

## Where the PNGs come from

```bash
python tests/demos/test_pipeline.py --save
```

Files under `tests/output/plots/demos/`:

| File | Content |
|------|---------|
| `01_true_hmm.png` | Ground-truth parameters |
| `07_best_fit_coupled.png` | Example coupled fit |
| `08_comparison_uncoupled.png` | Uncoupled vs truth |
| `08_comparison_coupled.png` | Coupled vs truth |
| `08_comparison_pinv_bcd.png` | PINV BCD vs truth |
| `08_comparison_coupled_als_nnls.png` | ALS+NNLS vs truth |
| `08_comparison_structured_bcd.png` | Structured BCD vs truth |
| `08_comparison_baumwelch.png` / `08_comparison_bw_*.png` | BW variants vs truth |

Open them in any image viewer, or from a notebook:

```python
from notebooks.nb_util import bootstrap, OUTPUT_DEMOS, show_images
bootstrap()
show_images(sorted(OUTPUT_DEMOS.glob("08_comparison_*.png")), cols=2)
```

Do **not** paste every comparison panel into the main pipeline notebooks —
keep `03_solvers` on error / time / fairness only.
