# Notebooks

Interactive docs for **hmm_lib**. Static math twin: [`docs/`](../docs/README.md).

```
notebooks/
  00–03 …                 Main pipeline (read in order)
  experiments/            Leftover questions / side studies
  gallery/fit_vs_truth/          Single-run comparison PNGs (reference only)
  gallery/error_score_ranges/    What C_total = 0.01…2 looks like on heatmaps
  TODO.md                        Missing experiment stories
```

Heavy fits: `tests/sweeps/`, `tests/demos/`, `tests/overnight/run_overnight.sh`.
Notebooks prefer cached JSON / PNG (`RUN_MINI = False` by default).

## Pipeline (read in order)

| # | Notebook | What an engineer should take away |
|---|----------|-----------------------------------|
| 0 | `00_math_foundations.ipynb` | HMM / JPT / Form-2 CPD / metrics (math objects) |
| 1 | `01_synthetic_hmm.ipynb` | How $(T,O,\pi)$ are **generated** (knobs → matrices) |
| 2 | `02_sampling_and_jpt.ipynb` | What **data** look like; emissions → sequences → JPTs |
| 3 | `03_solvers.ipynb` | Methods at a glance; error / time; fair scoring |

Fit-vs-truth heatmaps are **not** in the pipeline — see
[`gallery/fit_vs_truth/`](gallery/fit_vs_truth/README.md).
Visual ruler for paper \(C_{\mathrm{total}}\):
[`gallery/error_score_ranges/`](gallery/error_score_ranges/README.md).

## Experiments

“What if …?” questions after the pipeline:
[`experiments/`](experiments/README.md).

Executable CLI twin (not curriculum):
[`tests/demos/demo_pipeline.ipynb`](../tests/demos/demo_pipeline.ipynb).

## Kernel / path

```bash
pip install -e .
```

First cell: walk to `tests/_bootstrap.py`, then
`from notebooks.nb_util import bootstrap`.
