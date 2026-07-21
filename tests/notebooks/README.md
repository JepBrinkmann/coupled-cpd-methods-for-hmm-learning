# Thesis notebooks

Jupyter notebooks with LaTeX math and **inline** plots. Prefer these for
explanations; use the CLI scripts under `tests/sweeps` / `tests/demos` for
large multi-seed paper figures.

## Layout

| Notebook | Location | Role |
|----------|----------|------|
| `00_hmm_jpt_cpd_math.ipynb` | `tests/notebooks/` | Model + JPT/CPD math |
| `01_coupling_soft_vs_hard.ipynb` | `tests/notebooks/` | Uncoupled vs coupled regimes |
| `02_bcd_variants.ipynb` | `tests/notebooks/` | PINV / NNLS / Mirror / Structured |
| `03_baum_welch_multistream.ipynb` | `tests/notebooks/` | BW vs CPD |
| `demo_pipeline.ipynb` | `tests/demos/` | Interactive end-to-end demo |
| `nb_emission_spread.ipynb` | `tests/sweeps/` | Mini spread sweep |
| `nb_samples.ipynb` | `tests/sweeps/` | Mini sample-size (m) sweep |
| `nb_jpt_vs_samples.ipynb` | `tests/analysis/` | Empirical JPT floor |
| `99_results_summary.ipynb` | `tests/notebooks/` | Gallery of saved PNGs (no recompute) |

## Math rendering (Cursor / VS Code)

Use **`$...$` / `$$...$$` only**. Do **not** use LaTeX `\(...\)` / `\[...\]`:
Markdown treats `\(` as an escaped parenthesis, which breaks inline math
(that is why some formulae looked like `$(P)$`). Prefer
`$\begin{aligned}...\end{aligned}$` over `align`, and avoid raw `[[A,B,C]]`
(Markdown link syntax); use `$[\![A,B,C]\!]$`.

## Run

From the repository root (so imports resolve)::

```bash
jupyter notebook tests/notebooks/
# or
jupyter lab tests/notebooks/00_hmm_jpt_cpd_math.ipynb
```

Kernel: the project `.venv` (`ipykernel` installed). First cell of each
runnable notebook calls `bootstrap()` to put the repo on `sys.path`.

## Regenerating notebooks

```bash
python tests/notebooks/_generate_notebooks.py
```
