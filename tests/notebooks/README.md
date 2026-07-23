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
| `nb_emission_spread.ipynb` | `tests/sweeps/` | Spread sweep (JSON if present, else mini run) |
| `nb_samples.ipynb` | `tests/sweeps/` | Samples sweep (JSON if present, else mini run) |
| `nb_jpt_vs_samples.ipynb` | `tests/analysis/` | Mini JPT floor sketch |
| `nb_jpt_samples_and_noise.ipynb` | `tests/analysis/` | HMM data + samples + noise gallery + recovery (PNG walkthrough) |
| `99_results_summary.ipynb` | `tests/notebooks/` | Plot sweeps from JSON; PNG fallback for demos |

## Data-first plotting

Sweep notebooks and `99_results_summary.ipynb` load `tests/output/sweeps/sweep_*.json`
when available and **plot from that data** (not from saved PNGs). Set
`FORCE_RERUN = True` in a sweep notebook to ignore the log and refit. If the
JSON is missing, mini notebooks run a small sweep and checkpoint it.

## Run

Prefer an editable install so kernels always see `hmm_lib`::

```bash
pip install -e .
jupyter notebook tests/notebooks/
# or
jupyter lab tests/notebooks/00_hmm_jpt_cpd_math.ipynb
```

Kernel: the project `.venv` (`ipykernel` installed). The first code cell of
each runnable notebook walks parents of `cwd` to run `tests/_bootstrap.py`,
then calls `bootstrap()` — this fixes `ModuleNotFoundError: tests` when the
notebook lives under `tests/analysis/` etc.

## Regenerating notebooks

```bash
python tests/notebooks/_generate_notebooks.py
```
