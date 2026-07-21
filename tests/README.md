# Tests layout

```
tests/
  common/          Shared sweep utilities (sweep_common.py)
  sweeps/          Parameter sweeps + mini notebooks (nb_*.ipynb)
  demos/           End-to-end demo (test_pipeline.py, demo_pipeline.ipynb)
  analysis/        JPT / multi-seed studies + notebooks
  notebooks/       Math, coupling, BW, BCD topics + results gallery
  output/
    sweeps/        PNGs from sweep scripts
    demos/         PNGs from test_pipeline.py
    analysis/      PNGs from analysis scripts
```

## Jupyter notebooks

Explanations with LaTeX math and **inline** plots. See
[notebooks/README.md](notebooks/README.md).

```bash
jupyter lab tests/notebooks/00_hmm_jpt_cpd_math.ipynb
jupyter lab tests/demos/demo_pipeline.ipynb
jupyter lab tests/notebooks/99_results_summary.ipynb   # embeds saved PNGs
```

Runnable topic notebooks use smaller defaults than the CLI sweeps. The summary
notebook (`99_results_summary.ipynb`) only displays figures already under
`tests/output/`.

## Standard CP sweeps

Run from the **repository root** (`~/Desktop/Thesis`). Use **dots** in the module
path, not slashes:

```bash
# correct
python -m tests.sweeps.sweep_samples --m-min 10000 --m-max 10000000 --num-points 20 --runs 20

# also works (direct script)
python tests/sweeps/sweep_samples.py --m-min 10000 --m-max 10000000 --num-points 20 --runs 20
```

```bash
python -m tests.sweeps.sweep_states
python -m tests.sweeps.sweep_emissions
python -m tests.sweeps.sweep_channels
python -m tests.sweeps.sweep_samples
python -m tests.sweeps.sweep_epsilon
python -m tests.sweeps.sweep_emission_spread
python -m tests.sweeps.sweep_lambda_T
python -m tests.sweeps.sweep_spread_lambda
```

All sweeps accept either an explicit value list (`--K-values 2 3 4`) or a range
(`--K-min 2 --K-max 10 --num-points 20`), plus `--runs N` for trials per point.

Optional classical baseline (multistream Baum–Welch, off by default)::

```bash
python -m tests.sweeps.sweep_emission_spread --include-bw --runs 5 --m 50000
python -m tests.sweeps.sweep_samples --include-bw --bw-max-samples 100000 --runs 5
```

`--bw-max-iter` (default 100) and `--bw-max-samples` (default: full `m`) control BW cost.
Not wired into `sweep_alpha_lambda_structured` (Structured-only α×λ grid).

## Spread × λ_T comparison (Uncoupled, Coupled, PINV_BCD)

```bash
python -m tests.sweeps.sweep_spread_lambda \
  --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs 10 --m 100000
```

Default PINV_BCD λ_T grid: `1e-4 1e-3 1e-2 1e-1 1e0 1e1 1e2`.

## PINV_BCD variant comparison (no warm-start)

```bash
python -m tests.sweeps.sweep_hard_variants \
  --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs 15 --m 100000
```

Compares: Coupled (baseline), PINV_BCD, PINV_BCD_Lambda, NNLS_BCD, Mirror_BCD, Structured_BCD.

## Demo pipeline

```bash
python tests/demos/test_pipeline.py --save
python tests/demos/test_pipeline.py --emission-spread 1.0 --hard-lambda-T 0.1
```

## Analysis

**JPT vs samples** — empirical vs true JPT error vs `m` (script:
`tests/analysis/jpt_vs_samples.py`):

```bash
python -m tests.analysis.jpt_vs_samples
python -m tests.analysis.jpt_vs_samples --D-values 10 30 50 --m-max 1000000 --num-points 15
```

Writes `tests/output/analysis/jpt_vs_samples.png`.

**Multi-seed benchmark:**

```bash
python -m tests.analysis.benchmark_many_seeds --n-trials 1000
```

PINV_BCD defaults to **cold start** in all sweeps (no Coupled warm-start).

Run scripts from the repository root. Direct paths and `python -m ...` both
work via `tests/_bootstrap.py`.

## Overnight batch (~9 hours)

```bash
bash tests/run_overnight.sh
# or detached:
nohup bash tests/run_overnight.sh >> tests/output/overnight/nohup.log 2>&1 &
```

Runs all **Large run** sweep recipes (see `tests/run_overnight.sh`).
Defaults: `RUNS=20`, `M=250000`, `EMISSION_SPREAD=2.0` (except spread-axis sweeps).

Analysis scripts (`jpt_vs_samples`, `benchmark_many_seeds`) are **not** included;
run those separately if needed.
