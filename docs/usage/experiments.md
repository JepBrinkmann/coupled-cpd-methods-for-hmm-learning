# Experiments

Runnable demos, sweeps, and analysis live under `tests/`. Full command
list: [`tests/README.md`](../../tests/README.md). Math notebooks:
[`tests/notebooks/README.md`](../../tests/notebooks/README.md).

## Demo pipeline

Compare solvers on one synthetic HMM and save diagnostic plots:

```bash
python tests/demos/test_pipeline.py --save
# CPD only (skip BW):
python tests/demos/test_pipeline.py --save --m-baum-welch 0
```

Notebook twin: `tests/demos/demo_pipeline.ipynb`.

## Parameter sweeps

```bash
python -m tests.sweeps.sweep_noise
python -m tests.sweeps.sweep_emission_spread
python -m tests.sweeps.sweep_lambda_T
python -m tests.sweeps.sweep_samples
python -m tests.sweeps.sweep_states
# …
```

Checkpoints go to `tests/output/sweeps/*.json`. Replot without refitting:

```bash
python -m tests.analysis.replot_sweep tests/output/sweeps/sweep_noise.json
```

Browse runs:

```bash
.venv/bin/streamlit run tests/analysis/sweep_explorer.py
```

## Analysis

```bash
python -m tests.analysis.jpt_vs_samples
python -m tests.analysis.benchmark_many_seeds --n-trials 100
```

Background for JPT residual plots:
[sampling floor and convergence](../theory/jpt.md#sampling-floor-and-convergence).

## Overnight batch

```bash
bash tests/run_overnight.sh --list
bash tests/run_overnight.sh --phase 1
```

Defaults: $m=10^6$, 10 runs, 20 grid points. See root README for phase
contents.

## Notebooks (theory + methods)

| Notebook | Topic |
|----------|-------|
| `00_hmm_jpt_cpd_math` | HMM + weighted CPD + Form 2 |
| `01_coupling_soft_vs_hard` | Uncoupled vs soft vs hard |
| `02_bcd_variants` | PINV / NNLS / Mirror / Structured |
| `03_baum_welch_multistream` | BW vs CPD |
| `99_results_summary` | Results gallery |
