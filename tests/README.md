# Tests layout

```
tests/
  common/          Shared sweep utilities (sweep_common.py)
  sweeps/          Parameter sweeps (K, D, N, m, epsilon, spread, λ_T, variants)
  demos/           End-to-end demo pipeline (test_pipeline.py)
  analysis/        JPT vs samples, multi-seed benchmarks
  output/
    sweeps/        PNGs from sweep scripts
    demos/         PNGs from test_pipeline.py
    analysis/      PNGs from analysis scripts
```

## Standard CP sweeps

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

## Spread × λ_T comparison (Uncoupled, Coupled, HardCoupled)

```bash
python -m tests.sweeps.sweep_spread_lambda \
  --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs 10 --m 100000
```

Default HardCoupled λ_T grid: `1e-4 1e-3 1e-2 1e-1 1e0 1e1 1e2`.

## HardCoupled variant comparison (no warm-start)

```bash
python -m tests.sweeps.sweep_hard_variants \
  --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs 15 --m 100000
```

Compares: Coupled (baseline), Hard (pinv), HardLambda, HardNNLS, HardMirror.

## Demo pipeline

```bash
python tests/demos/test_pipeline.py --save
python tests/demos/test_pipeline.py --emission-spread 1.0 --hard-lambda-T 0.1
```

## Analysis

```bash
python -m tests.analysis.benchmark_many_seeds --n-trials 1000
python -m tests.analysis.jpt_vs_samples
```

HardCoupled defaults to **cold start** in all sweeps (no Coupled warm-start).

Run scripts from the repository root (`~/Desktop/Thesis`). Direct paths such as
`python tests/demos/test_pipeline.py` and `python -m tests.sweeps.sweep_states`
both work; each script bootstraps `sys.path` via `tests/_bootstrap.py`.
