# hmm_lib — Multivariate HMM Learning via Tensor Decomposition

A Python library for learning multivariate Hidden Markov Model parameters
using Canonical Polyadic Decomposition (CPD), including Coupled CPD (soft
constraint) and HardCoupled CPD (hard shared transition matrix via BCD).

## Repository layout

```
hmm_lib/                  Core library
├── core/                 HMM model, JPT construction, sampling
├── solvers/              Uncoupled, Coupled, HardCoupled (+ NNLS / mirror variants)
└── utils/                Metrics, ALS helpers, permutation alignment

tests/
├── common/               Shared sweep utilities (sweep_common.py)
├── sweeps/               Parameter sweeps (K, D, N, m, ε, spread, λ_T, …)
├── demos/                End-to-end demo (test_pipeline.py)
├── analysis/             JPT convergence study, multi-seed benchmarks
│   ├── jpt_vs_samples.py
│   └── benchmark_many_seeds.py
└── output/               Generated figures
    ├── sweeps/
    ├── demos/
    └── analysis/         e.g. jpt_vs_samples.png
```

See [tests/README.md](tests/README.md) for full sweep and analysis commands.

## Quick start (library)

```python
from hmm_lib import HMM, sample_hmm, make_jpt
from hmm_lib.solvers import CoupledCPD, HardCoupledCPD, UncoupledCPD
from hmm_lib.utils import hmm_error, jpt_error

hmm = HMM.random(K=4, D=30, N=5, epsilon=0.1)
data = sample_hmm(hmm, m=100_000)
jpts = make_jpt(data, D=hmm.D)

result = CoupledCPD(K=4, alpha=0.05, rho=0.85).fit(jpts)
result2 = HardCoupledCPD(K=4, max_iter=500, lambda_T=0.0).fit(jpts)

print(hmm_error(hmm, result))
print(hmm_error(hmm, result2))
```

## Demo pipeline

Compare all solvers on one synthetic HMM and save diagnostic plots:

```bash
python tests/demos/test_pipeline.py --save
python tests/demos/test_pipeline.py --emission-spread 2.0 -m 2000000 --m-baum-welch 0 --save
```

HardCoupled and StructuredHardCoupled use **cold start** by default. Pass `--hard-warm-start` to initialize them from the Coupled fit.

## JPT vs sample size (`jpt_vs_samples`)

Moved from the repo root to **`tests/analysis/jpt_vs_samples.py`** during the
tests reorganization. It plots empirical JPT error `||P_emp − P_true||_F` vs
sample count `m` (one curve per alphabet size `D`).

```bash
python -m tests.analysis.jpt_vs_samples
python -m tests.analysis.jpt_vs_samples \
  --D-values 10 20 30 50 100 --m-min 100 --m-max 100000000 --num-points 20
```

Output: `tests/output/analysis/jpt_vs_samples.png`

## Other analysis & sweeps

```bash
# Multi-seed CP error distributions
python -m tests.analysis.benchmark_many_seeds --n-trials 100

# Emission spread × HardCoupled λ_T grid
python -m tests.sweeps.sweep_spread_lambda --spread-min 0.8 --spread-max 1.6 --runs 10

# Standard sweeps (K, D, N, m, ε, spread, …)
python -m tests.sweeps.sweep_emission_spread
python -m tests.sweeps.sweep_lambda_T
```

Run all commands from the repository root. Scripts under `tests/` bootstrap
`sys.path` via `tests/_bootstrap.py`, so both `python tests/demos/...` and
`python -m tests.analysis....` work.

## Overnight batch (~9 hours)

Large-run recipes from each sweep/analysis docstring, bundled in one script.
Default **`RUNS=15`**, **`JPT_M_MAX=1e8`**, and **`EMISSION_SPREAD=2.0`** on all
fixed-parameter jobs (`sweep_emission_spread` still sweeps spread on the x-axis).

```bash
# Foreground (see progress in terminal)
bash tests/run_overnight.sh

# Detached overnight
nohup bash tests/run_overnight.sh >> tests/output/overnight/nohup.log 2>&1 &
tail -f tests/output/overnight/nohup.log
```

Optional env vars: `RUNS=20`, `SKIP_CHANNELS=1`, `SKIP_SAMPLES=1`. Log:
`tests/output/overnight/run_<timestamp>.log`.

Analysis scripts (`jpt_vs_samples`, `benchmark_many_seeds`) are run separately,
not as part of the overnight batch.
