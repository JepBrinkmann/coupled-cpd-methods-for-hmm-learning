# Quick start

**Synthesize an HMM → sample → build JPTs → fit solvers → score errors.**
CPD-family methods take empirical JPTs; Baum–Welch takes raw sequences.

```python
from hmm_lib import HMM, sample_hmm, JPTBuilder
from hmm_lib.solvers import CoupledCPD, PINV_BCD_CPD, UncoupledCPD, BaumWelch
from hmm_lib.utils import hmm_error, jpt_error

# 1. Ground-truth multivariate HMM
hmm = HMM.random(K=4, D=30, N=5, epsilon=0.1, emission_spread=2.0)

# 2. Sample multi-channel sequences (shared hidden chain)
data = sample_hmm(hmm, m=100_000)

# 3. Empirical JPTs — input for CPD-family solvers
jpts = JPTBuilder.empirical_set(data, D=hmm.D).arrays()

# 4. Fit
result_soft = CoupledCPD(K=4, alpha=0.95, rho=0.85).fit(jpts)
result_hard = PINV_BCD_CPD(K=4, max_iter=500, lambda_T=0.0).fit(jpts)
result_unc  = UncoupledCPD(K=4).fit(jpts)
result_bw   = BaumWelch(K=4, mode="multistream").fit(data, D=hmm.D)

# 5. Parameter error (permutation-aligned)
print(hmm_error(hmm, result_soft))
print(hmm_error(hmm, result_hard))
print(hmm_error(hmm, result_bw))

# Optional: wrap as HMM
est = result_soft.to_hmm()
```

## Pipeline at a glance

```
HMM.random  →  sample_hmm  →  JPTBuilder.empirical_set  →  solver.fit
                     │                                      │
                     └──────── BaumWelch.fit(data) ─────────┘
                                      ↓
                              FitResult → hmm_error / jpt_error
```

What each stage means mathematically:

| Stage | Theory |
|-------|--------|
| `HMM.random` | [HMM](../theory/hmm.md), [emission geometry](../theory/emission_difficulty.md) |
| `sample_hmm` / JPT | [JPT](../theory/jpt.md) |
| CPD solvers | [CPD](../theory/cpd.md), [solvers](../solvers/overview.md) |
| `hmm_error` | [norms](../math/norms.md), [permutation](../permutation_matching.md) |

## Demo CLI

```bash
python tests/demos/test_pipeline.py --save
```

Interactive twin: `tests/demos/demo_pipeline.ipynb`.

More: [API](api.md), [solvers](../solvers/overview.md),
[experiments](experiments.md), [docs index](../README.md).
