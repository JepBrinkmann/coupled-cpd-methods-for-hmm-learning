# Quick start

**Synthesize an HMM → sample → build JPTs → fit solvers → score errors.**
JPT methods take empirical tensors; Baum–Welch takes raw sequences.
Coupled solvers are **fit × coupling** combos (`1a`, `1b`, `2c`, …) —
see [combo taxonomy](../solvers/combo_taxonomy.md).

```python
from hmm_lib import HMM, sample_hmm, JPTBuilder
from hmm_lib.solvers import UncoupledCPD, BaumWelch
from hmm_lib.solvers.coupled.registry import make_named_solver
from hmm_lib.utils import hmm_error

# 1. Ground-truth multivariate HMM
hmm = HMM.random(K=4, D=30, N=5, epsilon=0.1, emission_spread=2.0)

# 2. Sample multi-channel sequences (shared hidden chain)
data = sample_hmm(hmm, m=100_000)

# 3. Empirical JPTs — input for JPT-family solvers
jpts = JPTBuilder.empirical_set(data, D=hmm.D).arrays()

# 4. Fit (taxonomy IDs preferred)
r_1a = make_named_solver("1a", K=4).fit(jpts)   # als/soft — paper Coupled
r_1b = make_named_solver("1b", K=4).fit(jpts)   # als/nnls
r_2c = make_named_solver("2c", K=4).fit(jpts)   # struct/pinv
r_unc = UncoupledCPD(K=4).fit(jpts)
r_bw  = BaumWelch(K=4, mode="multistream").fit(data, D=hmm.D)

# 5. Parameter error (permutation-aligned)
print(hmm_error(hmm, r_1b))
print(hmm_error(hmm, r_2c))
print(hmm_error(hmm, r_bw))

est = r_1b.to_hmm()
```

Legacy class names (`CoupledCPD`, `PINV_BCD_CPD`, …) still work as aliases
of the same combos ([overview](../solvers/overview.md#named-combos-preferred-ids)).

## Pipeline at a glance

```
HMM.random  →  sample_hmm  →  JPTBuilder.empirical_set  →  make_named_solver("1b").fit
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
| Coupled combo | [combo taxonomy](../solvers/combo_taxonomy.md) |
| Scoring | [norms](../math/norms.md), [permutation](../solvers/permutation_matching.md) |

Next: [API map](api.md), [experiments](experiments.md).
