# hmm_lib — Multivariate HMM Learning via Tensor Decomposition

A Python library for learning multivariate Hidden Markov Model parameters
using Canonical Polyadic Decomposition (CPD), including a novel Coupled CPD
formulation with a hard-constrained shared transition matrix.

## Structure

```
hmm_lib/
├── core/
│   ├── hmm.py          # HMM dataclass, generation, sampling
│   └── jpt.py          # Joint Probability Tensor construction
├── solvers/
│   ├── baum_welch.py   # Wrapper around standard Baum-Welch (discrete)
│   ├── cpd.py          # Uncoupled CPD (univariate, one channel at a time)
│   ├── coupled_cpd.py  # Coupled CPD (soft constraint, original paper)
│   └── hard_coupled.py # Hard-constrained BCD formulation (new)
├── utils/
│   ├── metrics.py      # Frobenius errors, statistical measures, bounds
│   ├── linalg.py       # Shared linear algebra helpers (ALS, projection)
│   └── permutation.py  # Permutation alignment utilities
├── __init__.py
└── README.md
```

## Quick Start

```python
from hmm_lib import HMM, sample_hmm, make_jpt
from hmm_lib.solvers import CoupledCPD, HardCoupledCPD, UncoupledCPD
from hmm_lib.utils import hmm_error, jpt_error

# Generate a random HMM
hmm = HMM.random(K=4, D=30, N=5, epsilon=0.1)

# Sample data
data = sample_hmm(hmm, m=100_000)   # list of N arrays, each length m

# Build JPTs
jpts = make_jpt(data, D=hmm.D)      # list of N tensors, each D x D x D

# Fit with Coupled CPD (soft, original)
solver = CoupledCPD(K=4, alpha=0.05, rho=0.85, max_iter=2500)
result = solver.fit(jpts)

# Fit with Hard Coupled CPD (new BCD formulation)
solver2 = HardCoupledCPD(K=4, max_iter=500)
result2 = solver2.fit(jpts)

# Evaluate
print(hmm_error(hmm, result))
print(hmm_error(hmm, result2))
```
