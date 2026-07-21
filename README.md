# hmm_lib — Multivariate HMM Learning via Tensor Decomposition

A Python library for learning multivariate Hidden Markov Model parameters
from joint probability tensors (JPTs) via Canonical Polyadic Decomposition
(CPD), plus a classical Baum–Welch baseline.

## Repository layout

```
hmm_lib/                  Core library
├── core/                 HMM model, JPT construction, sampling
├── solvers/              UncoupledCPD, CoupledCPD, *_BCD_CPD variants, BaumWelch
└── utils/                math, cpd_ops, hmm_jpt, metrics, permutation

tests/
├── common/               Shared sweep utilities (sweep_common.py)
├── sweeps/               Parameter sweeps (K, D, N, m, ε, spread, λ_T, …)
├── demos/                End-to-end demo (test_pipeline.py)
├── analysis/             JPT convergence study, multi-seed benchmarks
└── output/               Generated figures
```

See [tests/README.md](tests/README.md) for sweep and analysis commands, and
[tests/notebooks/README.md](tests/notebooks/README.md) for Jupyter notebooks
(LaTeX math + inline plots + a PNG results gallery).

---

## Methods: what differs

All tensor methods start from the same observation model: **N channels** share
one transition matrix \(T\) and stationary \(\pi\), but each channel has its
own emission matrix \(O^{(n)}\). Empirical 3-way JPTs \(P^{(n)}\) admit a
**weighted** rank-\(K\) CPD

\[
P^{(n)}
\approx [[\lambda;\, A^{(n)}, B^{(n)}, C^{(n)}]]
= \sum_{k=1}^{K} \lambda_k\,
  A^{(n)}_{:k}\otimes B^{(n)}_{:k}\otimes C^{(n)}_{:k},
\]

with \(\lambda=\pi\) scaling the rank-1 terms. HMM structure:
\(B^{(n)}=O^{(n)}\), \(C^{(n)}\approx O^{(n)} T\), and \(A^{(n)}\) the Form-2
factor built from \((O^{(n)}, T, \pi)\).

The solvers differ in **how hard they enforce a single shared \(T\)** and in
**which algebraic step updates each block**.

```
sequences / JPTs
    │
    ├─ BaumWelch ──────────────── classical EM (not CPD)
    │     default: multistream (shared T, product emissions)
    │
    └─ CPD family
         ├─ UncoupledCPD ──────── no shared T during fit
         ├─ CoupledCPD ────────── soft shared T (α-blend + average)
         ├─ Coupled_ALS_NNLS_CPD  soft A/B/C, joint NNLS for T
         └─ hard BCD (one joint T each outer iteration)
              ├─ PINV_BCD_CPD       T ← stacked pseudoinverse
              ├─ NNLS_BCD_CPD       T ← stacked nonnegative LS
              ├─ Mirror_BCD_CPD     O/T ← mirror descent (+ LS mix)
              └─ Structured_BCD_CPD A=BG, C=BH structured factors
```

### UncoupledCPD

Fit each channel independently with plain CP-ALS on \(P^{(n)} \approx [[\lambda; A,B,C]]\).
HMM parameters are recovered **after** fitting (\(T^{(n)} \approx \mathrm{pinv}(B)C\),
\(O^{(n)} = B\)), then permutations are reconciled across channels.

- **Coupling:** none during optimization
- **Use as:** baseline that ignores the shared-\(T\) structure until the end

### CoupledCPD (paper method)

Soft coupling. Each outer iteration, for every channel:

1. **A** ← project\(\bigl(\alpha\cdot A_{\mathrm{ALS}} + (1-\alpha)\cdot\mathrm{Form2}(B,T,\pi)\bigr)\)
2. **B** ← project\((B_{\mathrm{ALS}})\) (this is \(O^{(n)}\))
3. **C** ← project\(\bigl(\alpha\cdot C_{\mathrm{ALS}} + (1-\alpha)\cdot B T\bigr)\)

Then form per-channel \(T^{(n)} \approx \mathrm{pinv}(B)C\), align permutations,
and set the shared \(T\) to a **ρ-momentum average** of those estimates.

- **Coupling:** soft (α-blend toward structure; \(T\) is an average, not a joint solve)
- **Use as:** main soft-coupled reference from the paper

### Coupled_ALS_NNLS_CPD

Same soft **A / B / C** loop as `CoupledCPD`, but the \(T\) step is a **single
stacked nonnegative least-squares** solve across channels

\[
\min_T \bigl\| C_{\mathrm{stack}} - B_{\mathrm{stack}} T \bigr\|_F
\quad\text{(column-wise NNLS)}
\]

instead of averaging \(\mathrm{pinv}(B)C\). Optional ρ-momentum and λ_T
shrinkage toward \(I_K\).

- **Coupling:** hybrid — soft factors, harder joint \(T\)
- **Use as:** bridge between CoupledCPD and the hard BCD family

### Hard block-coordinate methods (shared idea)

`PINV_BCD_CPD`, `NNLS_BCD_CPD`, `Mirror_BCD_CPD`, and `Structured_BCD_CPD`
all keep **one** shared \(T\) inside the loop. Typical outer iteration:

1. Update emissions \(O^{(n)}\) (or structured factors) with \(T\) held fixed
2. Align channel state labellings
3. Update the shared \(T\) from stacked mode-3 targets \(C_{\mathrm{hat}}^{(n)} \approx O^{(n)} T\)

They differ only in the **block solvers** used for \(O\) and \(T\).

#### PINV_BCD_CPD

- **O block:** mode-2 ALS with \(A=\mathrm{Form2}(O,T,\pi)\), \(C=OT\)
- **T block:** closed-form stacked pseudoinverse \(T \leftarrow \mathrm{pinv}(O_{\mathrm{stack}})\,C_{\mathrm{stack}}\)
- Optional λ_T Tikhonov shrink toward \(I_K\), optional Nesterov momentum

Main hard-coupled baseline. Fast \(T\) step; can be unstable when emissions
overlap (low emission spread).

#### NNLS_BCD_CPD

Same skeleton as `PINV_BCD_CPD`, but **T** is solved with **column-wise
nonnegative least squares** before projecting to a stochastic matrix.
Enforces nonnegativity in the least-squares step itself (stricter than
“pinv then clip”).

#### Mirror_BCD_CPD

Same hard shared-\(T\) BCD idea, but **O** and **T** updates mix a least-squares
proposal with **mirror descent (exponentiated gradient)** on the probability
simplex. Stays on simplex constraints by construction; `ls_weight` blends
LS vs mirror steps.

#### Structured_BCD_CPD

Hardest structural form of the CPD:

\[
A = B G,\qquad B = O,\qquad C = B H
\]

with \(G = \mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1}\) and \(H = T\).
Per channel: α-blend modes 1 and 3 toward that structure, then a mode-2 block
for \(B\); then stacked **NNLS** for shared \(T\).

### BaumWelch

Classical EM on **discrete categorical** emissions (PMFs), not continuous PDFs
and not tensor CPD.  Three modes:

- `multistream` (default) — shared \(T\) with product emissions
  \(P(y_t\mid x_t)=\prod_n O^{(n)}(y_t^{(n)}\mid x_t)\).  One scaled
  forward–backward for all channels (true coupled EM).  Pure NumPy; no
  external HMM backend.  After fitting, \(\pi\) is set to the stationary
  distribution of \(T\) (matches the stationary JPT / CPD evaluation).
- `independent` — one univariate HMM per channel, then align/average \(T\)
- `joint` — compound alphabet of size \(D^N\) (expensive)

For `independent` / `joint` only, choose backend `hmmlearn` (default) or
`pomegranate` (`pip install 'pomegranate>=1.0'`).  Multistream ignores backend.

`multistream` is the fair classical counterpart to the coupled CPD methods.
It often matches or slightly beats CPD accuracy in mild, high-\(m\) regimes,
but is typically much slower.  Prefer it over `independent` for multivariate
comparisons.

```python
from hmm_lib.solvers import BaumWelch

bw = BaumWelch(K=4, mode="multistream", max_iter=100)
result_bw = bw.fit(data, D=hmm.D)  # raw sequences, not JPTs
```

### Practical cheat sheet

| Method | Shared \(T\) | Factor updates | \(T\) update |
|--------|--------------|----------------|--------------|
| `UncoupledCPD` | after fit only | independent ALS | recovered from \(B,C\) |
| `CoupledCPD` | soft | α-blended ALS | average of per-channel pinv |
| `Coupled_ALS_NNLS_CPD` | soft factors / hard \(T\) | α-blended ALS | stacked NNLS |
| `PINV_BCD_CPD` | hard | mode-2 ALS for \(O\) | stacked pinv |
| `NNLS_BCD_CPD` | hard | mode-2 ALS for \(O\) | stacked NNLS |
| `Mirror_BCD_CPD` | hard | mirror + LS mix | mirror + LS mix |
| `Structured_BCD_CPD` | hard | structured \(A,B,C\) | stacked NNLS |
| `BaumWelch` (`multistream`) | hard (EM) | product-emission FB | EM M-step |
| `BaumWelch` (`independent`) | after align | per-channel FB | average of aligned \(T\) |

---

## Quick start

```python
from hmm_lib import HMM, sample_hmm, JPTBuilder
from hmm_lib.solvers import CoupledCPD, PINV_BCD_CPD, UncoupledCPD, BaumWelch
from hmm_lib.utils import hmm_error, jpt_error

hmm = HMM.random(K=4, D=30, N=5, epsilon=0.1)
data = sample_hmm(hmm, m=100_000)
jpts = JPTBuilder.empirical_set(data, D=hmm.D).arrays()

result = CoupledCPD(K=4, alpha=0.95, rho=0.85).fit(jpts)
result2 = PINV_BCD_CPD(K=4, max_iter=500, lambda_T=0.0).fit(jpts)
result_bw = BaumWelch(K=4, mode="multistream").fit(data, D=hmm.D)

print(hmm_error(hmm, result))
print(hmm_error(hmm, result2))
print(hmm_error(hmm, result_bw))
```

## Demo pipeline

Compare solvers on one synthetic HMM and save diagnostic plots:

```bash
python tests/demos/test_pipeline.py --save
# CPD only (skip BW):
python tests/demos/test_pipeline.py --save --m-baum-welch 0
# Multistream BW on full -m; independent BW capped at 50k:
python tests/demos/test_pipeline.py --save --m-baum-welch 50000
# Multistream only, or switch indep backend:
python tests/demos/test_pipeline.py --save --m-baum-welch 50000 \
  --bw-mode multistream
python tests/demos/test_pipeline.py --save --m-baum-welch 50000 \
  --bw-mode independent --bw-backend hmmlearn
```

Interactive twin with inline plots: `tests/demos/demo_pipeline.ipynb`.

Default `--bw-mode both` runs `BW_multistream` (full `-m`) and
`BW_independent` (capped by `--m-baum-welch`).  Multistream sample cap:
`--m-bw-multistream`.

`PINV_BCD_CPD` and `Structured_BCD_CPD` use **cold start** by default.
Pass `--hard-warm-start` to initialize them from the Coupled fit.

## JPT vs sample size (`jpt_vs_samples`)

```bash
python -m tests.analysis.jpt_vs_samples
python -m tests.analysis.jpt_vs_samples \
  --D-values 10 20 30 50 100 --m-min 100 --m-max 100000000 --num-points 20
```

Output: `tests/output/analysis/jpt_vs_samples.png`

Background: [`docs/jpt_floor_bug.md`](docs/jpt_floor_bug.md),
[`docs/jpt_convergence_and_floor.md`](docs/jpt_convergence_and_floor.md).

## Other analysis & sweeps

```bash
python -m tests.analysis.benchmark_many_seeds --n-trials 100
python -m tests.sweeps.sweep_spread_lambda --spread-min 0.8 --spread-max 1.6 --runs 10
python -m tests.sweeps.sweep_emission_spread
python -m tests.sweeps.sweep_lambda_T
# Optional multistream BW baseline (much slower):
python -m tests.sweeps.sweep_emission_spread --include-bw --runs 5 --m 50000
python -m tests.sweeps.sweep_samples --include-bw --bw-max-samples 100000
```

Run from the repository root. Scripts under `tests/` bootstrap `sys.path`
via `tests/_bootstrap.py`.

## Overnight batch (~9 hours)

```bash
bash tests/run_overnight.sh
# or detached:
nohup bash tests/run_overnight.sh >> tests/output/overnight/nohup.log 2>&1 &
```

Optional env vars: `RUNS=20`, `SKIP_CHANNELS=1`, `SKIP_SAMPLES=1`.
Analysis scripts (`jpt_vs_samples`, `benchmark_many_seeds`) are not included;
run those separately.
