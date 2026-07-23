# hmm_lib — Multivariate HMM Learning via Tensor Decomposition

A Python library for learning multivariate Hidden Markov Model parameters
from joint probability tensors (JPTs) via Canonical Polyadic Decomposition
(CPD), plus a classical Baum–Welch baseline.

## Repository layout

```
hmm_lib/                  Core library
├── core/
│   ├── hmm/              HMM model + sampling
│   └── jpt/              JPT types, builder, unfold
├── solvers/
│   ├── cpd/              Uncoupled / Coupled / *_BCD_CPD variants
│   └── em/               BaumWelch
└── utils/
    ├── math/             projections, Khatri–Rao, mirror descent
    ├── metrics/          FitResult, errors, theoretical bounds
    ├── matching/         permutation / channel alignment
    ├── jpt/              HMM↔CPD factors, smooth / sharpen
    ├── emissions/        continuous Gaussians, obs denoise
    ├── cpd/              ALS ops
    └── plot/             figures + shared style

tests/
├── common/               Shared sweep utilities (sweep_common.py)
├── sweeps/               Parameter sweeps (K, D, N, m, ε, spread, λ_T, …)
├── demos/                End-to-end demo (test_pipeline.py)
├── analysis/             JPT convergence study, multi-seed benchmarks
├── notebooks/            Theory / method notebooks (+ nb_util bootstrap)
└── output/               Generated figures
```

Preferred install (puts `hmm_lib` on the kernel path permanently)::

```bash
pip install -e .
```

Notebooks also self-bootstrap via `tests/_bootstrap.py` when the cwd is
somewhere under the repo (so `from tests...` works without a prior
`PYTHONPATH`).

See [tests/README.md](tests/README.md) for sweep and analysis commands, and
[tests/notebooks/README.md](tests/notebooks/README.md) for Jupyter notebooks
(LaTeX math + inline plots + a PNG results gallery).

**Full documentation** (theory, solver math, API, usage) lives in
[`docs/README.md`](docs/README.md).

---

## Methods: what differs

All tensor methods start from the same observation model: **N channels** share
one transition matrix $T$ and stationary $\pi$, but each channel has its
own emission matrix $O^{(n)}$. Empirical 3-way JPTs $P^{(n)}$ admit a
**weighted** rank-$K$ CPD

$$
P^{(n)}
\approx [[\lambda;\, A^{(n)}, B^{(n)}, C^{(n)}]]
= \sum_{k=1}^{K} \lambda_k\,
  A^{(n)}_{:k}\otimes B^{(n)}_{:k}\otimes C^{(n)}_{:k},
$$

with $\lambda=\pi$ scaling the rank-1 terms. HMM structure:
$B^{(n)}=O^{(n)}$, $C^{(n)}\approx O^{(n)} T$, and $A^{(n)}$ the Form-2
factor built from $(O^{(n)}, T, \pi)$.

The solvers differ in **how hard they enforce a single shared $T$** and in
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

Fit each channel independently with plain CP-ALS on $P^{(n)} \approx [[\lambda; A,B,C]]$.
HMM parameters are recovered **after** fitting ($T^{(n)} \approx \mathrm{pinv}(B)C$,
$O^{(n)} = B$), then permutations are reconciled across channels.

- **Coupling:** none during optimization
- **Use as:** baseline that ignores the shared-$T$ structure until the end

### CoupledCPD (paper method)

Soft coupling. Each outer iteration, for every channel:

1. **A** ← project$\bigl(\alpha\cdot A_{\mathrm{ALS}} + (1-\alpha)\cdot\mathrm{Form2}(B,T,\pi)\bigr)$
2. **B** ← project$(B_{\mathrm{ALS}})$ (this is $O^{(n)}$)
3. **C** ← project$\bigl(\alpha\cdot C_{\mathrm{ALS}} + (1-\alpha)\cdot B T\bigr)$

Then form per-channel $T^{(n)} \approx \mathrm{pinv}(B)C$, align permutations,
and set the shared $T$ to a **ρ-momentum average** of those estimates.

- **Coupling:** soft (α-blend toward structure; $T$ is an average, not a joint solve)
- **Use as:** main soft-coupled reference from the paper

### Coupled_ALS_NNLS_CPD

Same soft **A / B / C** loop as `CoupledCPD`, but the $T$ step is a **single
stacked nonnegative least-squares** solve across channels

$$
\min_T \bigl\| C_{\mathrm{stack}} - B_{\mathrm{stack}} T \bigr\|_F
\quad\text{(column-wise NNLS)}
$$

instead of averaging $\mathrm{pinv}(B)C$. Optional ρ-momentum and λ_T
shrinkage toward $I_K$.

- **Coupling:** hybrid — soft factors, harder joint $T$
- **Use as:** bridge between CoupledCPD and the hard BCD family

### Hard block-coordinate methods (shared idea)

`PINV_BCD_CPD`, `NNLS_BCD_CPD`, `Mirror_BCD_CPD`, and `Structured_BCD_CPD`
all keep **one** shared $T$ inside the loop. Typical outer iteration:

1. Update emissions $O^{(n)}$ (or structured factors) with $T$ held fixed
2. Align channel state labellings
3. Update the shared $T$ from stacked mode-3 targets $C_{\mathrm{hat}}^{(n)} \approx O^{(n)} T$

They differ only in the **block solvers** used for $O$ and $T$.

#### PINV_BCD_CPD

- **O block:** mode-2 ALS with $A=\mathrm{Form2}(O,T,\pi)$, $C=OT$
- **T block:** closed-form stacked pseudoinverse $T \leftarrow \mathrm{pinv}(O_{\mathrm{stack}})\,C_{\mathrm{stack}}$
- Optional λ_T Tikhonov shrink toward $I_K$, optional Nesterov momentum

Main hard-coupled baseline. Fast $T$ step; can be unstable when emissions
overlap (low emission spread).

#### NNLS_BCD_CPD

Same skeleton as `PINV_BCD_CPD`, but **T** is solved with **column-wise
nonnegative least squares** before projecting to a stochastic matrix.
Enforces nonnegativity in the least-squares step itself (stricter than
“pinv then clip”).

#### Mirror_BCD_CPD

Same hard shared-$T$ BCD idea, but **O** and **T** updates mix a least-squares
proposal with **mirror descent (exponentiated gradient)** on the probability
simplex. Stays on simplex constraints by construction; `ls_weight` blends
LS vs mirror steps.

#### Structured_BCD_CPD

Hardest structural form of the CPD:

$$
A = B G,\qquad B = O,\qquad C = B H
$$

with $G = \mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1}$ and $H = T$.
Per channel: α-blend modes 1 and 3 toward that structure, then a mode-2 block
for $B$; then stacked **NNLS** for shared $T$.

### BaumWelch

Classical EM on **discrete categorical** emissions (PMFs), not continuous PDFs
and not tensor CPD.  Three modes:

- `multistream` (default) — shared $T$ with product emissions
  $P(y_t\mid x_t)=\prod_n O^{(n)}(y_t^{(n)}\mid x_t)$.  One scaled
  forward–backward for all channels (true coupled EM).  Pure NumPy; no
  external HMM backend.  After fitting, $\pi$ is set to the stationary
  distribution of $T$ (matches the stationary JPT / CPD evaluation).
- `independent` — one univariate HMM per channel, then align/average $T$
- `joint` — compound alphabet of size $D^N$ (expensive)

For `independent` / `joint` only, choose backend `hmmlearn` (default) or
`pomegranate` (`pip install 'pomegranate>=1.0'`).  Multistream ignores backend.

`multistream` is the fair classical counterpart to the coupled CPD methods.
It often matches or slightly beats CPD accuracy in mild, high-$m$ regimes,
but is typically much slower.  Prefer it over `independent` for multivariate
comparisons.

```python
from hmm_lib.solvers import BaumWelch

bw = BaumWelch(K=4, mode="multistream", max_iter=100)
result_bw = bw.fit(data, D=hmm.D)  # raw sequences, not JPTs
```

### Practical cheat sheet

| Method | Shared $T$ | Factor updates | $T$ update |
|--------|--------------|----------------|--------------|
| `UncoupledCPD` | after fit only | independent ALS | recovered from $B,C$ |
| `CoupledCPD` | soft | α-blended ALS | average of per-channel pinv |
| `Coupled_ALS_NNLS_CPD` | soft factors / hard $T$ | α-blended ALS | stacked NNLS |
| `PINV_BCD_CPD` | hard | mode-2 ALS for $O$ | stacked pinv |
| `NNLS_BCD_CPD` | hard | mode-2 ALS for $O$ | stacked NNLS |
| `Mirror_BCD_CPD` | hard | mirror + LS mix | mirror + LS mix |
| `Structured_BCD_CPD` | hard | structured $A,B,C$ | stacked NNLS |
| `BaumWelch` (`multistream`) | hard (EM) | product-emission FB | EM M-step |
| `BaumWelch` (`independent`) | after align | per-channel FB | average of aligned $T$ |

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

1×2 figure of **normalised** $\|P_{\mathrm{emp}}-P_{\mathrm{true}}\|_F$:
left varies bin count $D$ at $\sigma_n=0$; right fixes $D=30$ and varies
additive noise.  $P_{\mathrm{true}}$ is always the **clean** law
($O$ from $\sigma_{\mathrm{sig}}$ only); observations use
$\sigma_{\mathrm{eff}}=\sqrt{\sigma_{\mathrm{sig}}^2+\sigma_n^2}$, so noisy
curves should approach a bias floor rather than track $1/\sqrt{m}$ forever.
Same clean-vs-noisy protocol as `tests/sweeps/sweep_noise.py`.

```bash
python -m tests.analysis.jpt_vs_samples
python -m tests.analysis.jpt_vs_samples \
  --D-values 10 20 30 50 100 200 \
  --noise-values 0 0.25 0.5 1.0 2.0 \
  --m-min 100 --m-max 100000000 --n-points 20
```

Output: `tests/output/analysis/jpt_vs_samples.png`.

## HMM data overview (`hmm_data_overview`)

Schematic multichannel figure (emission PDFs | observation traces;
$T$ | state path). Uses ``HMM.random`` rule $T\propto I+\varepsilon|Z|$
(half-normal $Z$; default $\varepsilon=0.2$); $m=1000$; observations
coloured by emitting state.

```bash
python -m tests.analysis.hmm_data_overview
```

Output: `tests/output/analysis/hmm_data_overview.png`.

## JPT noise tensor gallery (`jpt_noise_tensors`)

Separate figure: true + empirical JPTs across SNR (emission PDFs |
volumetric 3-D | mode-1 unfolding).  Default SNR grid
``100, 10, 1, 0.5, 0.1`` (+ noiseless); ``m=10^6``.

```bash
python -m tests.analysis.jpt_noise_tensors
python -m tests.analysis.jpt_noise_tensors --m 2000000 --snr-values 100 10 1 0.5 0.1
```

Output: `tests/output/analysis/jpt_noise_tensors.png`.

Walkthrough (HMM data + samples + gallery + recovery):
[`tests/analysis/nb_jpt_samples_and_noise.ipynb`](tests/analysis/nb_jpt_samples_and_noise.ipynb).

## Noise recovery (`jpt_noise_recovery`)

Same clean-\(O\) protocol, but ask whether **sharpening** the empirical
JPT (or denoising continuous \(y\) before binning) gets closer to the
clean tensor. Additive noise already flattens JPTs — these methods try
to restore peakedness / piecewise means (opposite of Dirichlet smoothing).

Shared helpers: `hmm_lib.utils.emissions.continuous`,
`hmm_lib.utils.jpt.sharpen`, `hmm_lib.utils.emissions.denoise`.

```bash
python -m tests.analysis.jpt_noise_recovery
python -m tests.analysis.jpt_noise_recovery --m 2000000 --n-trials 5
```

Output: `tests/output/analysis/jpt_noise_recovery.png` (1×2: tensor
post-process | data pre-process vs SNR).

Background: [JPT sampling floor](docs/theory/jpt.md#sampling-floor-and-convergence),
[Form-2 CPD / $\lambda=\pi$](docs/theory/cpd.md),
[`docs/permutation_matching.md`](docs/permutation_matching.md)
(cross-channel $T$ alignment: brute / QAP / spectral / Hungarian).
Bibliography: [`docs/references.md`](docs/references.md).

## Other analysis & sweeps

```bash
python -m tests.analysis.benchmark_many_seeds --n-trials 100
python -m tests.sweeps.sweep_spread_lambda --spread-min 0.8 --spread-max 1.6 --runs 10
python -m tests.sweeps.sweep_emission_spread
python -m tests.sweeps.sweep_noise
python -m tests.sweeps.sweep_lambda_T
# Optional multistream BW baseline (much slower):
python -m tests.sweeps.sweep_emission_spread --include-bw --runs 5 --m 50000
python -m tests.sweeps.sweep_samples --include-bw --bw-max-samples 100000
```

`sweep_noise` sweeps additive observation-noise variance
$\sigma_n^2 / \sigma_{\mathrm{sig}}^2 \in [0, 5]$ (20 points by default) for
continuous→bin emissions (`D=30`). Output:
`tests/output/sweeps/sweep_noise.png` and per-trial checkpoint
`tests/output/sweeps/sweep_noise.json`.

All standard sweeps checkpoint per-trial errors/times to JSON after every
trial (crash-safe `--resume`). Replot without refitting:

```bash
python -m tests.analysis.replot_sweep tests/output/sweeps/sweep_noise.json
python -m tests.sweeps.sweep_noise --replot-from tests/output/sweeps/sweep_noise.json
```

Run from the repository root (`pip install -e .` recommended). Scripts under
`tests/` bootstrap `sys.path` via `tests/_bootstrap.py`. Notebooks do the same
before `from tests...` so kernels started under `tests/analysis/` etc. work.

## Overnight batch (~12–18 hours full at m=1e6 / 10 runs; ~half per phase)

```bash
bash tests/run_overnight.sh --list
bash tests/run_overnight.sh --phase 1          # today
bash tests/run_overnight.sh --phase 2          # tomorrow
# or detached:
nohup bash tests/run_overnight.sh --phase 1 >> tests/output/overnight/nohup.log 2>&1 &
```

`--phase 1`: states, emissions, epsilon, emission_spread, noise, lambda_T  
`--phase 2`: samples, channels, hard_variants, spread_lambda,
spread_lambda_structured, alpha_lambda_structured  

Defaults: **m=1e6**, **10 runs**, **20 grid points**. Append more trials later
with `RUNS=20 … --resume`. Or pick jobs: `--only noise,states`.

Browse saved runs (JSON + fit NPZs)::

```bash
.venv/bin/streamlit run tests/analysis/sweep_explorer.py
```
