# hmm_lib — Multivariate HMM Learning via Tensor Decomposition

A Python library for learning multivariate Hidden Markov Model parameters
from joint probability tensors (JPTs) via Canonical Polyadic Decomposition
(CPD), plus a classical Baum–Welch baseline.

## Repository layout

```
hmm_lib/                  Core library
docs/                     Theory wiki (math story behind the code)
notebooks/                Interactive tutorials (+ nb_util)
tests/                    Sweeps, demos, analysis, generated output
```

Preferred install (puts `hmm_lib` on the kernel path permanently)::

```bash
pip install -e .
```

Notebooks also self-bootstrap via `tests/_bootstrap.py` when the cwd is
somewhere under the repo (so `from notebooks...` / `from tests...` work
without a prior `PYTHONPATH`).

See [tests/README.md](tests/README.md) for sweep and analysis commands, and
[notebooks/README.md](notebooks/README.md) for Jupyter notebooks
(LaTeX math + inline plots + a PNG results gallery).

**Full documentation** (theory, solver math, API, usage) lives in
[`docs/README.md`](docs/README.md).

---

## Methods: fit × coupling

All tensor methods start from the same observation model: **N channels** share
one transition matrix $T$ and stationary $\pi$, but each channel has its
own emission matrix $O^{(n)}$. Empirical 3-way JPTs
$^{(m)}\underline{\mathbf{P}}^{(n)}$ admit a **weighted** rank-$K$ CPD

```math
^{(m)}\underline{\mathbf{P}}^{(n)}
\approx [[\lambda;\, A^{(n)}, B^{(n)}, C^{(n)}]]
= \sum_{k=1}^{K} \lambda_k\,
  A^{(n)}_{:k}\otimes B^{(n)}_{:k}\otimes C^{(n)}_{:k},
```

with $\lambda=\pi$ scaling the rank-1 terms. HMM structure:
$B^{(n)}=O^{(n)}$, $C^{(n)}\approx O^{(n)} T$, and $A^{(n)}$ the Form-2
factor built from $(O^{(n)}, T, \pi)$.

Coupled JPT solvers are a **product of two independent axes**:

| Axis | What it does | Competitive IDs |
|------|--------------|-----------------|
| **Fit block** | Update $(A,O,C)$ against the JPT | **1–4** (`als`, `struct`, `extrap`, `sync`) |
| **Coupling block** | Align channels and impose a shared $T$ | **a**, **b**, **d**, **h** (`soft`, `nnls`, `mirror`, `perm_joint`) |

Combo ID = `{fit}{coupling}` (e.g. **`1a`** = als/soft, **`4b`** = sync/nnls).
Legend form: `1a — als/soft`. Status of every block (competitive /
experimental / written off / future):
[`docs/solvers/combo_taxonomy.md`](docs/solvers/combo_taxonomy.md),
[`fit_blocks.md`](docs/solvers/fit_blocks.md),
[`coupling_blocks.md`](docs/solvers/coupling_blocks.md).

`UncoupledCPD`, `BaumWelch`, and `STDecode` stay **outside** that grid.

```
sequences / JPTs
    │
    ├─ BaumWelch ──────────────── classical EM (not a JPT tensor fit)
    ├─ STDecode ───────────────── same-time M + consensus decode (standalone)
    │
    └─ JPT-based
         ├─ UncoupledCPD ──────── CP-ALS per channel; reconcile T after fit
         │
         └─ Coupled combos ────── fit × coupling (composable registry)
              fit:     1 als | 2 struct | 3 extrap | 4 sync
              coupling: a soft | b nnls | d mirror | h perm_joint
              overnight panel: Uncoupled, 1a, 1b, 1h, 2b, 2d, 3b, 3h, 4b, 4h
```

### Competitive overnight / sweep panel

```text
Uncoupled, 1a, 1b, 1h, 2b, 2d, 3b, 3h, 4b, 4h
```

| Fit | Panel couplings | Why |
|-----|-----------------|-----|
| **1** als | `1a`, `1b`, `1h` | paper baseline + best stacked / perm_joint |
| **2** struct | `2b`, `2d` | multi-regime stability top 2 (not `2c`/`2h`) |
| **3** extrap | `3b`, `3h` | stability top 2 |
| **4** sync | `4b`, `4h` | pairwise same-time sync on $O$ |

Override with `THESIS_CP_METHODS=…`. Optional `BW_multistream` /
`STDecode` are standalones, not in that string. Legacy Coupled CPD
(**`1a`**) stays as the coupled baseline.

### Fit blocks (status)

| Status | ID / key | Short | Idea |
|--------|----------|-------|------|
| **Competitive** | **1** `cpd_als` | als | Soft CP-ALS; $\alpha$-blend $A,C$ toward Form-2 |
| **Competitive** | **2** `hybrid` | struct | Soft ALS on $A,C$, then mode-2 $O$ |
| **Competitive** | **3** `cpd_als_extrap` | extrap | ALS with Bro / Nesterov-style momentum |
| **Competitive** | **4** `sync_cpd` | sync | Fit **1** + pairwise same-time sync on $O$ |
| Experimental | `cpd_als_delay`, `bcd`, `moment_em` | … | Still constructible; not on panel |
| Written off | `joint`, `cpd_cyclic`, `form2_mm` | … | Screened; not returning |
| Future | `form2_gn`, `prox_schedule`, … | … | See [fit_blocks.md](docs/solvers/fit_blocks.md) |

### Coupling blocks (status)

| Status | ID / key | Short | Shared-$T$ step |
|--------|----------|-------|-----------------|
| **Competitive** | **a** `soft_probe` | soft | Probe average with $\rho$ momentum |
| **Competitive** | **b** `stacked_nnls` | nnls | Stacked nonnegative LS |
| **Competitive** | **d** `stacked_mirror` | mirror | LS + mirror descent |
| **Competitive** | **h** `perm_joint` | perm_joint | Alternate hard $\{P_n\}$ + NNLS |
| Experimental | **c** pinv, **f** form2, **g** consensus | … | Solid; not on current overnight panel |
| Written off | **e** manifold, `soft_perm`, `struct_T`, `em_bridge` | … | No win / fragile |
| Future | pair-consensus on $M$, … | … | See [coupling_blocks.md](docs/solvers/coupling_blocks.md) |

Default cross-channel alignment: support-size ladder on $T$ (identity →
swaps → …), then QAP only when needed for $K>8$
(`align_reference="prev_T"`).

### Legacy class names → combo IDs

Named classes are thin wrappers around the registry:

| Legacy class | Combo | Legend |
|--------------|-------|--------|
| `CoupledCPD` | **1a** | als/soft |
| `Coupled_ALS_NNLS_CPD` | **1b** | als/nnls |
| `Structured_BCD_CPD` | **2b** | struct/nnls |
| `NNLS_BCD_CPD` | `bcd+stacked_nnls` | *(experimental fit)* |
| `PINV_BCD_CPD` | `bcd+stacked_pinv` | *(experimental fit)* |
| `Mirror_BCD_CPD` | `bcd+stacked_mirror` | *(experimental fit)* |

Prefer taxonomy IDs / `make_named_solver("1b", …)` in new code and sweeps.

### UncoupledCPD

Independent CP-ALS per channel; recover $T^{(n)}$ from $B,C$ after fit;
reconcile permutations. Baseline that ignores shared-$T$ until the end.

### BaumWelch

Classical EM on discrete categorical emissions (not tensor CPD). Default
`multistream`: shared $T$, product emissions, NumPy forward–backward.
Fair classical counterpart to coupled JPT methods; usually slower.

```python
from hmm_lib.solvers import BaumWelch
bw = BaumWelch(K=4, mode="multistream", max_iter=100)
result_bw = bw.fit(data, D=hmm.D)  # sequences, not JPTs
```

### Practical cheat sheet

| Method | Fit | Coupling | Shared $T$ |
|--------|-----|----------|------------|
| `Uncoupled` | als (per ch.) | *(post-hoc)* | after fit |
| **1a** | als | soft | soft average of probes |
| **1b** | als | nnls | hard stacked NNLS |
| **1h** | als | perm_joint | alternate hard align + NNLS |
| **2b** | struct | nnls | hard stacked NNLS |
| **2d** | struct | mirror | LS + mirror |
| **3b** | extrap | nnls | hard stacked NNLS |
| **3h** | extrap | perm_joint | alternate hard align + NNLS |
| **4b** | sync | nnls | sync $O$ + stacked NNLS |
| **4h** | sync | perm_joint | sync $O$ + perm_joint |
| `BW_multistream` | *(EM)* | *(EM)* | EM M-step |

---

## Quick start

```python
from hmm_lib import HMM, sample_hmm, JPTBuilder
from hmm_lib.solvers import UncoupledCPD, BaumWelch
from hmm_lib.solvers.coupled.registry import make_named_solver
from hmm_lib.utils import hmm_error

hmm = HMM.random(K=4, D=30, N=5, epsilon=0.1)
data = sample_hmm(hmm, m=100_000)
jpts = JPTBuilder.empirical_set(data, D=hmm.D).arrays()

# Taxonomy IDs (preferred)
r_1a = make_named_solver("1a", K=4).fit(jpts)   # legacy Coupled / als/soft
r_1b = make_named_solver("1b", K=4).fit(jpts)   # als/nnls
r_4b = make_named_solver("4b", K=4).fit(jpts, cross_pairs=…)  # sync/nnls
r_u  = UncoupledCPD(K=4).fit(jpts)
r_bw = BaumWelch(K=4, mode="multistream").fit(data, D=hmm.D)

print(hmm_error(hmm, r_1b))
```

Legacy classes (`CoupledCPD`, `Structured_BCD_CPD`, …) still work as aliases of
the same combos.

## Demo pipeline

Compare the competitive panel on one synthetic HMM and save diagnostic plots:

```bash
python tests/demos/test_pipeline.py --save
# CPD only (skip BW):
python tests/demos/test_pipeline.py --save --m-baum-welch 0
# Multistream + independent BW:
python tests/demos/test_pipeline.py --save --bw-mode both
```

Panel: `Uncoupled`, `1a`–`1h`, `2b`/`2d`, `3b`/`3h`, `4b`/`4h` (via
`THESIS_CP_METHODS` / demo defaults), optional BW. Interactive twin:
`tests/demos/demo_pipeline.ipynb`.

Default `--bw-mode multistream` uses the same sample budget as `-m`.
Pass `--hard-warm-start` to initialize hard stacked fits from the `1a` fit.

## JPT vs sample size (`jpt_vs_samples`)

1×2 figure of **normalised**
$\|{}^{(m)}\underline{\mathbf{P}}-{}^{\infty}\underline{\mathbf{P}}\|_F$:
left varies bin count $D$ at $\sigma_n=0$; right fixes $D=30$ and varies
additive noise.  $^{\infty}\underline{\mathbf{P}}$ is always the **clean**
law ($O$ from $\sigma_{\mathrm{sig}}$ only); observations use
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

Output: `tests/output/plots/analysis/jpt_vs_samples.png`.

## HMM data overview (`hmm_data_overview`)

Schematic multichannel figure (emission PDFs | observation traces;
$T$ | state path). Uses ``HMM.random`` rule $T\propto I+\varepsilon|Z|$
(half-normal $Z$; default $\varepsilon=0.2$); $m=1000$; observations
coloured by emitting state.

```bash
python -m tests.analysis.hmm_data_overview
```

Output: `tests/output/plots/analysis/hmm_data_overview.png`.

## JPT noise tensor gallery (`jpt_noise_tensors`)

Separate figure: true + empirical JPTs across SNR (emission PDFs |
volumetric 3-D | mode-1 unfolding).  Default SNR grid
``100, 10, 1, 0.5, 0.1`` (+ noiseless); ``m=10^6``.

```bash
python -m tests.analysis.jpt_noise_tensors
python -m tests.analysis.jpt_noise_tensors --m 2000000 --snr-values 100 50 10 5 1 0.5 0.1
```

Output: `tests/output/plots/analysis/jpt_noise_tensors.png`.

Walkthrough (HMM data + samples + gallery + recovery):
[`notebooks/experiments/jpt_sampling_and_noise.ipynb`](notebooks/experiments/jpt_sampling_and_noise.ipynb).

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

Output: `tests/output/plots/analysis/jpt_noise_recovery.png` (1×2: tensor
post-process | data pre-process vs SNR).

Background: [JPT sampling floor](docs/theory/jpt.md#sampling-floor-and-convergence),
[Form-2 CPD / $\lambda=\pi$](docs/theory/cpd.md),
[`docs/solvers/permutation_matching.md`](docs/solvers/permutation_matching.md)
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
`tests/output/plots/sweeps/sweep_noise.pdf` and per-trial checkpoint
`tests/output/data/sweeps/sweep_noise.json`.

All standard sweeps checkpoint per-trial errors/times to JSON after every
trial (crash-safe `--resume`). Replot without refitting:

```bash
python -m tests.analysis.replot_sweep tests/output/data/sweeps/sweep_noise.json
python -m tests.sweeps.sweep_noise --replot-from tests/output/data/sweeps/sweep_noise.json
```

Run from the repository root (`pip install -e .` recommended). Scripts under
`tests/` bootstrap `sys.path` via `tests/_bootstrap.py`. Notebooks do the same
before `from tests...` so kernels started under `tests/analysis/` etc. work.

## Overnight batch (~12–18 hours full at m=1e6 / 10 runs; ~half per phase)

```bash
bash tests/overnight/run_overnight.sh --list
bash tests/overnight/run_overnight.sh --phase 1          # today
bash tests/overnight/run_overnight.sh --phase 2          # tomorrow
# or detached:
nohup bash tests/overnight/run_overnight.sh --phase 1 >> tests/output/data/overnight/nohup.log 2>&1 &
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
