# Emission geometry and overlap

**How hard is it to tell hidden states apart from observations?**
That difficulty is set by where emission peaks sit and how wide they
are. The dimensionless ratio $`\kappa=\sigma_{\mathrm{sig}}/\Delta\mu`$
summarises clean geometry; the Frobenius column-overlap score $\phi(O)$
reads it out from a discrete emission matrix. Coupled CPD methods matter
most when overlap is high.

Code:

- Continuous means, widths, binning:
  [`hmm_lib/utils/emissions/continuous.py`](../../hmm_lib/utils/emissions/continuous.py)
- Discrete random HMM:
  [`HMM.random`](../../hmm_lib/core/hmm/model.py)
- Overlap scores:
  [`emission_overlap_metric`](../../hmm_lib/utils/metrics/bounds.py)
  (alias `emission_overlap_score`),
  [`overlap_norm_metric`](../../hmm_lib/utils/metrics/bounds.py)

Interactive walkthrough:
[`notebooks/01_synthetic_hmm.ipynb`](../../notebooks/01_synthetic_hmm.ipynb).

---

## Generative picture

State-conditional emissions are **peaks** on a one-dimensional axis
(continuous Gaussians, or discrete categorical bumps on an alphabet of
size $D$). Two primitives define the clean law:

| Quantity | Symbol | Role |
|----------|--------|------|
| State means | $`\{\mu_k\}_{k=1}^{K}`$ | locations of the modes |
| Mean spacing | $\Delta\mu$ | typical $`|\mu_k-\mu_{k'}|`$ |
| Signal std | $`\sigma_{\mathrm{sig}}`$ | width of each clean bump |

Optional observation noise $`\sigma_n`$ widens the **sampled** law without
changing the clean scoring model $O$.

After binning, each column of $O\in\mathbb{R}^{D\times K}$ is a
discretised peak. When peaks heavily overlap, columns of $O$ look
alike, $C\approx OT$ is ill-conditioned, and recovering $T$ from a
single channel is hard—hence multichannel coupling.

```text
means {μ_k}, Δμ
σ_sig                  →  κ = σ_sig / Δμ  →  discrete O  →  φ(O)
σ_n (optional)         →  observations via σ_eff
```

---

## Dimensionless overlap ratio $\kappa$

```math
\kappa
=
\frac{\sigma_{\mathrm{sig}}}{\Delta\mu}.
```

| $\kappa$ | Geometry | Difficulty |
|----------|----------|------------|
| small | narrow bumps relative to spacing | easy (states look distinct) |
| large | wide bumps relative to spacing | hard (states look similar) |

The same $\kappa$ can arise from different pairs
$`(\Delta\mu,\sigma_{\mathrm{sig}})`$. Default continuous construction:

```math
\mu_k = \frac{k+\tfrac12}{K},
\qquad
\Delta\mu = \frac{1}{K},
\qquad
\sigma_{\mathrm{sig}} \approx \frac{1}{2K}
```

(`continuous_means`, `default_signal_std`).

---

## Observation noise

Experiments that study sensor noise keep a **clean** emission law for
scoring and generate observations from a **wider** law:

```math
\sigma_{\mathrm{eff}}
=
\sqrt{\sigma_{\mathrm{sig}}^2 + \sigma_n^2},
\qquad
\mathrm{SNR}
=
\frac{\sigma_{\mathrm{sig}}^2}{\sigma_n^2}.
```

Population $O$ and $P$ use $`\sigma_{\mathrm{sig}}`$ only. Sampled sequences
use $`\sigma_{\mathrm{eff}}`$. Consequently, as $m\to\infty$ with
$`\sigma_n>0`$, the empirical JPT converges to a misspecified limit
relative to the clean target (a **bias floor**). See [JPT](jpt.md).

An effective ratio for the data-generating width is
$`\kappa_{\mathrm{eff}}=\sigma_{\mathrm{eff}}/\Delta\mu`$. It characterises
observations; it is not substituted for $\kappa$ when reporting the
scoring model.

---

## Column-overlap score $\phi$

Given discrete $O$, let $G$ be the Gram matrix of **column cosine
similarities** ($`G_{kk}=1`$). Define

```math
\phi(O)
=
\frac{\|G-I\|_F}{\sqrt{K(K-1)}}
=
\sqrt{
\frac{1}{K(K-1)}\sum_{k\neq k'} G_{kk'}^{2}
}
\in[0,1].
```

Implemented as `overlap_norm_metric(O)`.

| $\phi$ | Interpretation |
|--------|----------------|
| $0$ | emission columns mutually orthogonal |
| $1$ | all columns identical (maximal overlap) |

$\phi=0$ is a theoretical endpoint, not something the generator reaches:
two nonnegative PMF columns are orthogonal only when their supports are
disjoint, and Gaussian bumps have full positive support on
$\{0,\ldots,D-1\}$. Expect small-but-nonzero $\phi$ even for very narrow
bumps.

A related average-cosine index is `emission_overlap_metric(O)` (alias
`emission_overlap_score`):

```math
\bar G
=
\frac{1}{K(K-1)}\sum_{k\neq k'} G_{kk'}
=
\frac{\sum_{k,k'}G_{kk'}-K}{K(K-1)}.
```

$\phi$ is the RMS of off-diagonal cosines (large pairwise overlaps
weigh more); $\bar G$ is their plain mean. Both are computed **from**
$O$; neither is a sampling parameter.

| Function | Quantity | Use |
|----------|----------|-----|
| `emission_overlap_metric` / `emission_overlap_score` | mean off-diagonal cosine $\bar G$ | simple difficulty dial; feeds `factor_emission_conditioning` |
| `overlap_norm_metric` | $\phi(O)$, RMS off-diagonal cosine | penalises a few strongly overlapping pairs |

Prefer `emission_overlap_metric` when you want one interpretable
“average confusability” number, and $\phi$ when a single bad state pair
should dominate the score. When comparing solvers across difficulty
levels, report error and runtime against the chosen overlap score of
$`O_{\mathrm{true}}`$, or against $\kappa$ when the continuous
parameterisation is used directly.

---

## Discrete generator: `emission_spread`

`HMM.random(..., emission_spread=s)` builds categorical columns shaped
like Gaussian bumps on $\{0,\ldots,D-1\}$ with base centres
$`(k+\tfrac12)\Delta`$, spacing $\Delta=D/K$, and base width

```math
\mathrm{width}_0
=
\max\!\Bigl(1,\; \frac{D}{K\cdot s}\Bigr).
```

Increasing `emission_spread` **narrows** the bumps around those
centres—the discrete analogue of decreasing $`\sigma_{\mathrm{sig}}`$ at
fixed $\Delta\mu$. Channels receive distinct random permutations of the
state columns so the $N$ views are not identical copies.

### Jitter

Centres and widths are **not** fixed. Per state and per channel,

```math
\mathrm{centre} = (k+\tfrac12)\Delta + 0.12\,\Delta\,U[-1,1],
\qquad
\mathrm{width} = \max\bigl(1,\; \mathrm{width}_0\,(1 + 0.28\,U[-1,1])\bigr),
```

so means wander by up to $\pm 12\%$ of the spacing and widths by up to
$\pm 28\%$. Bumps stay clean Gaussians (no additive shape noise), but
overlap scores vary noticeably across seeds — report medians over seeds,
not single-seed values.

### Dial saturation

Because of the $\max(1,\cdot)$, the base width bottoms out at one symbol.
Once

```math
s \;\ge\; \frac{D}{K},
```

$\mathrm{width}_0=1$ and further increases of `emission_spread` do
nothing (beyond the width jitter, itself clipped at $1$). At $D=24$,
$K=4$ that ceiling is $s=6$; sweeps above it are wasted grid points.

Below saturation the dial is essentially an inverse $\kappa$: with
$\mathrm{width}_0=D/(Ks)$ and $\Delta\mu=D/K$,

```math
\kappa
=
\frac{\mathrm{width}_0}{\Delta\mu}
=
\frac{1}{s}
\qquad (s \le D/K).
```

| `emission_spread` | Effect on bumps | Typical $\phi$ / difficulty |
|-------------------|-----------------|-----------------------------|
| small (e.g. $0.8$) | wide | high overlap |
| large (e.g. $3$) | narrow | low overlap |
| $\ge D/K$ | no further change | saturated |

Illustrative values ($K=4$, $D=24$, seed $0$): spread $0.8$ →
$\phi\approx 0.73$; spread $3.0$ → $\phi\approx 0.09$. Other seeds
differ because of the jitter above. Gallery:
`plot_emission_spread_gallery`.

Many sweeps still vary `emission_spread` for that reason. The continuous
parameterisation $`(\{\mu_k\},\sigma_{\mathrm{sig}},\sigma_n)`$ makes the
same distinctions explicit.

---

## Why this matters for solvers

From Form 2, $C=OT$. Recovering $T$ from $(B,C)\approx(O,OT)$ is a
linear inverse problem whose conditioning tracks how distinct the
columns of $O$ are. High $\phi$ (or large $\kappa$) makes single-channel
estimates of $T$ noisy; sharing $T$ across channels is then the point of
coupled / hard BCD methods ([solvers](../solvers/overview.md)).

| Goal | Use |
|------|-----|
| Place modes | $`\{\mu_k\}`$ / $\Delta\mu$ |
| Set clean width | $`\sigma_{\mathrm{sig}}`$ (or `emission_spread`, saturating at $D/K$) |
| Summarise clean geometry | $\kappa$ ($\approx 1/s$ below saturation) |
| Set sensor noise | $`\sigma_n`$ or SNR |
| Quantify column overlap of $O$ | `emission_overlap_metric` (mean cosine) or $\phi(O)$ (`overlap_norm_metric`, RMS) |
