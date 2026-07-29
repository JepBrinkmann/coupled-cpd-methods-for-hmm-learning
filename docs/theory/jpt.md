# Joint Probability Tensors (JPTs)

**The third-order joint of three consecutive observations** is the moment
that connects HMMs to CPD. Estimate it by counting overlapping triples;
decompose it to recover $(O,T,\pi)$.

Code: [`hmm_lib/core/jpt.py`](../../hmm_lib/core/jpt.py).

---

## Definition

On one channel,

```math
P_{abc}
=
P(Y_{t-1}=a,\, Y_t=b,\, Y_{t+1}=c),
\qquad
a,b,c\in\{1,\ldots,D\}.
```

So $P\in\mathbb{R}^{D\times D\times D}$ is a probability mass function
over overlapping triples—a **moment of the observation process**, not a
free parameter of the HMM.

With $N$ channels there is one tensor per channel
$P^{(1)},\ldots,P^{(N)}$. Under the multivariate HMM they share $T$ and
$\pi$ but each has its own $O^{(n)}$.

---

## Why JPTs matter

For a discrete HMM, consecutive triples admit an **exact** weighted
rank-$K$ CPD whose factors are functions of $(O,T,\pi)$
([Anandkumar et al., 2012](../references.md#ref-anandkumar2012);
[Brinkmann et al., 2025](../references.md#ref-brinkmann2025)). Learning
therefore reduces to:

1. form empirical tensors $\widehat{P}^{(n)}$ from length-$m$ sequences,
2. fit a structured CPD / BCD method,
3. map factors back to HMM parameters.

| Approach | Input | Optimizes |
|----------|-------|-----------|
| CPD / BCD | $\widehat{P}^{(n)}$ | tensor reconstruction under HMM structure |
| Baum–Welch | raw sequences $`Y_{1:m}^{(1:N)}`$ | sequence likelihood $`P(Y_{1:m})`$ |

CPD methods never see the full path likelihood; BW never builds a CPD.
See [CPD](cpd.md) and [solvers](../solvers/overview.md).

---

## Empirical JPT

From a length-$m$ sequence $`y_1,\ldots,y_m`$:

```math
\widehat{P}_{abc}
=
\frac{1}{m-2}
\sum_{t=2}^{m-1}
\mathbf{1}\{y_{t-1}=a,\, y_t=b,\, y_{t+1}=c\}.
```

There are $m-2$ overlapping windows. The estimator is a normalised
histogram over the $D^3$ possible triples.

```python
from hmm_lib import JPTBuilder

jpt_set = JPTBuilder.empirical_set(data, D=hmm.D)  # JPTSet
arrays = jpt_set.arrays()                          # list of (D,D,D) ndarrays
```

---

## Analytical JPT (from the HMM)

Condition on the middle state $`X_t=k`$. Under the HMM, $`Y_{t-1}`$, $`Y_t`$,
and $`Y_{t+1}`$ are conditionally independent given $`X_t`$, so

```math
P(a,b,c)
=
\sum_{k=1}^{K}
\pi_k\,
P(Y_{t-1}=a\mid X_t=k)\,
O[b,k]\,
P(Y_{t+1}=c\mid X_t=k).
```

With Form-2 factors this is the **$\pi$-weighted** CPD

```math
P[a,b,c]
=
\sum_{k=1}^{K}
\pi_k\, A[a,k]\, B[b,k]\, C[c,k]
=
[\![\pi;\, A, B, C]\!],
```

where $B=O$, $C=OT$, and $`A[a,k]=P(Y_{t-1}=a\mid X_t=k)`$ via Bayes
([CPD — Form 2](cpd.md)). The weight $\lambda=\pi$ is required for $P$
to be a probability tensor that sums to $1$.

```python
P_true = hmm.true_jpt(n=0)
# equivalent:
P_true = JPTBuilder.analytical_set_from_hmm(hmm).arrays()[0]
```

---

## Sampling floor and convergence

As $m\to\infty$, $\widehat{P}^{(m)}\to P$ almost surely (ergodic LLN on
the Markov chain; cf. [Norris, 1998](../references.md#ref-norris1998)).
For finite $m$ the **sampling floor**

```math
\mathrm{floor}
=
\frac{\|\widehat{P}^{(m)} - P\|_F}{\|P\|_F}
```

is positive and typically decreases like $O(m^{-1/2})$ in relative
Frobenius error ([norms](../math/norms.md)).

### Empirical scaling vs alphabet size $D$

Under the continuous→bin protocol of
[`tests/analysis/jpt_vs_samples.py`](../../tests/analysis/jpt_vs_samples.py)
($K{=}4$, $\epsilon{=}0.1$, $\sigma_{\mathrm{sig}}{=}0.125$, $\sigma_n{=}0$),
the left panel of `jpt_vs_samples.png` collapses to

```math
\varepsilon_{\mathrm{JPT}}(m,D)
=
\frac{\|\widehat{P}^{(m)}-P\|_F}{\|P\|_F}
\;\approx\;
C\,\frac{D^{3/2}}{\sqrt{m}},
\qquad
C\approx 0.3.
```

So $\varepsilon$ and a saturation **tolerance** $\tau$ are the **same
quantity** (relative Frobenius JPT error): $\varepsilon(m,D)$ is the
predicted floor at the current $(m,D)$; $\tau$ is the threshold you choose
for “good enough.”

Invert for the sample size that reaches tolerance $\tau$:

```math
m_\star(D;\tau)
\approx
\left(\frac{C\,D^{3/2}}{\tau}\right)^{\!2}
=
C^2\,\frac{D^3}{\tau^2}
\approx
0.09\,\frac{D^3}{\tau^2}.
```

Default $\tau{=}0.1$ (10% relative JPT error) gives the rule of thumb
$m_\star\approx 9\,D^3$:

| $D$ | $D^3$ | $m_\star(\tau{=}0.1)$ | $\varepsilon$ at $m{=}10^6$ |
|----:|------:|----------------------:|---------------------------:|
| 10 | $10^3$ | $9\times 10^3$ | $\approx 0.01$ |
| 20 | $8\times 10^3$ | $7\times 10^4$ | $\approx 0.03$ |
| 30 | $2.7\times 10^4$ | $2\times 10^5$ | $\approx 0.05$ |
| 50 | $1.25\times 10^5$ | $1\times 10^6$ | $\approx 0.11$ |
| 100 | $10^6$ | $9\times 10^6$ | $\approx 0.30$ |
| 150 | $3.4\times 10^6$ | $3\times 10^7$ | $\approx 0.55$ |
| 200 | $8\times 10^6$ | $7\times 10^7$ | $\approx 0.85$ |

**CPD note.** A large raw floor does **not** imply the same HMM parameter
error: rank-$K$ CPD / BCD can sit below $\varepsilon_{\mathrm{JPT}}$ by
denoising $\widehat{P}$ (see convergence plots below). Uncoupled fits
suffer more when $m\ll m_\star$ because each channel’s factors see a
different noisy tensor. Interactive explorer:
[`notebooks/experiments/jpt_sampling_and_noise.ipynb`](../../notebooks/experiments/jpt_sampling_and_noise.ipynb).

### How to read demo convergence plots

Solvers log the HMM JPT from current parameters via
`reconstruct_jpt_from_OTpi` (always $\lambda=\pi$, Form-2 $A$). Demo
plots use

```math
\frac{\sum_n \|P_{\mathrm{ref}}^{(n)} - P_{\mathrm{rec}}^{(n)}\|_F}
     {\sum_n \|P_{\mathrm{ref}}^{(n)}\|_F}
```

in a $2\times 1$ grid (`plot_jpt_convergence_normalized`):

| Panel | $`P_{\mathrm{ref}}`$ | What a good fit looks like |
|-------|--------------------|----------------------------|
| **Top** | true $P$ | Curves **below** the dashed floor: structured denoising |
| **Bottom** | empirical $\widehat{P}^{(m)}$ | Curves **at** the dashed floor: residual ≈ sampling noise |

Interpretation:

- Bottom residual ≈ floor means the fit matched $\widehat{P}$ as well as
  any true-$P$ reference could — **good**.
- Top residual **below** the floor means the rank-$K$ HMM reconstruction
  sits closer to $P$ than $\widehat{P}^{(m)}$ does (denoising). That does
  **not** contradict fitting the empirical tensor.

ALS may use column-norm weights $`\lambda_{\mathrm{ALS}}`$ internally;
logged curves use stationary $\pi$ and Form-2 $A$. Compare conventions
carefully ([CPD — ALS bookkeeping](cpd.md#als-bookkeeping-vs-logged-hmm-jpt)).

| Item | Location |
|------|----------|
| HMM JPT | `reconstruct_jpt_from_OTpi` |
| Normalised mismatch | `normalized_jpt_mismatch` |
| Figure helper | `plot_jpt_convergence_normalized` |
| Demo | `tests/demos/test_pipeline.py` |

### Observation noise (bias floor)

If sequences are generated with extra observation noise
$`\sigma_n>0`$ while scoring uses a clean emission law, $\widehat{P}$
converges to a **misspecified** limit. The gap to the clean $P$ does not
vanish as $m\to\infty$ (a **bias floor**). See
[emission geometry](emission_difficulty.md).

---

## Types in code

| Class | Role |
|-------|------|
| `JPT` | One channel: `.P`, `.kind`, optional `.m` |
| `JPTSet` | List of $N$ JPTs; `.arrays()` for solvers |
| `JPTBuilder` | Empirical / analytical factories |

`JPT.unfold(mode)` — mode-$n$ matricization
([tensor ops](../math/tensor_ops.md)).

---

## Relation to CPD (summary)

```math
\text{HMM }(T,O,\pi)
\;\xrightarrow{\text{Form 2}}\;
[\![\pi; A,B,C]\!]
\;=\;
P.
```

Next: [Canonical Polyadic Decomposition](cpd.md).
