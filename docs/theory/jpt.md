# Joint Probability Tensors (JPTs)

**The third-order joint of three consecutive observations** is the moment
that connects HMMs to CPD. Estimate it by counting overlapping triples;
decompose it to recover $(O,T,\pi)$.

**Notation.** Tensors are always **bold and underlined**. Channel is a
right superscript; alphabet indices are subscripts; provenance (empirical /
population / fitted) is a **left** superscript. Bare
$\underline{\mathbf{P}}^{(n)}$ means empirical. Full table:
[notation](notation.md#joint-probability-tensors).

Code: [`hmm_lib/core/jpt/`](../../hmm_lib/core/jpt/)
(tensor, builders and `unfold` live in
[`tensor.py`](../../hmm_lib/core/jpt/tensor.py)).

---

## Definition

On channel $n$,

```math
\underline{\mathbf{P}}_{a,b,c}^{(n)}
=
P\!\bigl(
Y_{t-1}^{(n)}=a,\,
Y_t^{(n)}=b,\,
Y_{t+1}^{(n)}=c
\bigr),
\qquad
a,b,c\in\{1,\ldots,D\}.
```

So $\underline{\mathbf{P}}^{(n)}\in\mathbb{R}^{D\times D\times D}$ is a
probability mass function over overlapping triples—a **moment of the
observation process**, not a free parameter of the HMM.

With $N$ channels there is one tensor per channel
$\underline{\mathbf{P}}^{(1)},\ldots,\underline{\mathbf{P}}^{(N)}$. Under
the multivariate HMM they share $T$ and $\pi$ but each has its own
$O^{(n)}$.

---

## Why JPTs matter

For a discrete HMM, consecutive triples admit an **exact** weighted
rank-$K$ CPD whose factors are functions of $(O,T,\pi)$
([Anandkumar et al., 2012](../references.md#ref-anandkumar2012);
[Brinkmann et al., 2025](../references.md#ref-brinkmann2025)). Learning
therefore reduces to:

1. form empirical tensors $^{(m)}\underline{\mathbf{P}}^{(n)}$ from
   length-$m$ sequences,
2. fit a structured CPD / BCD method,
3. map factors back to HMM parameters and rebuild
   $\widehat{\underline{\mathbf{P}}}^{(n)}$.

| Approach | Input | Optimizes |
|----------|-------|-----------|
| CPD / BCD | $^{(m)}\underline{\mathbf{P}}^{(n)}$ | tensor reconstruction under HMM structure |
| Baum–Welch | raw sequences $`Y_{1:m}^{(1:N)}`$ | sequence likelihood $`P(Y_{1:m})`$ |

CPD methods never see the full path likelihood; BW never builds a CPD.
See [CPD](cpd.md) and [solvers](../solvers/overview.md).

---

## Empirical JPT

From a length-$m$ sequence $`y_1,\ldots,y_m`$ on channel $n$:

```math
^{(m)}\underline{\mathbf{P}}_{a,b,c}^{(n)}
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

Assume $`X_{t-1}\sim\pi`$ and condition on the middle state $`X_t=k`$.
Under the HMM, $`Y_{t-1}`$, $`Y_t`$, and $`Y_{t+1}`$ are conditionally
independent given $`X_t`$, so

```math
^{\infty}\underline{\mathbf{P}}_{a,b,c}
=
\sum_{k=1}^{K}
(T\pi)_k\,
P(Y_{t-1}=a\mid X_t=k)\,
O[b,k]\,
P(Y_{t+1}=c\mid X_t=k).
```

With Form-2 factors this is the **$T\pi$-weighted** CPD

```math
^{\infty}\underline{\mathbf{P}}_{a,b,c}
=
\sum_{k=1}^{K}
(T\pi)_k\, A[a,k]\, B[b,k]\, C[c,k]
=
[\![T\pi;\, A, B, C]\!],
```

where $B=O$, $C=OT$, and $`A[a,k]=P(Y_{t-1}=a\mid X_t=k)`$ via Bayes
([CPD — Form 2](cpd.md)). The weight $\lambda=T\pi$ is required for
$^{\infty}\underline{\mathbf{P}}$ to be a probability tensor that sums to
$1$. Under stationarity — the case for every model this library builds,
since $\pi=\mathrm{stationary}(T)$ — this is simply $\lambda=\pi$, and
the rest of this page writes $\pi$ for the weights.

```python
P_inf = hmm.true_jpt(n=0)   # ∞P^{(0)}
# equivalent:
P_inf = JPTBuilder.analytical_set_from_hmm(hmm).arrays()[0]
```

---

## Sampling floor and convergence

As $m\to\infty$,
$^{(m)}\underline{\mathbf{P}}\to{}^{\infty}\underline{\mathbf{P}}$ almost
surely (ergodic LLN on the Markov chain; cf.
[Norris, 1998](../references.md#ref-norris1998)).
For finite $m$ the **sampling floor**

```math
\mathrm{floor}
=
\frac{
\|{}^{(m)}\underline{\mathbf{P}} - {}^{\infty}\underline{\mathbf{P}}\|_F
}{
\|{}^{\infty}\underline{\mathbf{P}}\|_F
}
```

is positive and typically decreases like $O(m^{-1/2})$ in relative
Frobenius error ([norms](../math/norms.md)).

### HMM manifold, sampling noise, and denoising

Three tensors appear in every CPD fit / demo plot:

| Symbol | What it is | On the HMM manifold? |
|--------|------------|----------------------|
| $^{\infty}\underline{\mathbf{P}}^{(n)}$ | Analytical JPT from the generating $(O,T,\pi)$ | **Yes** (exact) |
| $^{(m)}\underline{\mathbf{P}}^{(n)}$ | Empirical count tensor from length-$m$ data | **No** (in general) |
| $\widehat{\underline{\mathbf{P}}}^{(n)}$ | Rebuild $[[\hat\pi;\hat A,\hat B,\hat C]]$ from the **fitted** $(O,T,\pi)$ | **Yes** (by construction) |

$^{(m)}\underline{\mathbf{P}}$ is a histogram in the full $D^3$-simplex.
An HMM JPT is a thin subset of that simplex — tensors of the form
$\underline{\mathbf{P}}(\theta)=[\![\pi;A,B,C]\!]$ with Form-2 structure
([CPD](cpd.md)). Call that set the **HMM-JPT manifold** $\mathcal{M}_K$.

Finite samples put you off the manifold:

```math
^{(m)}\underline{\mathbf{P}}
\;=\;
{}^{\infty}\underline{\mathbf{P}} + E_m,
\qquad
E_m \not\in T_{{}^{\infty}\underline{\mathbf{P}}}\,\mathcal{M}_K
\quad\text{(typically)}.
```

Solvers minimise a residual against the **only** tensor they see,

```math
\theta_{\mathrm{fit}}
\;\approx\;
\arg\min_{\theta}\;
\|{}^{(m)}\underline{\mathbf{P}} - \underline{\mathbf{P}}(\theta)\|_F,
\qquad
\widehat{\underline{\mathbf{P}}}
=
\underline{\mathbf{P}}(\theta_{\mathrm{fit}})\in\mathcal{M}_K.
```

That is a **projection of $^{(m)}\underline{\mathbf{P}}$ onto
$\mathcal{M}_K$**, not an unconstrained match to
$^{(m)}\underline{\mathbf{P}}$. Because ambient dimension $D^3$ is large
and $\mathcal{M}_K$ is low-dimensional ($\sim KD+K^2$ free parameters),
most of the sampling error $E_m$ is roughly orthogonal to the manifold.
Hence a successful fit satisfies

```math
\|\widehat{\underline{\mathbf{P}}} - {}^{(m)}\underline{\mathbf{P}}\|_F
\;\approx\;
\|{}^{\infty}\underline{\mathbf{P}} - {}^{(m)}\underline{\mathbf{P}}\|_F
\;=\;
\mathrm{floor}\cdot\|{}^{\infty}\underline{\mathbf{P}}\|_F,
```

while

```math
\|\widehat{\underline{\mathbf{P}}} - {}^{\infty}\underline{\mathbf{P}}\|_F
\;\ll\;
\|\widehat{\underline{\mathbf{P}}} - {}^{(m)}\underline{\mathbf{P}}\|_F.
```

So $\widehat{\underline{\mathbf{P}}}$ is typically **closer to**
$^{\infty}\underline{\mathbf{P}}$ **than to**
$^{(m)}\underline{\mathbf{P}}$. That is structured **denoising**, not a
bug: no valid $K$-state HMM can absorb the off-manifold Monte Carlo noise
in $^{(m)}\underline{\mathbf{P}}$.

Could some other HMM $\theta^\star\neq\theta_{\mathrm{true}}$ fit
$^{(m)}\underline{\mathbf{P}}$ a little better than the truth? Yes —
that is exactly $\theta_{\mathrm{fit}}$. With finite $m$ it need not equal
$\theta_{\mathrm{true}}$. Both $\underline{\mathbf{P}}(\theta_{\mathrm{fit}})$
and $^{\infty}\underline{\mathbf{P}}$ still live on $\mathcal{M}_K$, so
both remain far closer to each other than either is to noisy
$^{(m)}\underline{\mathbf{P}}$, once recovery is good.

**Typical asymptote, not a bound.** The sampling floor is the *reference
level* the **empirical** residual
$\|\widehat{\underline{\mathbf{P}}}-{}^{(m)}\underline{\mathbf{P}}\|$
settles at when
$\widehat{\underline{\mathbf{P}}}\approx{}^{\infty}\underline{\mathbf{P}}$.
It is not a hard lower bound even there: $\theta_{\mathrm{fit}}$
minimises the empirical residual over the whole manifold, so a
better-fitting $\theta$ can absorb part of $E_m$ and push
$\|\widehat{\underline{\mathbf{P}}}-{}^{(m)}\underline{\mathbf{P}}\|$
**below** $\|{}^{\infty}\underline{\mathbf{P}}-{}^{(m)}\underline{\mathbf{P}}\|$.
The effect is small when $D^3\gg KD+K^2$, which is why the floor is a
useful eyeball reference.

It is likewise **not** a lower bound on
$\|\widehat{\underline{\mathbf{P}}}-{}^{\infty}\underline{\mathbf{P}}\|$ —
that gap can (and should) sit well below the floor.

Interactive demo:
[`notebooks/experiments/jpt_manifold_denoising.ipynb`](../../notebooks/experiments/jpt_manifold_denoising.ipynb).

### Empirical scaling vs alphabet size $D$

Under the continuous→bin protocol of
[`tests/analysis/jpt_vs_samples.py`](../../tests/analysis/jpt_vs_samples.py)
($K{=}4$, $\epsilon{=}0.1$, $\sigma_{\mathrm{sig}}{=}0.125$, $\sigma_n{=}0$),
the left panel of `jpt_vs_samples.png` collapses to

```math
\varepsilon_{\mathrm{JPT}}(m,D)
=
\frac{
\|{}^{(m)}\underline{\mathbf{P}}-{}^{\infty}\underline{\mathbf{P}}\|_F
}{
\|{}^{\infty}\underline{\mathbf{P}}\|_F
}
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
denoising $^{(m)}\underline{\mathbf{P}}$ (section above). Uncoupled fits
suffer more when $m\ll m_\star$ because each channel’s factors see a
different noisy tensor. Interactive explorers:
[`jpt_sampling_and_noise.ipynb`](../../notebooks/experiments/jpt_sampling_and_noise.ipynb),
[`jpt_manifold_denoising.ipynb`](../../notebooks/experiments/jpt_manifold_denoising.ipynb).

### How to read demo convergence plots

Solvers log $\widehat{\underline{\mathbf{P}}}$ from current parameters via
`reconstruct_jpt_from_OTpi` (always $\lambda=T\pi$ with Form-2 $A$;
solvers set $\pi=\mathrm{stationary}(T)$, so $\lambda=\pi$). Demo
plots use

```math
\frac{
\sum_n
\|\underline{\mathbf{P}}_{\mathrm{ref}}^{(n)}
 - \widehat{\underline{\mathbf{P}}}^{(n)}\|_F
}{
\sum_n \|\underline{\mathbf{P}}_{\mathrm{ref}}^{(n)}\|_F
}
```

in a $2\times 1$ grid (`plot_jpt_convergence_normalized`):

| Panel | $\underline{\mathbf{P}}_{\mathrm{ref}}$ | What a good fit looks like |
|-------|------------------------------------------|----------------------------|
| **Top** | $^{\infty}\underline{\mathbf{P}}$ | Curves **below** the dashed floor: structured denoising |
| **Bottom** | $^{(m)}\underline{\mathbf{P}}$ | Curves **at** the dashed floor: residual ≈ sampling noise |

The dashed line is the sampling floor and belongs on the **empirical**
panel (typical asymptote of
$\|\widehat{\underline{\mathbf{P}}}-{}^{(m)}\underline{\mathbf{P}}\|$ when
$\widehat{\underline{\mathbf{P}}}\approx{}^{\infty}\underline{\mathbf{P}}$).
It is a reference level, not a lower bound: the bottom curve may dip
slightly under it, and the top panel is not bounded by it at all.

Interpretation:

- Bottom residual ≈ floor means the fit matched
  $^{(m)}\underline{\mathbf{P}}$ as well as any
  $^{\infty}\underline{\mathbf{P}}$ reference could — **good**.
- Top residual **below** the floor means
  $\widehat{\underline{\mathbf{P}}}$ sits closer to
  $^{\infty}\underline{\mathbf{P}}$ than
  $^{(m)}\underline{\mathbf{P}}$ does (denoising). That does **not**
  contradict fitting the empirical tensor.

ALS may use column-norm weights $`\lambda_{\mathrm{ALS}}`$ internally;
logged curves use stationary $\pi$ and Form-2 $A$. Compare conventions
carefully ([CPD — ALS bookkeeping](cpd.md#als-bookkeeping-vs-logged-hmm-jpt)).

| Item | Location |
|------|----------|
| HMM JPT | `reconstruct_jpt_from_OTpi` |
| Normalised mismatch | `normalized_jpt_mismatch` |
| Figure helper | `plot_jpt_convergence_normalized` |
| Demo | `tests/demos/test_pipeline.py` |
| Manifold experiment | `notebooks/experiments/jpt_manifold_denoising.ipynb` |

### Observation noise (bias floor)

If sequences are generated with extra observation noise
$`\sigma_n>0`$ while scoring uses a clean emission law,
$^{(m)}\underline{\mathbf{P}}$ converges to a **misspecified** limit. The
gap to the clean $^{\infty}\underline{\mathbf{P}}$ does not vanish as
$m\to\infty$ (a **bias floor**). See
[emission geometry](emission_difficulty.md).

---

## Types in code

| Class | Role |
|-------|------|
| `JPT` | One channel: `.P`, `.kind`, optional `.m` |
| `JPTSet` | List of $N$ JPTs; `.arrays()` for solvers |
| `JPTBuilder` | Empirical / analytical factories |

`JPT.unfold(mode)` — mode-$n$ matricization
$\underline{\mathbf{P}}_{(n)}$
([tensor ops](../math/tensor_ops.md)).

---

## Relation to CPD (summary)

```math
\text{HMM }(T,O,\pi)
\;\xrightarrow{\text{Form 2}}\;
[\![\pi; A,B,C]\!]
\;=\;
{}^{\infty}\underline{\mathbf{P}}.
```

Next: [Canonical Polyadic Decomposition](cpd.md).
