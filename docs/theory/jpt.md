# Joint Probability Tensors (JPTs)

Code: [`hmm_lib/core/jpt.py`](../../hmm_lib/core/jpt.py).

## What is a JPT?

A **joint probability tensor** is the third-order distribution of three
consecutive observations on one channel:

$$
P_{abc}
=
P(Y_{t-1}=a,\, Y_t=b,\, Y_{t+1}=c),
\qquad
a,b,c\in\{1,\ldots,D\}.
$$

So $P\in\mathbb{R}^{D\times D\times D}$ is a PMF over overlapping
triples — a **moment** of the observation process, not a free parameter.

## Why JPTs?

For a discrete HMM, consecutive triples admit an exact low-rank
[CPD](cpd.md) whose factors are functions of $(O,T,\pi)$
([Anandkumar et al., 2012](../references.md#ref-anandkumar2012);
[Brinkmann et al., 2025](../references.md#ref-brinkmann2025)). Estimating
$\hat P$ and decomposing it recovers HMM parameters without classical EM
on the full sequence likelihood.

| Approach | Input | Optimizes |
|----------|-------|-----------|
| CPD / BCD solvers | empirical JPTs $\hat P^{(n)}$ | tensor reconstruction under HMM structure |
| Baum–Welch | raw sequences $Y_{1:m}^{(1:N)}$ | $P(Y_{1:m})$ under the HMM |

## Empirical JPT

From a length-$m$ sequence $y_1,\ldots,y_m$:

$$
\hat P_{abc}
=
\frac{1}{m-2}
\sum_{t=2}^{m-1}
\mathbf{1}\{y_{t-1}=a,\, y_t=b,\, y_{t+1}=c\}.
$$

```python
from hmm_lib import JPTBuilder

jpt_set = JPTBuilder.empirical_set(data, D=hmm.D)  # JPTSet
arrays = jpt_set.arrays()                          # list of (D,D,D) ndarrays
```

## Analytical JPT (from the HMM)

Conditioning on the middle state $X_t=k$:

$$
P(a,b,c)
=
\sum_{k=1}^{K}
\pi_k\,
P(Y_{t-1}=a\mid X_t=k)\,
O[b,k]\,
P(Y_{t+1}=c\mid X_t=k).
$$

With Form-2 factors this is the **$\pi$-weighted** CPD

$$
P[a,b,c]
=
\sum_{k=1}^{K}
\pi_k\, A[a,k]\, B[b,k]\, C[c,k]
=
[\![\pi;\, A, B, C]\!],
$$

where $B=O$, $C=OT$, and
$A[a,k]=P(Y_{t-1}=a\mid X_t=k)$ via Bayes
([CPD — Form 2 $A$](cpd.md#why-a-needs-bayes-rule)). The weight
$\lambda=\pi$ is required for $P$ to be a probability tensor that sums
to $1$; see [weights $\lambda=\pi$](cpd.md#weights-lambda-equals-pi).

```python
P_true = hmm.true_jpt(n=0)
# equivalent:
from hmm_lib import JPTBuilder
P_true = JPTBuilder.analytical_set_from_hmm(hmm).arrays()[0]
```

## Multivariate JPTs

With $N$ channels there is one tensor per channel
$\hat P^{(1)},\ldots,\hat P^{(N)}$. They share $T$ and $\pi$ under the
model, but each has its own $O^{(n)}$ (hence $A^{(n)},B^{(n)},C^{(n)}$).

## Sampling floor and convergence

As $m\to\infty$, $\hat P^{(m)}\to P$ almost surely (ergodic LLN on the
Markov chain; cf. [Norris, 1998](../references.md#ref-norris1998)). For
finite $m$ the **sampling floor**

$$
\mathrm{floor}
=
\frac{\|\hat P^{(m)} - P\|_F}{\|P\|_F}
$$

is positive and typically decreases like $O(m^{-1/2})$ in relative
Frobenius error ([norms](../math/norms.md)).

### How to read demo convergence plots

Solvers log the HMM JPT from current parameters via
`reconstruct_jpt_from_OTpi` (always $\lambda=\pi$, Form-2 $A$). The demo
plots

$$
\frac{\sum_n \|P_{\mathrm{ref}}^{(n)} - P_{\mathrm{rec}}^{(n)}\|_F}
     {\sum_n \|P_{\mathrm{ref}}^{(n)}\|_F}
$$

in a $2\times 1$ grid (`plot_jpt_convergence_normalized`):

| Panel | $P_{\mathrm{ref}}$ | What a good fit looks like |
|-------|--------------------|----------------------------|
| **Top** | true $P$ | Curves **below** the dashed floor: structured denoising |
| **Bottom** | empirical $\hat P^{(m)}$ | Curves **at** the dashed floor: residual $\approx$ sampling noise |

The dashed line is the floor above. Common confusion:

- Bottom residual $\approx$ floor means the fit matched $\hat P$ as well
  as any true-$P$ reference could — **good**.
- Top residual **below** the floor means the rank-$K$ HMM reconstruction
  sits closer to $P$ than $\hat P^{(m)}$ does (denoising). That does
  **not** contradict fitting the empirical tensor.

ALS may use column-norm weights $\lambda_{\mathrm{ALS}}$ internally;
logged curves use stationary $\pi$ and Form-2 $A$. Compare those
conventions carefully ([CPD](cpd.md#als-bookkeeping-vs-logged-hmm-jpt)).

| Item | Location |
|------|----------|
| HMM JPT | `reconstruct_jpt_from_OTpi` |
| Normalised mismatch | `normalized_jpt_mismatch` |
| Figure helper | `plot_jpt_convergence_normalized` |
| Demo | `tests/demos/test_pipeline.py` |

## Types in code

| Class | Role |
|-------|------|
| `JPT` | One channel: `.P`, `.kind`, optional `.m` |
| `JPTSet` | List of $N$ JPTs; `.arrays()` for solvers |
| `JPTBuilder` | Empirical / analytical factories |

`JPT.unfold(mode)` — mode-$n$ matricization
([tensor ops](../math/tensor_ops.md)).

## Relation to CPD (summary)

$$
\underbrace{\text{HMM }(T,O,\pi)}_{\text{parameters}}
\;\xrightarrow{\text{Form 2}}\;
\underbrace{[\![\pi; A,B,C]\!]}_{\text{weighted CPD}}
\;=\;
\underbrace{P}_{\text{JPT}}.
$$

Next: [Canonical Polyadic Decomposition](cpd.md).
