# Hidden Markov Models

Code: [`hmm_lib/core/hmm.py`](../../hmm_lib/core/hmm.py).

Background: ([Norris, 1998](../references.md#ref-norris1998));
multistream EM:
([Baggenstoss, 2001](../references.md#ref-baggenstoss2001));
coupled CPD learning:
([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).

## What is an HMM?

A **Hidden Markov Model** is a generative model for sequential data with:

1. a latent (unobserved) Markov chain $X_1,X_2,\ldots$, and
2. observations $Y_t$ emitted conditionally on $X_t$.

Given the current state, the next state depends only on the present
(Markov property), and the observation depends only on the current state
(conditional independence of emissions given the chain).

## Multivariate discrete HMM (this library)

This project uses a **multivariate** discrete HMM: **one shared hidden
chain**, **$N$ observation channels** with independent emissions given
the state.

$$
\begin{aligned}
X_t &\in \{1,\ldots,K\}, \\
Y_t^{(n)} &\in \{1,\ldots,D\},
\quad n=1,\ldots,N.
\end{aligned}
$$

### Parameters

| Parameter | Constraint | Probabilistic meaning |
|-----------|------------|------------------------|
| $T\in\mathbb{R}^{K\times K}$ | column-stochastic | $T_{ij}=P(X_{t+1}=i\mid X_t=j)$ |
| $O^{(n)}\in\mathbb{R}^{D\times K}$ | column-stochastic | $O^{(n)}_{dk}=P(Y_t^{(n)}=d\mid X_t=k)$ |
| $\pi\in\mathbb{R}^{K}$ | probability vector | $P(X_t=k)=\pi_k$ (stationary) |

Dynamics use the **right-eigenvector / column-stochastic** convention
($T$ acts on the left of the column vector $\pi$):

$$
\pi = T\pi,\qquad \mathbf{1}^\top\pi = 1.
$$

In code, $\pi$ is obtained from `HMM.random` / `from_matrices` as the
stationary distribution of $T$ (unless supplied explicitly).

> **Paper note.**
> [Brinkmann et al., 2025](../references.md#ref-brinkmann2025) defines the
> same column-stochastic $T$ and the matching Form-2 map
> (with $T\pi$ and $T^\top$), but in a few places writes the
> **row**-stochastic stationary identity $\pi^\top T=\pi^\top$.
> With this library’s $T$, that identity is incorrect; use $\pi=T\pi$.
> Implementations and experiments follow $\pi=T\pi$
> (`T @ pi`), not the printed row-vector equation.

### Generative assumptions

1. **Shared chain.** All channels share the same $X_{1:m}$.
2. **Conditional independence across channels.** Given $X_t=k$,

$$
P\bigl(Y_t^{(1)},\ldots,Y_t^{(N)}\mid X_t=k\bigr)
=
\prod_{n=1}^{N}
O^{(n)}\bigl(Y_t^{(n)}\mid k\bigr).
$$

3. **Emission independence across time** given the chain (standard HMM).

These are exactly the assumptions used by the multistream Baum–Welch mode
and by the coupled CPD methods (shared $T$, per-channel $O^{(n)}$).

## Joint distribution of a short window

For a single channel, the three-step joint over consecutive observations
is the [JPT](jpt.md). Conditioning on the middle state $X_t=k$ gives

$$
\begin{aligned}
&P(Y_{t-1}=a,\, Y_t=b,\, Y_{t+1}=c) \\
&\quad=
\sum_{k=1}^{K}
\pi_k\,
P(Y_{t-1}=a\mid X_t=k)\,
O[b,k]\,
P(Y_{t+1}=c\mid X_t=k).
\end{aligned}
$$

The backward/forward one-step conditionals are encoded by the Form-2 CPD
factors $A$ and $C=OT$; see [CPD](cpd.md).

## Synthetic generation knobs

`HMM.random(K, D, N, epsilon=…, emission_spread=…)` builds a random model:

$$
T = \psi\bigl(I_K + \varepsilon\, |Z|\bigr),
\qquad Z_{ij}\sim\mathcal{N}(0,1),
$$

where $\psi$ is column-stochastic projection. Smaller $\varepsilon$
means stickier self-transitions (slower mixing). Half-normal $|Z|$ has
heavier tails than $\mathrm{Unif}[0,1]$, so self-loops differ more across
states after normalisation.

Emissions are Gaussian-like bumps on $\{1,\ldots,D\}$, with
`emission_spread` controlling bump separation. Higher spread $\Rightarrow$
more identifiable states; low spread is the hard regime where coupling
$T$ across channels helps most.

## Sampling

```python
from hmm_lib import HMM, sample_hmm

hmm = HMM.random(K=4, D=30, N=5, epsilon=0.1, emission_spread=2.0)
data = sample_hmm(hmm, m=100_000)   # list of N arrays, each length m
```

`sample_hmm` draws one shared state sequence and independent emissions per
channel. Analytical ground-truth JPTs are available via
`hmm.true_jpt(n)` (same as Form-2 reconstruction).

## Learning problem (high level)

Given multi-channel sequences (or their empirical JPTs), recover
$(\hat T, \{\hat O^{(n)}\}, \hat\pi)$ up to a global state permutation.
This library offers:

- **CPD / BCD family** — fit third-order moments (JPTs) with shared-$T$
  structure of varying hardness ([solvers](../solvers/overview.md));
- **Baum–Welch** — maximize sequence likelihood under the product-emission
  HMM ([details](../solvers/baum_welch.md)).

Next: [Joint probability tensors](jpt.md).
