# Hidden Markov Models

**One shared hidden Markov chain, $N$ categorical observation channels.**
That is the generative model this library learns. Everything else—JPTs,
CPD factors, soft/hard coupling, Baum–Welch—is machinery for recovering
the parameters $(T,\{O^{(n)}\},\pi)$ from data.

Code: [`hmm_lib/core/hmm/`](../../hmm_lib/core/hmm/).

Background: ([Norris, 1998](../references.md#ref-norris1998));
multistream EM ([Baggenstoss, 2001](../references.md#ref-baggenstoss2001));
coupled CPD learning ([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).

---

## The model in one glance

```math
\begin{aligned}
X_t &\in \{1,\ldots,K\}
&&\text{hidden state (shared across channels)}, \\
Y_t^{(n)} &\in \{1,\ldots,D\}
&&\text{observation on channel }n=1,\ldots,N.
\end{aligned}
```

| Parameter | Shape | Constraint | Meaning |
|-----------|-------|------------|---------|
| $T$ | $K\times K$ | column-stochastic | $`T_{ij}=P(X_{t+1}=i\mid X_t=j)`$ |
| $O^{(n)}$ | $D\times K$ | column-stochastic | $`O^{(n)}_{dk}=P(Y_t^{(n)}=d\mid X_t=k)`$ |
| $\pi$ | $K$ | probability vector | stationary law of $`X_t`$ |

Dynamics use the **column-stochastic / right-eigenvector** convention:

```math
\pi = T\pi,\qquad \mathbf{1}^\top\pi = 1.
```

In NumPy this is `T @ pi`. Stationarity is how the library obtains $\pi$
from $T$ unless an explicit $\pi$ is supplied.

> **Paper note.** Brinkmann et al. (2025) define the same column-stochastic
> $T$ and Form-2 map, but a few places print the row-stochastic identity
> $\pi^\top T=\pi^\top$. With this library’s $T$, use $\pi=T\pi$ only.

---

## Why this model

A classical univariate HMM has one emission matrix $O$. Here there are
**$N$ views** of the same latent dynamics. That structure is the reason
coupled CPD / BCD methods exist: channels share $T$ and $\pi$, but each
has its own $O^{(n)}$. When single-channel emissions are ambiguous
(overlapping columns), other channels can still constrain the shared
chain.

The learning problem is: given multi-channel sequences
$`Y_{1:m}^{(1)},\ldots,Y_{1:m}^{(N)}`$ (or their empirical JPTs), recover
$(\hat T,\{\hat O^{(n)}\},\hat\pi)$ **up to a global state permutation**.

Two families of methods:

| Family | Input | Criterion |
|--------|-------|-----------|
| CPD / BCD | empirical JPTs $^{(m)}\underline{\mathbf{P}}^{(n)}$ | reconstruct third-order moments under HMM structure |
| Baum–Welch | raw sequences | maximise $`P(Y_{1:m}^{(1:N)})`$ |

See [solvers overview](../solvers/overview.md).

---

## Generative assumptions

1. **Markov chain.** $`P(X_{t+1}\mid X_{1:t})=P(X_{t+1}\mid X_t)`$, governed by $T$.
2. **Shared chain.** All channels observe the same $`X_{1:m}`$.
3. **Emission conditional independence across channels.** Given $`X_t=k`$,

```math
P\bigl(Y_t^{(1)},\ldots,Y_t^{(N)}\mid X_t=k\bigr)
=
\prod_{n=1}^{N}
O^{(n)}\bigl(Y_t^{(n)}\mid k\bigr).
```

4. **Emission conditional independence across time** given the chain
   (standard HMM).

These are exactly the assumptions used by multistream Baum–Welch and by
coupled CPD methods.

---

## Short-window joints and CPD

For one channel, three consecutive observations have joint law

```math
P_{abc}
=
P(Y_{t-1}=a,\, Y_t=b,\, Y_{t+1}=c).
```

Conditioning on the middle state $`X_t=k`$ and using conditional
independence of the three observations given $`X_t`$ yields

```math
\begin{aligned}
&P(Y_{t-1}=a,\, Y_t=b,\, Y_{t+1}=c) \\
&\quad=
\sum_{k=1}^{K}
\pi_k\,
P(Y_{t-1}=a\mid X_t=k)\,
O[b,k]\,
P(Y_{t+1}=c\mid X_t=k).
\end{aligned}
```

That sum is a **weighted rank-$K$ CPD** of the [JPT](jpt.md). The
backward / forward conditionals become Form-2 factors $A$ and $C=OT$;
see [CPD](cpd.md).

---

## Synthetic generation

`HMM.random(K, D, N, epsilon=…, emission_spread=…)` builds a random model.

### Transitions

```math
T = \psi\bigl(I_K + \varepsilon\, |Z|\bigr),
\qquad Z_{ij}\sim\mathcal{N}(0,1),
```

where $\psi$ is column-stochastic projection. Smaller $\varepsilon$ means
stickier self-transitions (slower mixing). Half-normal $|Z|$ produces
heavier-tailed off-diagonals than $\mathrm{Unif}[0,1]$, so self-loop
strengths differ more across states after normalisation.

### Emissions

Discrete columns are Gaussian-like bumps on $\{1,\ldots,D\}$. The knob
`emission_spread` narrows those bumps around evenly spaced centres
(higher spread ⇒ more identifiable states). Centres and widths are
**jittered** per state and channel, and the width saturates once
`emission_spread` $\ge D/K$; see
[emission geometry](emission_difficulty.md). Continuous constructions
expose means $`\{\mu_k\}`$ and signal width $`\sigma_{\mathrm{sig}}`$ directly;
see [emission geometry](emission_difficulty.md).

### Sampling

```python
from hmm_lib import HMM, sample_hmm

hmm = HMM.random(K=4, D=30, N=5, epsilon=0.1, emission_spread=2.0)
data = sample_hmm(hmm, m=100_000)   # list of N arrays, each length m
```

`sample_hmm` draws one shared state path and independent emissions per
channel. Analytical JPTs: `hmm.true_jpt(n)` (Form-2 reconstruction).

---

## Identifiability up to permutation

State labels are arbitrary. Write a relabelling as a length-$K$ vector
$\mathrm{perm}$ (0-based) and its matrix $P$ with
$`P[i,\mathrm{perm}[i]]=1`$ (`perm_to_matrix`). The equivalent model is

```math
T\mapsto P\,T\,P^\top,
\qquad
O^{(n)}\mapsto O^{(n)}P^\top,
\qquad
\pi\mapsto P\pi,
```

i.e. entrywise $`T[i,j]\mapsto T[\mathrm{perm}[i],\mathrm{perm}[j]]`$,
$`O^{(n)}[:,j]\mapsto O^{(n)}[:,\mathrm{perm}[j]]`$, and
$`\pi_i\mapsto\pi_{\mathrm{perm}[i]}`$ — exactly what
`apply_perm_to_params` does. Note $O^{(n)}P^\top$ (not $O^{(n)}P$) and
$P\pi$ (not $P^\top\pi$): those are the transposes that keep the orbit
consistent, so stationarity survives,
$`(PTP^\top)(P\pi)=PT\pi=P\pi`$.

Evaluation therefore **aligns** estimates to ground truth before
reporting errors
([permutation matching](../solvers/permutation_matching.md),
[norms](../math/norms.md)).

---

## Where to go next

| Topic | Page |
|-------|------|
| Symbols | [Notation](notation.md) |
| Emission difficulty | [Emission geometry](emission_difficulty.md) |
| Moment tensors | [JPT](jpt.md) |
| Factorisation | [CPD](cpd.md) |
| Algorithms | [Solvers](../solvers/overview.md) |
