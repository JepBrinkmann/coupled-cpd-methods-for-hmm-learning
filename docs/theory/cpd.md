# Canonical Polyadic Decomposition (CPD)

**Every discrete-HMM joint probability tensor is exactly a weighted
rank-$K$ CPD.** Form 2 writes the factors in terms of $(O,T,\pi)$ with
weights $\lambda=T\pi$, which reduce to $\lambda=\pi$ under
stationarity. Solvers fit that structure to empirical JPTs
$^{(m)}\underline{\mathbf{P}}^{(n)}$ and map factors back to HMM
parameters (rebuild $\widehat{\underline{\mathbf{P}}}^{(n)}$).

Code: [`hmm_lib/utils/jpt/hmm_jpt.py`](../../hmm_lib/utils/jpt/hmm_jpt.py),
[`hmm_lib/utils/cpd/ops.py`](../../hmm_lib/utils/cpd/ops.py).

Background: ([Kolda & Bader, 2009](../references.md#ref-kolda2009));
HMM / moment methods
([Anandkumar et al., 2012](../references.md#ref-anandkumar2012);
[Anandkumar et al., 2014](../references.md#ref-anandkumar2014));
coupled CPD thesis
([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).

---

## Weighted CP model

```math
\underline{\mathbf{P}}
=
[\![\lambda;\, A, B, C]\!]
=
\sum_{k=1}^{K}
\lambda_k\,
A_{:k}\otimes B_{:k}\otimes C_{:k},
```

entrywise

```math
\underline{\mathbf{P}}_{a,b,c}
=
\sum_{k=1}^{K}
\lambda_k\, A[a,k]\, B[b,k]\, C[c,k].
```

| Factor | Shape | Probabilistic role (Form 2) |
|--------|-------|-----------------------------|
| $A$ | $D\times K$ | $`A[a,k]=P(Y_{t-1}=a\mid X_t=k)`$ |
| $B$ | $D\times K$ | $`B[b,k]=P(Y_t=b\mid X_t=k)=O[b,k]`$ |
| $C$ | $D\times K$ | $`C[c,k]=P(Y_{t+1}=c\mid X_t=k)=(OT)[c,k]`$ |
| $\lambda$ | $K$ | $\lambda=T\pi$: $`\lambda_k=P(X_t=k)`$ (equals $`\pi_k`$ when $\pi$ is stationary) |

Rank $K$ matches $K$ hidden states: each CP component is one state’s
contribution, weighted by the middle-state probability $`(T\pi)_k`$.

---

## Why the JPT is a CPD

The derivation **assumes $`X_{t-1}\sim\pi`$** — that is the distribution
the library’s $\pi$ carries into `true_jpt` / `from_OTpi`. Condition on
the middle hidden state $`X_t=k`$. Under the HMM,
$`Y_{t-1},Y_t,Y_{t+1}`$ are conditionally independent given $`X_t`$, so

```math
P(a,b,c)
=
\sum_{k=1}^{K}
P(X_t=k)\,
P(Y_{t-1}=a\mid X_t=k)\,
P(Y_t=b\mid X_t=k)\,
P(Y_{t+1}=c\mid X_t=k).
```

With $`X_{t-1}\sim\pi`$ the middle-state law is one step ahead,
$`P(X_t=k)=(T\pi)_k`$, so the weights are $\lambda=T\pi$. Matching
factors to conditionals gives exactly

```math
{}^{\infty}\underline{\mathbf{P}}_{a,b,c}
=
\sum_{k}
(T\pi)_k\,
A[a,k]\,
B[b,k]\,
C[c,k].
```

When $\pi$ is stationary ($T\pi=\pi$) this is the familiar
$\lambda=\pi$ form; solvers in this library always set
$\pi=\mathrm{stationary}(T)$, so the two coincide in practice.

That is the probabilistic content of Form 2. Details of the maps
$B=O$, $C=OT$, and the Bayes formula for $A$ follow.

---

## Form 2: HMM → CPD factors

Implemented by `hmm_to_cpd_factors(O, T, pi)`:

```math
\begin{aligned}
B &= O, \\
C &= O T, \\
A &= O\,\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1}, \\
\lambda &= T\pi.
\end{aligned}
```

Both $A$ and $\lambda$ are written in terms of $T\pi$ because the
derivation places $\pi$ at time $t-1$: the middle-state law is $T\pi$.
Keeping $\mathrm{diag}(T\pi)^{-1}$ is therefore not a free choice paired
with $\lambda=\pi$ — the two must use the same middle-state law.
When $\pi$ is stationary ($T\pi=\pi$), $\mathrm{diag}(T\pi)^{-1}$ equals
$\mathrm{diag}(\pi)^{-1}$ and $\lambda=\pi$, which is the case for every
model this library builds ($\pi=\mathrm{stationary}(T)$).

### Why $B=O$ and $C=OT$

```math
P(Y_t=b\mid X_t=k)=O[b,k],
```

```math
\begin{aligned}
P(Y_{t+1}=c\mid X_t=k)
&=
\sum_{j}
P(Y_{t+1}=c\mid X_{t+1}=j)\,
P(X_{t+1}=j\mid X_t=k) \\
&=
\sum_{j} O[c,j]\, T[j,k]
=
(OT)[c,k].
\end{aligned}
```

### Why $A$ needs Bayes’ rule

Time runs **forward** in $T$, but $A$ is a **backward** conditional
$`P(Y_{t-1}\mid X_t)`$. Start from the law of total probability:

```math
\begin{aligned}
P(Y_{t-1}=a\mid X_t=k)
&=
\sum_{j}
P(Y_{t-1}=a\mid X_{t-1}=j)\,
P(X_{t-1}=j\mid X_t=k) \\
&=
\sum_{j}
O[a,j]\,
P(X_{t-1}=j\mid X_t=k).
\end{aligned}
```

The backward state transition is **not** $T$ itself:

```math
\begin{aligned}
P(X_{t-1}=j\mid X_t=k)
&=
\frac{
P(X_t=k\mid X_{t-1}=j)\,
P(X_{t-1}=j)
}{
P(X_t=k)
}
=
\frac{T[k,j]\,\pi_j}{(T\pi)_k}.
\end{aligned}
```

(Under stationarity the denominator is $`\pi_k`$.) In matrix form,

```math
\bigl(P(X_{t-1}=j\mid X_t=k)\bigr)_{j,k}
=
\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1}.
```

Therefore

```math
A
=
O\,\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1},
\qquad
A[a,k]=P(Y_{t-1}=a\mid X_t=k).
```

Column $k$ of $A$ is a probability vector over symbols given middle
state $k$ (sums to $1$), just as columns of $B$ and $C$ are. **$A$ is an
emission matrix for time $t-1$, conditioned on $`X_t`$ instead of
$`X_{t-1}`$.**

### Explicit column formula

```math
\begin{aligned}
A[a,k]
&=
\frac{1}{(T\pi)_k}
\sum_{j}
O[a,j]\,\pi_j\,T[k,j] \\
&=
\frac{
\bigl[O\,\mathrm{diag}(\pi)\,T^\top\bigr]_{a,k}
}{(T\pi)_k}.
\end{aligned}
```

---

## Weights: $\lambda=T\pi$ (and $\lambda=\pi$ under stationarity)

The mixture identity forces

```math
\lambda=T\pi
\qquad\text{when $A$ stores conditionals $P(Y_{t-1}\mid X_t)$,}
```

because $\lambda_k$ must be the middle-state probability $`P(X_t=k)`$
under $`X_{t-1}\sim\pi`$. With stationary $\pi$ this is just $\pi$.

Reconstruction in code is always the **weighted** CPD:

```python
from hmm_lib.utils.jpt.hmm_jpt import reconstruct_jpt_from_OTpi
P = reconstruct_jpt_from_OTpi(O, T, pi)  # [[Tπ; A, B, C]]
```

> **Paper note.** Brinkmann et al. (2025) print Form 2 as the
> *unweighted* $[\![A,B,C]\!]$. That is an erratum: the tensor only sums
> to $1$ with weights $\lambda=T\pi$ (equivalently $\lambda=\pi$ under
> stationarity), or with those weights absorbed into a factor. See
> [references](../references.md#ref-brinkmann2025).

### Equivalent “absorbed” form ($\lambda=\mathbf{1}$)

One may fold $`(T\pi)_k`$ into the first factor:

```math
\tilde A_{:k} := (T\pi)_k\, A_{:k},
\qquad
\lambda=\mathbf{1},
\qquad
\underline{\mathbf{P}}=\sum_k \tilde A_{:k}\otimes B_{:k}\otimes C_{:k},
```

i.e. $\tilde A=O\,\mathrm{diag}(\pi)\,T^\top$ (no
$\mathrm{diag}(T\pi)^{-1}$). Same tensor $\underline{\mathbf{P}}$.

| Convention | $\lambda$ | First factor | Column of first factor |
|------------|-----------|--------------|-------------------------|
| **Form 2 (code / thesis)** | $T\pi$ | $`A=P(Y_{t-1}\mid X_t)`$ | probability vector |
| Absorbed | $\mathbf{1}$ | $`\tilde A_{:k}=(T\pi)_k A_{:k}`$ | *unnormalized*; mass $`(T\pi)_k`$ |

**Do not mix conventions.** Using Form-2 $A$ with $\lambda=\mathbf{1}$
yields a per-component reweighting by $`1/(T\pi)_k`$: total mass becomes
$K$ instead of $1$, and the bias depends on how non-uniform the
middle-state law is. Always pair Form-2 $A$ with $\lambda=T\pi$.

### ALS bookkeeping vs logged HMM JPT

Plain CP-ALS often stores weights $`\lambda_{\mathrm{ALS}}`$ from column
norms. Demo / BCD logging reconstructs the **HMM** JPT with
$\pi=\mathrm{stationary}(T)$ and Form-2 $A$. Those are different
weight conventions; compare apples to apples when reading residuals
([sampling floor](jpt.md#sampling-floor-and-convergence)).

---

## Form 2: CPD factors → HMM

Given fitted $(\lambda, B, C)$,

```math
O \leftarrow \psi(B),\qquad
T \leftarrow \psi\bigl(\mathrm{pinv}(B)\, C\bigr),\qquad
\pi \leftarrow \lambda / \mathbf{1}^\top\lambda,
```

where $\psi$ is column-stochastic projection
(`cpd_factors_to_hmm`). This uses $C\approx OT\Rightarrow T\approx B^+C$
when $B$ has full column rank.

---

## What solvers minimize

Typical logged reconstruction loss:

```math
L
=
\sum_{n=1}^{N}
\bigl\|
{}^{(m)}\underline{\mathbf{P}}^{(n)}
-
[\![T\pi;\, A^{(n)}, O^{(n)}, O^{(n)} T]\!]
\bigr\|_F.
```

The reference is the **empirical** tensor
$^{(m)}\underline{\mathbf{P}}^{(n)}$ — the only tensor a solver sees —
not the fitted rebuild $\widehat{\underline{\mathbf{P}}}^{(n)}$, which is
the right-hand term.

Unconstrained CP-ALS (per channel) is

```math
\min_{A,B,C,\lambda}
\bigl\|
{}^{(m)}\underline{\mathbf{P}} - [\![\lambda; A,B,C]\!]
\bigr\|_F
```

([UncoupledCPD](../solvers/uncoupled.md)). Coupled / BCD methods add
HMM structure and a shared $T$
([overview](../solvers/overview.md)).

ALS building blocks (unfolding, Khatri–Rao, normal equations):
[tensor ops](../math/tensor_ops.md).

---

## Identifiability and permutation

CP components (HMM states) are defined only up to permutation.
Cross-channel alignment matches $T$ via $T\mapsto PTP^\top$. Details:
[permutation matching](../solvers/permutation_matching.md).
