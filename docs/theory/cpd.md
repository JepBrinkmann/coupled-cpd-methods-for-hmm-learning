# Canonical Polyadic Decomposition (CPD)

Code: [`hmm_lib/utils/hmm_jpt.py`](../../hmm_lib/utils/hmm_jpt.py),
[`hmm_lib/utils/cpd_ops.py`](../../hmm_lib/utils/cpd_ops.py).

Background: ([Kolda & Bader, 2009](../references.md#ref-kolda2009)),
HMM / moment methods
([Anandkumar et al., 2012](../references.md#ref-anandkumar2012);
[Anandkumar et al., 2014](../references.md#ref-anandkumar2014)),
and the coupled CPD thesis
([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).

## What is CPD?

The **Canonical Polyadic Decomposition** (CANDECOMP/PARAFAC) writes a
3-way tensor as a sum of rank-1 terms. The **weighted** rank-$K$ form
used throughout this library is

$$
P
=
[\![\lambda;\, A, B, C]\!]
=
\sum_{k=1}^{K}
\lambda_k\,
A_{:k}\otimes B_{:k}\otimes C_{:k},
$$

or entrywise

$$
P[a,b,c]
=
\sum_{k=1}^{K}
\lambda_k\, A[a,k]\, B[b,k]\, C[c,k].
$$

| Factor | Shape | Probabilistic role |
|--------|-------|--------------------|
| $A$ | $D\times K$ | $A[a,k]=P(Y_{t-1}=a\mid X_t=k)$ |
| $B$ | $D\times K$ | $B[b,k]=P(Y_t=b\mid X_t=k)=O[b,k]$ |
| $C$ | $D\times K$ | $C[c,k]=P(Y_{t+1}=c\mid X_t=k)=(OT)[c,k]$ |
| $\lambda$ | $K$ | **$\lambda=\pi$**: $\lambda_k=P(X_t=k)$ |

See [why $\lambda=\pi$ matters](#weights-lambda-equals-pi) below — the weights
are part of the probabilistic model, not a free scaling convention.

## Probabilistic CPD of the JPT

Condition on the middle hidden state $X_t=k$. Under the HMM,
$Y_{t-1},Y_t,Y_{t+1}$ are conditionally independent given $X_t$, so

$$
P(a,b,c)
=
\sum_{k=1}^{K}
P(X_t=k)\,
P(Y_{t-1}=a\mid X_t=k)\,
P(Y_t=b\mid X_t=k)\,
P(Y_{t+1}=c\mid X_t=k).
$$

Under stationarity $P(X_t=k)=\pi_k$. Matching factors to conditionals
gives exactly the weighted CPD

$$
P[a,b,c]
=
\sum_{k}
\underbrace{\pi_k}_{\lambda_k}\,
\underbrace{A[a,k]}_{P(Y_{t-1}=a\mid X_t=k)}\,
\underbrace{B[b,k]}_{P(Y_t=b\mid X_t=k)}\,
\underbrace{C[c,k]}_{P(Y_{t+1}=c\mid X_t=k)}.
$$

Each CP component is one state’s contribution; $\pi_k$ is its mixture
weight. That is why rank $K$ matches $K$ hidden states.

## Form 2: HMM $\rightarrow$ CPD factors

The map implemented by `hmm_to_cpd_factors(O, T, pi)` (called **Form 2**
in the code and thesis) is

$$
\begin{aligned}
B &= O, \\
C &= O T, \\
A &= O\,\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1}, \\
\lambda &= \pi.
\end{aligned}
$$

When $\pi$ is stationary ($T\pi=\pi$), the diagonal
$\mathrm{diag}(T\pi)^{-1}$ is $\mathrm{diag}(\pi)^{-1}$, but the code
keeps the general expression.

### Why $B=O$ and $C=OT$

Immediate from the emission and one-step-forward transition:

$$
P(Y_t=b\mid X_t=k)=O[b,k],
$$

$$
\begin{aligned}
P(Y_{t+1}=c\mid X_t=k)
&=
\sum_{j}
P(Y_{t+1}=c\mid X_{t+1}=j)\,
P(X_{t+1}=j\mid X_t=k)
\\
&=
\sum_{j} O[c,j]\, T[j,k]
=
(OT)[c,k].
\end{aligned}
$$

### Why A needs Bayes rule

Time runs **forward** in $T$, but $A$ is a **backward** conditional:
$P(Y_{t-1}\mid X_t)$. Start from the law of total probability:

$$
P(Y_{t-1}=a\mid X_t=k)
=
\sum_{j}
P(Y_{t-1}=a\mid X_{t-1}=j)\,
P(X_{t-1}=j\mid X_t=k)
=
\sum_{j}
O[a,j]\,
P(X_{t-1}=j\mid X_t=k).
$$

The backward state transition is **not** $T$ itself. Apply Bayes’

$$
P(X_{t-1}=j\mid X_t=k)
=
\frac{
P(X_t=k\mid X_{t-1}=j)\,
P(X_{t-1}=j)
}{
P(X_t=k)
}
=
\frac{T[k,j]\,\pi_j}{(T\pi)_k}.
$$

(Under stationarity the denominator is $\pi_k$.) In matrix form, the
$K\times K$ matrix of these backward transitions is

$$
\bigl(P(X_{t-1}=j\mid X_t=k)\bigr)_{j,k}
=
\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1}.
$$

Therefore the emission–state map for the past observation is

$$
\boxed{
A
=
O\,\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1},
\qquad
A[a,k]=P(Y_{t-1}=a\mid X_t=k).
}
$$

Column $k$ of $A$ is a probability vector over symbols given middle
state $k$ (sums to $1$), just as columns of $B$ and $C$ are. That is the
probability $\leftrightarrow$ Form-2 matrix analogy: **$A$ is an
emission matrix for time $t-1$, conditioned on $X_t$ instead of
$X_{t-1}$.**

### Explicit column formula

$$
A[a,k]
=
\frac{1}{(T\pi)_k}
\sum_{j}
O[a,j]\,\pi_j\,T[k,j]
=
\frac{
\bigl[O\,\mathrm{diag}(\pi)\,T^\top\bigr]_{a,k}
}{(T\pi)_k}.
$$

---

## Weights: lambda equals pi

The mixture identity above forces

$$
\lambda=\pi
\qquad\text{when $A$ stores conditionals $P(Y_{t-1}\mid X_t)$.}
$$

Reconstruction in code is always the **weighted** CPD:

```python
from hmm_lib.utils.jpt.hmm_jpt import reconstruct_jpt_from_OTpi
P = reconstruct_jpt_from_OTpi(O, T, pi)  # [[π; A, B, C]]
```

### Equivalent “absorbed” form ($\lambda=\mathbf{1}$)

One may fold $\pi_k$ into the first factor:

$$
\tilde A_{:k} := \pi_k\, A_{:k},
\qquad
\lambda=\mathbf{1},
\qquad
P=\sum_k \tilde A_{:k}\otimes B_{:k}\otimes C_{:k},
$$

i.e. $\tilde A=O\,\mathrm{diag}(\pi)\,T^\top$ (no
$\mathrm{diag}(T\pi)^{-1}$). Same tensor $P$.

| Convention | $\lambda$ | First factor | Column of first factor |
|------------|-----------|--------------|-------------------------|
| **Form 2 (code / thesis)** | $\pi$ | $A=P(Y_{t-1}\mid X_t)$ | probability vector |
| Absorbed | $\mathbf{1}$ | $\tilde A_{:k}=\pi_k A_{:k}$ | *unnormalized*; mass $\pi_k$ |

**Do not mix conventions.** Using posterior $A$ (Form 2) with
$\lambda=\mathbf{1}$ yields

$$
P_{\mathrm{wrong}}[a,b,c]
=
\sum_k A[a,k]\,B[b,k]\,C[c,k]
=
\sum_k \frac{1}{\pi_k}\,
\bigl(\pi_k A[a,k]\bigr)\,B[b,k]\,C[c,k],
$$

i.e. each rank-1 term is divided by $\pi_k$ (a **per-component**
reweighting, not a global $1/K$ scale). Total mass becomes $K$ instead
of $1$, and the bias depends on how non-uniform $\pi$ is. Always pair
Form-2 $A$ with $\lambda=\pi$
([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).

### ALS bookkeeping vs logged HMM JPT

Plain CP-ALS often stores weights $\lambda_{\mathrm{ALS}}$ from column
norms. Demo / BCD logging reconstructs the **HMM** JPT with
$\pi=\mathrm{stationary}(T)$ and Form-2 $A$. Those are different
weight conventions; compare apples to apples when reading residuals
([sampling floor](jpt.md#sampling-floor-and-convergence)).


## Form 2: CPD factors $\rightarrow$ HMM

Given fitted $(\lambda, B, C)$,

$$
O \leftarrow \psi(B),\qquad
T \leftarrow \psi\bigl(\mathrm{pinv}(B)\, C\bigr),\qquad
\pi \leftarrow \lambda / \mathbf{1}^\top\lambda,
$$

where $\psi$ is column-stochastic projection
(`cpd_factors_to_hmm`).

## What solvers minimize

Typical logged reconstruction loss:

$$
L
=
\sum_{n=1}^{N}
\bigl\|
\hat P^{(n)}
-
[\![\pi;\, A^{(n)}, O^{(n)}, O^{(n)} T]\!]
\bigr\|_F.
$$

Unconstrained CP-ALS (per channel) is

$$
\min_{A,B,C,\lambda}
\bigl\|
\hat P - [\![\lambda; A,B,C]\!]
\bigr\|_F
$$

([UncoupledCPD](../solvers/uncoupled.md)). Coupled / BCD methods add
HMM structure and a shared $T$
([overview](../solvers/overview.md);
[Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).

## Identifiability and permutation

CP components (HMM states) are defined only up to permutation.
Cross-channel alignment matches $T$ via $T\mapsto PTP^\top$. Details:
[permutation matching](../permutation_matching.md).

## ALS building block

Mode-$n$ ALS solves a linear least-squares problem on the unfolding;
see [tensor ops](../math/tensor_ops.md)
([Kolda & Bader, 2009](../references.md#ref-kolda2009)).
