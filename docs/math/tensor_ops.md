# Tensor operations and ALS

**CP alternating least squares is linear algebra on unfoldings.**
Mode-$n$ matricization turns a 3-way JPT into a matrix; the Khatri–Rao
product builds the design matrix for the other two factors; one
`als_update` solves the resulting least-squares problem. Soft coupled
methods then blend that proposal with Form-2 structure.

Code:

- Unfolding: [`hmm_lib/core/jpt/tensor.py`](../../hmm_lib/core/jpt/tensor.py) (`unfold`)
- Khatri–Rao: [`hmm_lib/utils/math/projections.py`](../../hmm_lib/utils/math/projections.py)
- ALS step: [`hmm_lib/utils/cpd/ops.py`](../../hmm_lib/utils/cpd/ops.py) (`als_update`)

Background: ([Kolda & Bader, 2009](../references.md#ref-kolda2009)).

---

## Mode-$n$ unfolding

A 3-way tensor $P\in\mathbb{R}^{D\times D\times D}$ can be flattened
into a matrix by fixing one mode as rows and merging the other two as
columns. `unfold(P, mode)` uses NumPy C-order (last remaining index
varies fastest).

**Mode numbering.** Prose here is 1-based ($`P_{(1)},P_{(2)},P_{(3)}`$,
following Kolda & Bader); the `mode` argument in code is **0-indexed**.
So $`P_{(1)}`$ is `unfold(P, 0)`, $`P_{(2)}`$ is `unfold(P, 1)`, and
$`P_{(3)}`$ is `unfold(P, 2)`.

| $`P_{(n)}`$ | `mode` argument | Matrix shape | Rows correspond to |
|-------------|-----------------|--------------|--------------------|
| $`P_{(1)}`$ | `0` | $D\times D^2$ | first index $a$ |
| $`P_{(2)}`$ | `1` | $D\times D^2$ | second index $b$ |
| $`P_{(3)}`$ | `2` | $D\times D^2$ | third index $c$ |

For the CP model $P\approx[\![A,B,C]\!]$ (absorbing $\lambda$ into a
factor when convenient),

```math
P_{(1)} \approx A\,(B\odot C)^\top,\quad
P_{(2)} \approx B\,(A\odot C)^\top,\quad
P_{(3)} \approx C\,(A\odot B)^\top.
```

Each identity is the matricised form of
$`P[a,b,c]=\sum_k A[a,k]B[b,k]C[c,k]`$.

---

## Khatri–Rao product

`khatri_rao(A, B)` is the **columnwise** Kronecker product:

```math
(A\odot B)_{:k}
=
A_{:k}\otimes B_{:k}
\in\mathbb{R}^{mn}
\quad\text{when }A\in\mathbb{R}^{m\times K},\; B\in\mathbb{R}^{n\times K}.
```

It is the design matrix whose columns are the rank-1 “other modes” for
each component $k$.

---

## ALS factor update

One alternating least-squares step (`als_update`) solves

```math
\min_{X\in\mathbb{R}^{D\times K}}
\bigl\|
P_{(n)} - X\,(V\odot W)^\top
\bigr\|_F^2.
```

The normal equations use the Gram identity

```math
(V\odot W)^\top(V\odot W)
=
(V^\top V)\ast(W^\top W)
```

(Hadamard / elementwise product of Grams), inverted via pseudoinverse:

```math
X
\leftarrow
P_{(n)}(V\odot W)\,
\bigl[(V^\top V)\ast(W^\top W)\bigr]^{\dagger}.
```

The Gram identity avoids inverting a $D^2\times K$ system, but the
library’s `als_update` **does** build the full $D^2\times K$ Khatri–Rao
matrix (`KR = khatri_rao(V, W)`) to form $`P_{(n)}(V\odot W)`$. Some CP
implementations compute that product mode-wise to skip the explicit
$V\odot W$; this one does not. At the $D$ used here the memory cost is
minor, but it is the term that grows first with $D$.

### Mode wiring (must match `unfold`)

| Update | Call | Unfolding |
|--------|------|-----------|
| $A$ | `als_update(P1, B, C)` | `P1 = unfold(P, 0)` |
| $B$ | `als_update(P2, A, C)` | `P2 = unfold(P, 1)` |
| $C$ | `als_update(P3, A, B)` | `P3 = unfold(P, 2)` |

Swapping the Khatri–Rao order without changing the unfolding breaks the
least-squares problem (documented in `als_update`).

### Scaling / weights

After cycling modes, unconstrained CP-ALS typically absorbs column
norms into $\lambda$ and renormalises factors. That bookkeeping
$`\lambda_{\mathrm{ALS}}`$ is **not** the same as the stationary $\pi$
used when logging HMM JPTs ([CPD](../theory/cpd.md)).

---

## Weighted reconstruction

`cpd_reconstruct_lambda(A, B, C, lam)` builds

```math
P[a,b,c]
=
\sum_{k}
\lambda_k\, A[a,k]\, B[b,k]\, C[c,k].
```

For true HMM JPTs, pass $\lambda=T\pi$ — which is $\pi$ whenever $\pi$ is
stationary, as it is throughout this library ([CPD](../theory/cpd.md)).

---

## Soft structure blend

Coupled methods mix an ALS proposal with a Form-2 structural target:

```math
X
\leftarrow
\psi\bigl(
\alpha\, X_{\mathrm{ALS}}
+
(1-\alpha)\, X_{\mathrm{struct}}
\bigr),
```

with default $\alpha=0.95$ (`DEFAULT_COUPLED_ALPHA`). Large $\alpha$
trusts the data fit; smaller $\alpha$ pulls harder toward HMM structure
($A\leftarrow\mathrm{Form2}$, $C\leftarrow BT$, etc.). See
[CoupledCPD](../solvers/coupled.md) and
[projections](projections.md).

---

## Shared-$T$ stacked least squares

Hard / hybrid methods treat $C^{(n)}\approx O^{(n)}T$ jointly:

```math
\min_T
\biggl\|
\begin{bmatrix} C^{(1)}\\ \vdots\\ C^{(N)} \end{bmatrix}
-
\begin{bmatrix} O^{(1)}\\ \vdots\\ O^{(N)} \end{bmatrix}
T
\biggr\|_F,
```

via stacked pseudoinverse or column-wise NNLS, then $\psi$. This is the
linear-algebra dual of Form 2’s $C=OT$, not an ALS mode update. See
[hard BCD](../solvers/hard_bcd.md).
