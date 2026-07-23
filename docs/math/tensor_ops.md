# Tensor operations and ALS

Code: [`hmm_lib/core/jpt.py`](../../hmm_lib/core/jpt.py) (`unfold`),
[`hmm_lib/utils/math.py`](../../hmm_lib/utils/math.py) (`khatri_rao`),
[`hmm_lib/utils/cpd_ops.py`](../../hmm_lib/utils/cpd_ops.py) (`als_update`).

Standard CP / ALS background:
([Kolda & Bader, 2009](../references.md#ref-kolda2009)).

## Mode-$n$ unfolding

A 3-way tensor $P\in\mathbb{R}^{D\times D\times D}$ can be flattened
into a matrix by fixing one mode as rows and merging the other two as
columns. `unfold(P, mode)` uses NumPy C-order (last remaining index
varies fastest):

| Mode | Matrix shape | Rows correspond to |
|------|--------------|--------------------|
| 1 | $D\times D^2$ | first index $a$ |
| 2 | $D\times D^2$ | second index $b$ |
| 3 | $D\times D^2$ | third index $c$ |

For the CP model $P\approx[\![A,B,C]\!]$ (absorbing $\lambda$ into a
factor when convenient),

$$
P_{(1)} \approx A\,(B\odot C)^\top,\quad
P_{(2)} \approx B\,(A\odot C)^\top,\quad
P_{(3)} \approx C\,(A\odot B)^\top.
$$

## Khatri–Rao product

`khatri_rao(A, B)` is the **columnwise** Kronecker product:

$$
(A\odot B)_{:k}
=
A_{:k}\otimes B_{:k}
\in\mathbb{R}^{mn}
\quad\text{when }A\in\mathbb{R}^{m\times K},\; B\in\mathbb{R}^{n\times K}.
$$

## ALS factor update

One alternating least-squares step (`als_update`) solves

$$
\min_{X\in\mathbb{R}^{D\times K}}
\bigl\|
P_{(n)} - X\,(V\odot W)^\top
\bigr\|_F^2.
$$

The normal equations use the Gram identity

$$
(V\odot W)^\top(V\odot W)
=
(V^\top V)\ast(W^\top W)
$$

(Hadamard / elementwise product of Grams), inverted via pseudoinverse:

$$
X
\leftarrow
P_{(n)}(V\odot W)\,
\bigl[(V^\top V)\ast(W^\top W)\bigr]^{\dagger}.
$$

### Mode wiring (must match `unfold`)

| Update | Call |
|--------|------|
| $A$ | `als_update(P_(1), B, C)` |
| $B$ | `als_update(P_(2), A, C)` |
| $C$ | `als_update(P_(3), A, B)` |

Swapping the Khatri–Rao order without changing the unfolding breaks the
least-squares problem (documented in `cpd_ops.als_update`).

## Weighted reconstruction

`cpd_reconstruct_lambda(A, B, C, lam)` builds

$$
P[a,b,c]
=
\sum_{k}
\lambda_k\, A[a,k]\, B[b,k]\, C[c,k].
$$

For true HMM JPTs, pass $\lambda=\pi$.

## Soft structure blend

Coupled methods mix an ALS proposal with a Form-2 structural target:

$$
X
\leftarrow
\psi\bigl(
\alpha\, X_{\mathrm{ALS}}
+
(1-\alpha)\, X_{\mathrm{struct}}
\bigr),
$$

with default $\alpha=0.95$ (`DEFAULT_COUPLED_ALPHA`). Large $\alpha$
trusts the data fit; smaller $\alpha$ pulls harder toward HMM
structure ($A\leftarrow\mathrm{Form2}$, $C\leftarrow BT$, etc.).
