# Notation

Shared symbols used throughout the docs and in `hmm_lib`.

## Dimensions

| Symbol | Meaning |
|--------|---------|
| $K$ | Number of hidden states |
| $D$ | Alphabet size (number of discrete emission symbols) |
| $N$ | Number of observation channels |
| $m$ | Sequence length (number of time steps) |

## HMM parameters

| Symbol | Shape | Meaning |
|--------|-------|---------|
| $T$ | $K\times K$ | Transition matrix, **column-stochastic**: $T_{ij}=P(X_{t+1}=i\mid X_t=j)$ |
| $O^{(n)}$ | $D\times K$ | Emission matrix for channel $n$: $O^{(n)}_{dk}=P(Y_t^{(n)}=d\mid X_t=k)$ |
| $\pi$ | $K$ | Stationary distribution: $\pi=T\pi$, $\mathbf{1}^\top\pi=1$ |
| $X_t$ | $\{1,\ldots,K\}$ | Hidden state at time $t$ |
| $Y_t^{(n)}$ | $\{1,\ldots,D\}$ | Observation on channel $n$ at time $t$ |

Column-stochastic means each **column** is a probability vector (sums to 1).
Throughout the codebase this means `T @ pi`, not `pi @ T`
(see [HMM — parameters](hmm.md#parameters); the thesis PDF prints the
row-stochastic identity $\pi^\top T=\pi^\top$ in a few places — that is a
typo relative to its own column-stochastic $T$).

## Joint probability tensors (JPTs)

| Symbol | Shape | Meaning |
|--------|-------|---------|
| $P^{(n)}$ | $D\times D\times D$ | Analytical JPT for channel $n$ |
| $\hat{P}^{(n)}$ | $D\times D\times D$ | Empirical JPT from a length-$m$ sequence |

Entry-wise:

$$
P^{(n)}_{abc}
=
P\bigl(Y_{t-1}^{(n)}=a,\; Y_t^{(n)}=b,\; Y_{t+1}^{(n)}=c\bigr).
$$

## CPD factors (Form 2)

For each channel, the weighted CP model is

$$
P
=
[\![\lambda;\, A, B, C]\!]
=
\sum_{k=1}^{K}
\lambda_k\,
A_{:k}\otimes B_{:k}\otimes C_{:k},
$$

with $\lambda=\pi$ (mixture weights $P(X_t=k)$; see
[CPD — weights](cpd.md#weights-lambda-equals-pi)) and the structural maps

$$
B = O,\qquad
C = O T,\qquad
A = O\,\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1}.
$$

Here $A[a,k]=P(Y_{t-1}=a\mid X_t=k)$ (Bayes / backward transition).
**Never** reconstruct with Form-2 $A$ and $\lambda=\mathbf{1}$.

## Operators

| Symbol | Meaning |
|--------|---------|
| $\|\cdot\|_F$ | [Frobenius norm](../math/norms.md) |
| $\odot$ | [Khatri–Rao](../math/tensor_ops.md) (columnwise Kronecker) |
| $\otimes$ | Outer product of vectors |
| $\psi(\cdot)$ | Column-stochastic projection (often absolute-value + normalize) |
| $P_{(n)}$ | Mode-$n$ matricization (unfolding) of a 3-way tensor |
| $\mathrm{pinv}$ | Moore–Penrose pseudoinverse |

## Solver hyperparameters (common)

| Symbol / name | Role |
|---------------|------|
| $\alpha$ | Soft blend weight: $\alpha\cdot\mathrm{ALS}+(1-\alpha)\cdot\mathrm{structure}$ (default $0.95$) |
| $\rho$ | Momentum on shared $T$: $T\leftarrow\psi(\rho\,T_{\mathrm{prev}}+(1-\rho)\,T_{\mathrm{new}})$ |
| $\lambda_T$ | Shrinkage of $T$ toward $I_K$ with weight $\lambda_T/(1+\lambda_T)$ |
| $\varepsilon$ | Stickiness when generating / initializing $T\propto I+\varepsilon U$ |
| `emission_spread` | Separation of per-state emission bumps (synthetic HMMs) |

See [solvers overview](../solvers/overview.md) for which methods use which knobs.
