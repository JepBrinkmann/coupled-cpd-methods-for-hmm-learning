# Notation

Symbols used throughout the documentation and in `hmm_lib`.

## Dimensions

| Symbol | Meaning |
|--------|---------|
| $K$ | Number of hidden states |
| $D$ | Alphabet size (discrete emission symbols / bins) |
| $N$ | Number of observation channels |
| $m$ | Sequence length (number of time steps) |

---

## HMM parameters

| Symbol | Shape | Meaning |
|--------|-------|---------|
| $T$ | $K\times K$ | Transition matrix, **column-stochastic**: $`T_{ij}=P(X_{t+1}=i\mid X_t=j)`$ |
| $O^{(n)}$ | $D\times K$ | Emission matrix, channel $n$: $`O^{(n)}_{dk}=P(Y_t^{(n)}=d\mid X_t=k)`$ |
| $\pi$ | $K$ | Stationary distribution: $\pi=T\pi$, $\mathbf{1}^\top\pi=1$ |
| $`X_t`$ | $\{1,\ldots,K\}$ | Hidden state at time $t$ |
| $`Y_t^{(n)}`$ | $\{1,\ldots,D\}$ | Observation on channel $n$ at time $t$ |

**Column-stochastic convention.** Each column of $T$ (and of each $O^{(n)}$)
is a probability vector. Dynamics act as `T @ pi` in NumPy. The thesis PDF
occasionally prints the row-stochastic identity $\pi^\top T=\pi^\top$; that
does not match this library’s $T$. See [HMM](hmm.md).

---

## Joint probability tensors

| Symbol | Shape | Meaning |
|--------|-------|---------|
| $P^{(n)}$ | $D\times D\times D$ | Population JPT, channel $n$ |
| $\widehat{P}^{(n)}$ | $D\times D\times D$ | Empirical JPT from a length-$m$ path |

```math
P^{(n)}_{abc}
=
P\bigl(Y_{t-1}^{(n)}=a,\; Y_t^{(n)}=b,\; Y_{t+1}^{(n)}=c\bigr).
```

---

## CPD factors (Form 2)

Weighted CP model of a JPT:

```math
P
=
[\![\lambda;\, A, B, C]\!]
=
\sum_{k=1}^{K}
\lambda_k\,
A_{:k}\otimes B_{:k}\otimes C_{:k},
```

with $\lambda=\pi$ and structural maps

```math
B = O,\qquad
C = O T,\qquad
A = O\,\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1}.
```

Here $`A[a,k]=P(Y_{t-1}=a\mid X_t=k)`$. Reconstructing a probability JPT
requires $\lambda=\pi$ together with this $A$; using $\lambda=\mathbf{1}$
with Form-2 $A$ is inconsistent. Details: [CPD](cpd.md).

---

## Emission geometry

| Symbol | Meaning |
|--------|---------|
| $`\{\mu_k\}`$ | Continuous state means (before binning) |
| $\Delta\mu$ | Typical mean spacing |
| $`\sigma_{\mathrm{sig}}`$ | Clean emission standard deviation |
| $`\sigma_n`$ | Additive observation-noise std |
| $`\sigma_{\mathrm{eff}}`$ | $`\sqrt{\sigma_{\mathrm{sig}}^2+\sigma_n^2}`$ |
| $\kappa$ | $`\sigma_{\mathrm{sig}}/\Delta\mu`$ |
| $\phi(O)$ | Frobenius column-overlap score of $O$ |
| `emission_spread` | Discrete width dial in `HMM.random` (fixed evenly spaced means) |

See [emission geometry](emission_difficulty.md).

---

## Operators

| Symbol | Meaning |
|--------|---------|
| $`\|\cdot\|_F`$ | [Frobenius norm](../math/norms.md) |
| $\odot$ | [Khatri–Rao](../math/tensor_ops.md) (columnwise Kronecker) |
| $\otimes$ | Outer product of vectors |
| $\ast$ | Hadamard (elementwise) product |
| $\psi(\cdot)$ | Column-stochastic projection (typically absolute-value + normalise) |
| $`P_{(n)}`$ | Mode-$n$ unfolding of a 3-way tensor |
| $\mathrm{pinv}$ | Moore–Penrose pseudoinverse |

---

## Solver hyperparameters (common)

| Symbol / name | Meaning |
|---------------|---------|
| $\alpha$ | Soft blend: $\alpha\cdot\mathrm{ALS}+(1-\alpha)\cdot\mathrm{structure}$ (default $0.95$) |
| $\rho$ | Momentum on shared $T$: $`T\leftarrow\psi(\rho\,T_{\mathrm{prev}}+(1-\rho)\,T_{\mathrm{new}})`$ |
| $`\lambda_T`$ | Shrinkage of $T$ toward $`I_K`$ |
| $\varepsilon$ | Stickiness when generating / initialising $T\propto I+\varepsilon|Z|$ |

Which methods expose which knobs: [solvers overview](../solvers/overview.md).

---

## Error metrics

```math
C(T)=\frac{\|T-\widehat{T}\|_F}{\|T\|_F},
\quad
C(O)=\frac{1}{N}\sum_n\frac{\|O^{(n)}-\widehat{O}^{(n)}\|_F}{\|O^{(n)}\|_F},
\quad
C_{\mathrm{total}}=C(T)+C(O).
```

Reported after state-label alignment. See [norms](../math/norms.md) and
[permutation matching](../permutation_matching.md).
