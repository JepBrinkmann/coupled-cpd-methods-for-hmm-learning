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
| $\pi$ | $K$ | State law at time $t-1$; **stationary throughout the library**: $\pi=T\pi$, $\mathbf{1}^\top\pi=1$ |
| $`X_t`$ | $\{1,\ldots,K\}$ | Hidden state at time $t$ |
| $`Y_t^{(n)}`$ | $\{1,\ldots,D\}$ | Observation on channel $n$ at time $t$ |

**Column-stochastic convention.** Each column of $T$ (and of each $O^{(n)}$)
is a probability vector. Dynamics act as `T @ pi` in NumPy. The thesis PDF
occasionally prints the row-stochastic identity $\pi^\top T=\pi^\top$; that
does not match this library’s $T$. See [HMM](hmm.md).

**$\pi$ is stationary in practice.** `HMM.random` and `HMM.from_matrices`
set $\pi=\mathrm{stationary}(T)$ when no $\pi$ is supplied, and every
coupled solver recomputes `state.pi = _stationary(T)` after each shared-$T$
update. So although Form 2 is derived for a general time-$(t-1)$ law
$\pi$ (weights $\lambda=T\pi$), the two coincide everywhere in this
codebase.

---

## Joint probability tensors

JPTs are always written **bold and underlined**. An entry on channel $n$ is

```math
\underline{\mathbf{P}}_{a,b,c}^{(n)}
=
P\!\left(
Y_{t-1}^{(n)}=a,\;
Y_t^{(n)}=b,\;
Y_{t+1}^{(n)}=c
\right).
```

**Left superscript** = provenance (how the tensor was obtained).
**Right superscript** = channel. **Subscripts** = alphabet indices.
A bare $\underline{\mathbf{P}}^{(n)}$ (no left superscript) means the
**empirical** tensor.

| Symbol | Meaning |
|--------|---------|
| $^{(m)}\underline{\mathbf{P}}^{(n)}$ | Empirical JPT from a length-$m$ path (count histogram) |
| $^{\infty}\underline{\mathbf{P}}^{(n)}$ | Population / analytical JPT of the generating HMM ($m\to\infty$ limit) |
| $\widehat{\underline{\mathbf{P}}}^{(n)}$ | Fitted JPT rebuilt from estimated $(O,T,\pi)$; optional full form $^{(\mathrm{fit})}\widehat{\underline{\mathbf{P}}}^{(n)}$ |

Omit $^{(n)}$ in single-channel prose; omit $_{a,b,c}$ when referring to the
whole tensor. Channel lists are written
$^{(m)}\underline{\mathbf{P}}^{(1)},\ldots,^{(m)}\underline{\mathbf{P}}^{(N)}$.

```math
^{\infty}\underline{\mathbf{P}}^{(n)}
\;=\;
[\![T\pi;\, A^{(n)}, B^{(n)}, C^{(n)}]\!]
\quad\text{(Form 2)},
\qquad
\widehat{\underline{\mathbf{P}}}^{(n)}
\;=\;
[\![\hat T\hat\pi;\, \hat A^{(n)}, \hat B^{(n)}, \hat C^{(n)}]\!].
```

With stationary $\pi$ (always, here) the weights are just $\pi$ and
$\hat\pi$.

$^{(m)}\underline{\mathbf{P}}$ is **not** constrained to HMM form;
$^{\infty}\underline{\mathbf{P}}$ and $\widehat{\underline{\mathbf{P}}}$ are
(by construction). See
[JPT — manifold denoising](jpt.md#hmm-manifold-sampling-noise-and-denoising).

**Why $^{\infty}$, not $^{T}$ / $\mathrm{true}$.** The population tensor is
the infinite-sample limit of the ergodic LLN. A left $T$ would collide with
the transition matrix; a text label $\mathrm{true}$ is heavier and less
standard.

---

## CPD factors (Form 2)

Weighted CP model of a JPT:

```math
\underline{\mathbf{P}}
=
[\![\lambda;\, A, B, C]\!]
=
\sum_{k=1}^{K}
\lambda_k\,
A_{:k}\otimes B_{:k}\otimes C_{:k},
```

with $\lambda=T\pi$ (equal to $\pi$ under stationarity) and structural maps

```math
B = O,\qquad
C = O T,\qquad
A = O\,\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1}.
```

Here $`A[a,k]=P(Y_{t-1}=a\mid X_t=k)`$ under $`X_{t-1}\sim\pi`$.
Reconstructing a probability JPT requires $\lambda=T\pi$ together with
this $A$; using $\lambda=\mathbf{1}$ with Form-2 $A$ is inconsistent.
Details: [CPD](cpd.md).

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
| `emission_spread` | Discrete width dial in `HMM.random` (evenly spaced centres, **jittered** means and widths) |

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
| $`\underline{\mathbf{P}}_{(n)}`$ | Mode-$n$ unfolding of a 3-way JPT (not the channel index) |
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

Reported **after state-label alignment**, which is the caller’s job:
`hmm_error` does not permute anything, so run `align_fit_result(result,
true_hmm)` first. See [norms](../math/norms.md) and
[permutation matching](../solvers/permutation_matching.md).
