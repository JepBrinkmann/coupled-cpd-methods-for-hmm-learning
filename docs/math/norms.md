# Norms and error metrics

**Almost every loss and score in this project is a Frobenius distance**,
often normalised by $`\|\,\cdot\,\|_F`$ of a reference. Paper HMM error
$C(T)$, $C(O)$, $`C_{\mathrm{total}}`$ is relative Frobenius after
permutation alignment. JPT residuals and sampling floors use the same
norm on tensors.

Code: [`hmm_lib/utils/metrics/`](../../hmm_lib/utils/metrics/),
[`hmm_lib/utils/jpt/hmm_jpt.py`](../../hmm_lib/utils/jpt/hmm_jpt.py).

---

## Frobenius norm

For a matrix or tensor $X$,

```math
\|X\|_F
=
\sqrt{\sum_{i_1,\ldots,i_d} X_{i_1\ldots i_d}^{\,2}}
=
\sqrt{\mathrm{vec}(X)^\top\mathrm{vec}(X)}.
```

In NumPy: `np.linalg.norm(X.ravel())` (or `np.linalg.norm(X, 'fro')` for
matrices). It is the Euclidean $`\ell_2`$ norm treating the array as a
vector—natural for least-squares CPD.

### Where it appears

| Context | Expression |
|---------|------------|
| CPD least-squares | $`\min \|P - [\![\lambda;A,B,C]\!]\|_F`$ |
| ALS blocks | $`\min_X \|P_{(n)} - X(V\odot W)^\top\|_F^2`$ |
| Shared-$T$ blocks | $`\min_T \|C_{\mathrm{stack}} - O_{\mathrm{stack}} T\|_F`$ |
| Permutation cost | $`\|T_{\mathrm{ref}} - T_{\mathrm{cand}}[\mathrm{perm},\mathrm{perm}]\|_F`$ |
| Emission overlap $\phi$ | $`\|G-I\|_F`$ on the cosine Gram ([emission geometry](../theory/emission_difficulty.md)) |

---

## Relative Frobenius error

`frob_rel(A, B)` implements

```math
\frac{\|A - B\|_F}{\|A\|_F}.
```

Scale-free comparison of matrices / tensors of comparable magnitude.
Used for JPT floors, reconstruction curves, and as a building block of
paper metrics.

---

## Paper HMM error

`hmm_error(true_hmm, result)` aligns state labels then reports
([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)):

```math
\begin{aligned}
C(T)
&=
\frac{\|T - \hat T\|_F}{\|T\|_F},
\\
C(O)
&=
\frac{1}{N}
\sum_{n=1}^{N}
\frac{\|O^{(n)} - \hat O^{(n)}\|_F}{\|O^{(n)}\|_F},
\\
C_{\mathrm{total}}
&=
C(T) + C(O).
\end{aligned}
```

Optional $C(\pi)$ with `include_pi=True`.

**Alignment for evaluation** (`align_fit_result`) is separate from
**internal** cross-channel $T$-matching during coupled / BCD iteration.
See [permutation matching](../permutation_matching.md).

Typical reporting: median / IQR of $`C_{\mathrm{total}}`$ over random
seeds at fixed $(K,D,N,m,\varepsilon,\mathrm{spread})$.

---

## JPT mismatch

```math
\begin{aligned}
\mathrm{total\_mismatch}
&=
\sum_n
\|{}^{(m)}\underline{\mathbf{P}}^{(n)}
 - \widehat{\underline{\mathbf{P}}}^{(n)}\|_F,
\\
\mathrm{normalized\_mismatch}
&=
\frac{
\sum_n
\|\underline{\mathbf{P}}_{\mathrm{ref}}^{(n)}
 - \underline{\mathbf{P}}_{\mathrm{other}}^{(n)}\|_F
}{
\sum_n \|\underline{\mathbf{P}}_{\mathrm{ref}}^{(n)}\|_F
}.
\end{aligned}
```

`jpt_error` wraps relative JPT reconstruction error for a fitted model.
Logged solver curves typically use Form-2 reconstruction
`reconstruct_jpt_from_OTpi` with $\lambda=\pi$
([CPD](../theory/cpd.md)).

---

## Sampling floor

```math
\frac{
\|{}^{(m)}\underline{\mathbf{P}} - {}^{\infty}\underline{\mathbf{P}}\|_F
}{
\|{}^{\infty}\underline{\mathbf{P}}\|_F
}
```

decreases with $m$ but stays positive. A structured rank-$K$ fit can sit
**closer to $^{\infty}\underline{\mathbf{P}}$** than
$^{(m)}\underline{\mathbf{P}}$ (denoising) while the residual to
$^{(m)}\underline{\mathbf{P}}$ sits near that floor.

How to read the two-panel demo plots:
[JPT — sampling floor](../theory/jpt.md#sampling-floor-and-convergence).

With observation noise $`\sigma_n>0`$ against a clean scoring model, an
additional **bias floor** remains as $m\to\infty$
([emission geometry](../theory/emission_difficulty.md)).
