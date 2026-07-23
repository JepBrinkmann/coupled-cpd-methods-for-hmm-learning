# Norms and error metrics

Code: [`hmm_lib/utils/metrics.py`](../../hmm_lib/utils/metrics.py),
[`hmm_lib/utils/hmm_jpt.py`](../../hmm_lib/utils/hmm_jpt.py).

## Frobenius norm

For a matrix or tensor $X$, the **Frobenius norm** is the Euclidean
norm of all entries:

$$
\|X\|_F
=
\sqrt{\sum_{i_1,\ldots,i_d} X_{i_1\ldots i_d}^{\,2}}
=
\sqrt{\mathrm{vec}(X)^\top\mathrm{vec}(X)}.
$$

In NumPy: `np.linalg.norm(X.ravel())` (or `np.linalg.norm(X, 'fro')` for
matrices). Natural $\ell_2$ distance on tensors as vectors.

### Where it appears

- CPD least-squares: $\min \|P - [\![\lambda;A,B,C]\!]\|_F$
  ([Kolda & Bader, 2009](../references.md#ref-kolda2009)).
- ALS blocks: $\min_X \|P_{(n)} - X(V\odot W)^\top\|_F^2$.
- Shared-$T$ blocks: $\min_T \|C_{\mathrm{stack}} - O_{\mathrm{stack}} T\|_F$.
- Fit quality and permutation costs.

## Relative Frobenius error

`frob_rel(A, B)` implements $\|A - B\|_F / \|A\|_F$.

## Paper HMM error (Eq. 1)

`hmm_error(true_hmm, result)` aligns state labels then reports
([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)):

$$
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
$$

Optional $C(\pi)$ with `include_pi=True`. Evaluation alignment
(`align_fit_result`) is separate from internal cross-channel $T$-matching
([permutation matching](../permutation_matching.md)).

## JPT mismatch

$$
\begin{aligned}
\mathrm{total\_mismatch}
&=
\sum_n \|\hat P^{(n)} - P_{\mathrm{rec}}^{(n)}\|_F,
\\
\mathrm{normalized\_mismatch}
&=
\frac{\sum_n \|\hat P_{\mathrm{ref}}^{(n)} - P_{\mathrm{other}}^{(n)}\|_F}
     {\sum_n \|\hat P_{\mathrm{ref}}^{(n)}\|_F}.
\end{aligned}
$$

`jpt_error` wraps relative JPT reconstruction error for a fitted model.

## Sampling floor

$$
\frac{\|\hat P^{(m)} - P\|_F}{\|P\|_F}
$$

decreases with $m$ but stays positive. A structured rank-$K$ fit can sit
**closer to $P$** than $\hat P$ (denoising) while the residual to
$\hat P$ sits near that floor. How to read the demo panels:
[JPT — sampling floor and convergence](../theory/jpt.md#sampling-floor-and-convergence).
