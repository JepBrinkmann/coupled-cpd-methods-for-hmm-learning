# Simplex and column-stochastic projections

**HMM parameters live on probability simplices.** After unconstrained
or least-squares updates, solvers project factors back onto valid
distributions. The workhorse map $\psi$ takes absolute values and
renormalises columns; an exact Euclidean simplex projection is available
when needed.

Code: [`hmm_lib/utils/math/projections.py`](../../hmm_lib/utils/math/projections.py).

---

## Probability simplex

```math
\Delta^{d-1}
=
\bigl\{
v\in\mathbb{R}^d
:
v_i\ge 0,\;
\mathbf{1}^\top v = 1
\bigr\}.
```

| Object | Lives in |
|--------|----------|
| column of $T$ | $\Delta^{K-1}$ |
| column of $O^{(n)}$ | $\Delta^{D-1}$ |
| $\pi$ | $\Delta^{K-1}$ |

Column-stochastic matrices are exactly those whose columns lie in the
appropriate simplex.

---

## Fast absolute-value projection $\psi$

`proj_col_stochastic(M)`:

```math
\psi(M)_{:k}
=
\frac{\lvert M_{:k}\rvert}{s_k},
\qquad
s_k
=
\begin{cases}
\mathbf{1}^\top\lvert M_{:k}\rvert, & \mathbf{1}^\top\lvert M_{:k}\rvert \ge 10^{-15},\\
1, & \text{otherwise.}
\end{cases}
```

**Dead columns stay dead.** When a column's absolute sum falls below
$10^{-15}$, the divisor is replaced by $1$, so the column is returned as
(essentially) **zero** — $\psi$ does *not* substitute a uniform
distribution. The output is then only column-stochastic on the surviving
columns. Reviving collapsed states is a separate, opt-in step
(`revive_cols` / `min_col_sum`, below).

Cheap and standard in CPD pipelines. It is **not** the Euclidean
projection onto the simplex: it applies $\lvert\cdot\rvert$ first, which
flips negative mass rather than truncating it. For ALS proposals that
are already mostly nonnegative, the difference is small; for noisy
pseudoinverse $T$ updates, $\psi$ is a pragmatic regulariser.

---

## Exact Euclidean projection

`proj_simplex(v)` implements the $O(d\log d)$ algorithm of
([Duchi et al., 2008](../references.md#ref-duchi2008)):

```math
\Pi_{\Delta}(v)
=
\arg\min_{u\in\Delta^{d-1}}
\|u - v\|_2^2.
```

`proj_col_simplex(M)` applies this to each column. Hard BCD solvers
expose `simplex_proj="abs"` (default, fast) vs `"exact"`.

---

## Where projections appear

| Location | What is projected |
|----------|-------------------|
| After ALS / LS factor updates | $A,B,C$ or $O$ columns |
| After $T$ least-squares / NNLS / pinv | columns of $T$ |
| $\rho$-momentum on $T$ | $`T\leftarrow\psi(\rho T_{\mathrm{prev}}+(1-\rho)T_{\mathrm{new}})`$ |
| Recovering HMM from CPD factors | $O=\psi(B)$, $T=\psi(\mathrm{pinv}(B)C)$ |
| Soft structure blend | $`\psi(\alpha X_{\mathrm{ALS}}+(1-\alpha)X_{\mathrm{struct}})`$ |

---

## Dead-column revival

Because $\psi$ leaves collapsed columns at zero, BCD solvers optionally
replace near-zero columns
($`\mathbf{1}^\top M_{:k} < \texttt{min\_col\_sum}`$) with a uniform
distribution so states do not permanently die during iteration. This is
the *only* place uniform re-seeding happens; it is opt-in and independent
of $\psi$. Without it, a collapsed column of $O$ can lock a state out of
the CP model even if the true HMM uses it.

---

## Relation to mirror descent

Mirror / exponentiated-gradient updates on the simplex already stay in
$\Delta^{d-1}$ up to renormalisation; they still call $\psi$ (or an
equivalent normalise) after the multiplicative step. See the
`stacked_mirror` block in
[coupling blocks](../solvers/coupling_blocks.md) and
[hard BCD](../solvers/hard_bcd.md).
