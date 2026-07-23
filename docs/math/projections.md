# Simplex and column-stochastic projections

Code: [`hmm_lib/utils/math.py`](../../hmm_lib/utils/math.py).

HMM parameters live on probability simplices. After unconstrained or
least-squares updates, solvers project factors back onto valid
distributions.

## Probability simplex

The simplex in $\mathbb{R}^d$ is

$$
\Delta^{d-1}
=
\bigl\{
v\in\mathbb{R}^d
:
v_i\ge 0,\;
\mathbf{1}^\top v = 1
\bigr\}.
$$

Each column of $T$ and of $O^{(n)}$ is an element of $\Delta^{K-1}$
or $\Delta^{D-1}$ respectively; $\pi\in\Delta^{K-1}$.

## Fast absolute-value projection

`proj_col_stochastic(M)` (denoted $\psi$ in the docs):

$$
\psi(M)_{:k}
=
\frac{\lvert M_{:k}\rvert}
     {\mathbf{1}^\top\lvert M_{:k}\rvert}
\quad
\text{(or uniform if the column is ~0)}.
$$

Cheap and standard in CPD pipelines. It is **not** the Euclidean
projection onto the simplex (it applies $\lvert\cdot\rvert$ first).

## Exact Euclidean projection

`proj_simplex(v)` implements the $O(d\log d)$ algorithm of
([Duchi et al., 2008](../references.md#ref-duchi2008)):

$$
\Pi_{\Delta}(v)
=
\arg\min_{u\in\Delta^{d-1}}
\|u - v\|_2^2.
$$

`proj_col_simplex(M)` applies this to each column. Hard BCD solvers
expose `simplex_proj="abs"` (default, fast) vs `"exact"`.

## Where projections appear

| Location | What is projected |
|----------|-------------------|
| After ALS / LS factor updates | $A,B,C$ or $O$ columns |
| After $T$ least-squares / NNLS / pinv | columns of $T$ |
| $\rho$-momentum on $T$ | $T\leftarrow\psi(\rho T_{\mathrm{prev}}+(1-\rho)T_{\mathrm{new}})$ |
| Recovering HMM from CPD factors | $O=\psi(B)$, $T=\psi(\mathrm{pinv}(B)C)$ |

## Dead-column revival

BCD solvers optionally replace near-zero columns
($\mathbf{1}^\top M_{:k} < \texttt{min\_col\_sum}$) with a uniform
distribution so states do not permanently die during iteration.
