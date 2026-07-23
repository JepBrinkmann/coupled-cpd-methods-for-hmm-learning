# Hard block-coordinate CPD

Codes:

- [`pinv_bcd_cpd.py`](../../hmm_lib/solvers/pinv_bcd_cpd.py) — `PINV_BCD_CPD`
- [`nnls_bcd_cpd.py`](../../hmm_lib/solvers/nnls_bcd_cpd.py) — `NNLS_BCD_CPD`
- [`mirror_bcd_cpd.py`](../../hmm_lib/solvers/mirror_bcd_cpd.py) — `Mirror_BCD_CPD`

These methods keep **one shared $T$** inside the loop. They share the
same BCD skeleton and differ only in the **block solvers** for $O$
and/or $T$.

## Shared BCD skeleton

Variables: shared $T,\pi$ and per-channel emissions $O^{(n)}$
(with Form-2 $A^{(n)}=\mathrm{Form2}(O^{(n)},T,\pi)$, $C^{(n)}=O^{(n)}T$).

Each outer iteration:

1. **Block $O$** — update emissions with $T$ held fixed.
2. **Align** — match channel labellings (via $T^{(n)}$ probes or $C$).
3. **Block $T$** — update shared $T$ from stacked targets
   $C_{\mathrm{hat}}^{(n)}\approx O^{(n)}T$.
4. $\pi\leftarrow\mathrm{stationary}(T)$; log reconstruction loss.

### Reconstruction loss logged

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

### Optional identity shrink on $T$

$$
T\leftarrow (1-w)T_{\mathrm{LS}}+w\,I_K,
\qquad
w=\frac{\lambda_T}{1+\lambda_T}.
$$

Also common: Nesterov-style `momentum_beta` on $T$, `min_col_sum` dead
column revival, `simplex_proj` in `{"abs","exact"}`.

---

## PINV_BCD_CPD

### O block

For each channel, with $A=\mathrm{Form2}(O,T,\pi)$ and $C=OT$ fixed
from the current $T$, run mode-2 ALS (optionally `o_passes` times):

$$
O^{(n)}
\leftarrow
\psi\Bigl(
\arg\min_X
\| \hat P^{(n)}_{(2)} - X\,(A\odot C)^\top \|_F^2
\Bigr).
$$

### T block — stacked pseudoinverse

$$
O_{\mathrm{stack}}
=
\begin{bmatrix} O^{(1)}\\ \vdots\\ O^{(N)} \end{bmatrix},
\quad
C_{\mathrm{stack}}
=
\begin{bmatrix} C_{\mathrm{hat}}^{(1)}\\ \vdots\\ C_{\mathrm{hat}}^{(N)} \end{bmatrix},
$$

$$
\min_T
\| C_{\mathrm{stack}} - O_{\mathrm{stack}} T \|_F
\quad\Longrightarrow\quad
T\leftarrow \mathrm{pinv}(O_{\mathrm{stack}})\, C_{\mathrm{stack}},
$$

then $\psi$ (and optional $\lambda_T$ shrink).

Fast closed form; can be unstable when emissions heavily overlap.

```python
from hmm_lib.solvers import PINV_BCD_CPD
PINV_BCD_CPD(K=4, max_iter=500, lambda_T=0.0).fit(jpts)
```

---

## NNLS_BCD_CPD

Same **O** skeleton as PINV. **T** uses column-wise
`scipy.optimize.nnls` on $(O_{\mathrm{stack}}, C_{\mathrm{stack}})$:

$$
\min_{T\ge 0}
\| C_{\mathrm{stack}} - O_{\mathrm{stack}} T \|_F
\quad\text{(per column)},
$$

then project to column-stochastic. Nonnegativity is enforced **inside**
the LS step (stricter than “pinv then clip”).

Periodic alignment via `align_channels_by_C` controlled by `align_freq`.

```python
from hmm_lib.solvers import NNLS_BCD_CPD
NNLS_BCD_CPD(K=4, max_iter=500, lambda_T=0.0).fit(jpts)
```

---

## Mirror_BCD_CPD

Hard shared-$T$ BCD, but **O** and **T** mix a least-squares proposal
with **mirror descent** (exponentiated gradient) on the simplex.

### Mirror descent on columns

For a loss $\mathcal{L}(X)$ with Euclidean gradient $G=\nabla_X\mathcal{L}$,
a mirror step with stepsize $\eta$ on probability columns is

$$
X_{:k}
\leftarrow
\psi\Bigl(
X_{:k}\odot\exp\bigl(-\eta\, G_{:k}\bigr)
\Bigr)
$$

(implemented in `hmm_lib.utils.math.mirror_descent`). Gradients come from

$$
\|P_{(2)} - O\,(A\odot C)^\top\|_F^2
\quad\text{and}\quad
\|C_{\mathrm{stack}} - O_{\mathrm{stack}} T\|_F^2.
$$

### LS / MD blend

$$
X
\leftarrow
\texttt{ls\_weight}\cdot X_{\mathrm{LS}}
+
(1-\texttt{ls\_weight})\cdot X_{\mathrm{MD}},
$$

default `ls_weight=0.6`. Stepsizes: `md_step_O`, `md_step_T`; inner MD
loops: `md_inner`.

Stays on simplex constraints by construction; useful when pure LS+clip
is unstable.

```python
from hmm_lib.solvers import Mirror_BCD_CPD
Mirror_BCD_CPD(K=4, ls_weight=0.6, max_iter=500).fit(jpts)
```

---

## PINV vs NNLS vs Mirror

| | PINV | NNLS | Mirror |
|--|------|------|--------|
| O update | mode-2 ALS | mode-2 ALS | ALS/LS + mirror mix |
| T update | stacked pinv | stacked NNLS | pinv/LS + mirror mix |
| Nonnegativity in T LS | after clip / $\psi$ | in NNLS | via MD + $\psi$ |
| Speed | fastest T | moderate | slower (inner MD) |

All three enforce a **hard** shared $T$ each outer iteration, unlike
[CoupledCPD](coupled.md)’s averaged probes.

For $A=BG$, $C=BH$ structure on top of hard BCD, see
[Structured_BCD_CPD](structured.md).
