# Form-2 block coordinate descent (PINV / NNLS / Mirror)

**Not CP-ALS.** These solvers work directly in HMM parameters
$(O^{(n)},T,\pi)$. They never maintain free CP factor matrices
$A^{(n)},C^{(n)}$: those are **derived** each step from Form-2
($A=\mathrm{Form2}(O,T,\pi)$, $C=OT$). The fit alternates a mode-2 LS
block on $P_{(2)}$ for $O^{(n)}$ and a stacked LS block for shared $T$
(using mode-3 LS targets $C_{\mathrm{hat}}^{(n)}$ from $P_{(3)}$).
Mode-1 ($P_{(1)}$) is never used. Variants differ only in how the
stacked $C_{\mathrm{hat}}\approx OT$ system is solved.

For CP-ALS methods with hard shared $T$, see
[Structured_BCD_CPD](structured.md). For the full taxonomy see
[overview](overview.md).

Codes:

- [`pinv_bcd.py`](../../hmm_lib/solvers/cpd/pinv_bcd.py) — `PINV_BCD_CPD`
- [`nnls_bcd.py`](../../hmm_lib/solvers/cpd/nnls_bcd.py) — `NNLS_BCD_CPD`
- [`mirror_bcd.py`](../../hmm_lib/solvers/cpd/mirror_bcd.py) — `Mirror_BCD_CPD`

For $A=BG$, $C=BH$ structure on top of hard BCD, see
[Structured_BCD_CPD](structured.md).

---

## Shared BCD skeleton

Variables: shared $T,\pi$ and per-channel emissions $O^{(n)}$.
Form-2 factors are **recomputed**, not stored:

```math
A^{(n)}=\mathrm{Form2}(O^{(n)},T,\pi),\qquad C^{(n)}=O^{(n)}T.
```

Each outer iteration:

1. **Block $O$** — mode-2 LS on $P_{(2)}$ for $O^{(n)}$, with $A,C$ fixed
   from current $(T,\pi)$ as above.
2. **Align** — match channel labellings (via $T^{(n)}$ probes or $C$).
3. **Block $T$** — mode-3 LS on $P_{(3)}$ gives $C_{\mathrm{hat}}^{(n)}$;
   update shared $T$ from stacked $C_{\mathrm{hat}}^{(n)}\approx O^{(n)}T$.
4. $\pi\leftarrow\mathrm{stationary}(T)$; log reconstruction loss.

### Reconstruction loss logged

```math
L
=
\sum_{n=1}^{N}
\bigl\|
\widehat{P}^{(n)}
-
[\![\pi;\, A^{(n)}, O^{(n)}, O^{(n)} T]\!]
\bigr\|_F.
```

### Optional identity shrink on $T$

```math
T\leftarrow (1-w)T_{\mathrm{LS}}+w\,I_K,
\qquad
w=\frac{\lambda_T}{1+\lambda_T}.
```

Also common: Nesterov-style `momentum_beta` on $T`, `min_col_sum` dead
column revival, `simplex_proj` in `{"abs","exact"}`
([projections](../math/projections.md)).

---

## PINV_BCD_CPD

Fast closed-form $T$ via stacked pseudoinverse. Can be unstable when
emissions heavily overlap.

### $O$ block

For each channel, with $A=\mathrm{Form2}(O,T,\pi)$ and $C=OT$ **derived**
(not free CP factors), run mode-2 LS on the unfolding $P_{(2)}$
(optionally `o_passes` times):

```math
O^{(n)}
\leftarrow
\psi\Bigl(
\arg\min_X
\| \widehat{P}^{(n)}_{(2)} - X\,(A\odot C)^\top \|_F^2
\Bigr).
```

### $T$ block — stacked pseudoinverse

```math
O_{\mathrm{stack}}
=
\begin{bmatrix} O^{(1)}\\ \vdots\\ O^{(N)} \end{bmatrix},
\quad
C_{\mathrm{stack}}
=
\begin{bmatrix} C_{\mathrm{hat}}^{(1)}\\ \vdots\\ C_{\mathrm{hat}}^{(N)} \end{bmatrix},
```

```math
\min_T
\| C_{\mathrm{stack}} - O_{\mathrm{stack}} T \|_F
\quad\Longrightarrow\quad
T\leftarrow \mathrm{pinv}(O_{\mathrm{stack}})\, C_{\mathrm{stack}},
```

then $\psi$ (and optional $`\lambda_T`$ shrink).

```python
from hmm_lib.solvers import PINV_BCD_CPD
PINV_BCD_CPD(K=4, max_iter=500, lambda_T=0.0).fit(jpts)
```

---

## NNLS_BCD_CPD

Same **$O$** skeleton as PINV. **$T$** uses column-wise
`scipy.optimize.nnls` on $`(O_{\mathrm{stack}}, C_{\mathrm{stack}})`$:

```math
\min_{T\ge 0}
\| C_{\mathrm{stack}} - O_{\mathrm{stack}} T \|_F
\quad\text{(per column)},
```

then project to column-stochastic. Nonnegativity is enforced **inside**
the LS step (stricter than “pinv then clip”).

Periodic alignment via `align_channels_by_C` controlled by `align_freq`.

```python
from hmm_lib.solvers import NNLS_BCD_CPD
NNLS_BCD_CPD(K=4, max_iter=500, lambda_T=0.0).fit(jpts)
```

---

## Mirror_BCD_CPD

Hard shared-$T$ BCD, but **$O$** and **$T$** mix a least-squares
proposal with **mirror descent** (exponentiated gradient) on the
simplex. Useful when pure LS+clip is unstable: updates stay on
probability columns by construction.

### Mirror descent on columns

For a loss $\mathcal{L}(X)$ with Euclidean gradient $`G=\nabla_X\mathcal{L}`$,
a mirror step with stepsize $\eta$ is

```math
X_{:k}
\leftarrow
\psi\Bigl(
X_{:k}\odot\exp\bigl(-\eta\, G_{:k}\bigr)
\Bigr)
```

(implemented in `hmm_lib.utils.math.mirror_descent`). Gradients come from

```math
\|P_{(2)} - O\,(A\odot C)^\top\|_F^2
\quad\text{and}\quad
\|C_{\mathrm{stack}} - O_{\mathrm{stack}} T\|_F^2.
```

### LS / MD blend

```math
X
\leftarrow
\texttt{ls\_weight}\cdot X_{\mathrm{LS}}
+
(1-\texttt{ls\_weight})\cdot X_{\mathrm{MD}},
```

default `ls_weight=0.6`. Stepsizes: `md_step_O`, `md_step_T`; inner MD
loops: `md_inner`.

```python
from hmm_lib.solvers import Mirror_BCD_CPD
Mirror_BCD_CPD(K=4, ls_weight=0.6, max_iter=500).fit(jpts)
```

---

## PINV vs NNLS vs Mirror

| | PINV | NNLS | Mirror |
|--|------|------|--------|
| $O$ update | mode-2 ALS | mode-2 ALS | ALS/LS + mirror mix |
| $T$ update | stacked pinv | stacked NNLS | pinv/LS + mirror mix |
| Nonnegativity in $T$ LS | after clip / $\psi$ | in NNLS | via MD + $\psi$ |
| Speed | fastest $T$ | moderate | slower (inner MD) |

All three enforce a **hard** shared $T$ each outer iteration. They are
Form-2 BCD, not CP-ALS — unlike [CoupledCPD](coupled.md), which maintains
free $A,B,C$ factors.
