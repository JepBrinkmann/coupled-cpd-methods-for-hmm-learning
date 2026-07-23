# Structured_BCD_CPD

Code: [`hmm_lib/solvers/structured_bcd_cpd.py`](../../hmm_lib/solvers/structured_bcd_cpd.py).

Hard shared-$T$ BCD with the **strongest Form-2 factor structure**:
emissions $B=O$ generate $A$ and $C$ through fixed maps involving
$T$ and $\pi$.

## Structural model

$$
P^{(n)}
\approx
[\![A^{(n)}, B^{(n)}, C^{(n)}]\!],
\qquad
B^{(n)}=O^{(n)},
$$

$$
A^{(n)}=B^{(n)} G,
\qquad
C^{(n)}=B^{(n)} H,
$$

with

$$
G
=
\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1},
\qquad
H=T.
$$

This is exactly Form 2 written as right-multiplication by $G$ and $H$:
$A=OG$, $C=OT$.

## Minimization / BCD steps

Each outer iteration, with $T,\pi$ fixed, per channel:

### Soft structure on $A$ and $C$

$$
\begin{aligned}
A
&\leftarrow
\psi\bigl(
\alpha\, A_{\mathrm{ALS}}
+
(1-\alpha)\, \mathrm{Form2}(B,T,\pi)
\bigr)
=
\psi\bigl(
\alpha\, A_{\mathrm{ALS}}
+
(1-\alpha)\, B G
\bigr),
\\
C
&\leftarrow
\psi\bigl(
\alpha\, C_{\mathrm{ALS}}
+
(1-\alpha)\, B T
\bigr).
\end{aligned}
$$

### Emission block $B$

Mode-2 ALS (or optional column-wise NNLS if `use_nnls_O`):

$$
B
\leftarrow
\psi\Bigl(
\arg\min_X
\| \hat P_{(2)} - X\,(A\odot C)^\top \|_F^2
\Bigr).
$$

### Shared $T$ — stacked NNLS

Same joint problem as [NNLS_BCD](hard_bcd.md) / [ALS+NNLS](coupled_als_nnls.md):

$$
\min_{T\ge 0}
\| C_{\mathrm{stack}} - B_{\mathrm{stack}} T \|_F,
$$

then $\psi$, optional $\lambda_T$ shrink, $\pi\leftarrow\mathrm{stationary}(T)$.

## How it differs

| Method | Factor freedom | Shared $T$ |
|--------|----------------|--------------|
| CoupledCPD | soft A/B/C; $T$ = average of pinvs | soft |
| PINV / NNLS BCD | free $O$ under Form-2 $A,C$ for ALS | hard (pinv / NNLS) |
| **Structured BCD** | $A=BG$, $C=BH$ enforced (with $\alpha$-blend) | hard (NNLS) |

Still soft-$\alpha$ on $A$ and $C$, but $B$ and the joint $T$
step enforce HMM structure more rigidly than CoupledCPD.

## API

```python
from hmm_lib.solvers import Structured_BCD_CPD

result = Structured_BCD_CPD(
    K=4, alpha=0.95, max_iter=500, lambda_T=0.0
).fit(jpts)
```

| Parameter | Role |
|-----------|------|
| `alpha` | blend ALS vs $BG$ / $BT$ |
| `lambda_T` | shrink $T$ toward $I_K$ |
| `use_nnls_O` | NNLS instead of ALS for $B$ |
| `perm_method` | cross-channel align backend |

## When to use

Hard identification regimes (low emission spread, moderate $m$) where
you want maximum structural bias. Often compared against PINV/NNLS in
`sweep_hard_variants` and notebook `02_bcd_variants`.
