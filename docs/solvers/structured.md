# Structured_BCD_CPD

**Hybrid between CoupledCPD and Form-2 BCD.** Like Form-2 BCD it only
**stores** $(O^{(n)},T,\pi)$ and uses the same hard stacked-NNLS $T$
block as `NNLS_BCD_CPD`. Unlike Form-2 BCD, the $O$ block first builds
ephemeral $A,C$ with $\alpha$-blended ALS on $P_{(1)}$ and $P_{(3)}$
(Coupled-style), then updates $B=O$ on $P_{(2)}$. Not free-factor CPD:
$A,C$ are discarded after each channel's fit pass.

Code: [`hmm_lib/solvers/cpd/structured_bcd.py`](../../hmm_lib/solvers/cpd/structured_bcd.py).

---

## Structural model

```math
P^{(n)}
\approx
[\![A^{(n)}, B^{(n)}, C^{(n)}]\!],
\qquad
B^{(n)}=O^{(n)},
```

```math
A^{(n)}=B^{(n)} G,
\qquad
C^{(n)}=B^{(n)} H,
```

with

```math
G
=
\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1},
\qquad
H=T.
```

This is Form 2 as right-multiplication by $G$ and $H$:
$A=OG$, $C=OT$ ([CPD](../theory/cpd.md)). Soft $\alpha$ pulls ALS
proposals toward these structured maps without keeping free factors
across outer iterations.

---

## Outer iteration

### Fit block — ephemeral $A,C$, then $O$

With $T,\pi$ fixed, per channel (starting from $B\leftarrow O^{(n)}$):

```math
\begin{aligned}
A
&\leftarrow
\psi\bigl(
\alpha\, A_{\mathrm{ALS}}(P_{(1)})
+
(1-\alpha)\, B G
\bigr),
\\
C
&\leftarrow
\psi\bigl(
\alpha\, C_{\mathrm{ALS}}(P_{(3)})
+
(1-\alpha)\, B T
\bigr),
\\
B
&\leftarrow
\psi\Bigl(
\arg\min_X
\| P_{(2)} - X\,(A\odot C)^\top \|_F^2
\Bigr)
\quad\text{(or column-wise NNLS if }\texttt{use\_nnls\_O}\text{)}.
\end{aligned}
```

Then $O^{(n)}\leftarrow B$. The blended $A,C$ are **not** carried to
the next outer iteration or into the $T$ block.

### $T$ / $\pi$ / permutation block — same as NNLS_BCD

Align channels, then for each $n$ form a mode-3 LS target with
**Form-2** $A$ (not the soft-blended $A$ from above):

```math
C_{\mathrm{hat}}^{(n)}
\leftarrow
\arg\min_X
\| P_{(3)}^{(n)} - X\,(A_{\mathrm{Form2}}\odot O^{(n)})^\top \|_F^2.
```

Stacked NNLS:

```math
\min_{T\ge 0}
\| C_{\mathrm{stack}} - O_{\mathrm{stack}} T \|_F,
```

then $\psi$, optional $`\lambda_T`$ shrink, $\pi\leftarrow\mathrm{stationary}(T)$.

---

## How it differs

| Method | What is stored | Fit block | Shared $T$ |
|--------|----------------|-----------|------------|
| CoupledCPD | free $A,B,C$ | $\alpha$-ALS all modes | soft average of pinvs |
| PINV / NNLS BCD | $O,T,\pi$ | derive $A,C$; LS on $P_{(2)}$ only | hard ($C_{\mathrm{hat}}$, pinv/NNLS) |
| **Structured BCD** | $O,T,\pi$ | ephemeral $\alpha$-ALS on $A,C$ then $P_{(2)}$ for $O$ | hard ($C_{\mathrm{hat}}$, NNLS) — same as NNLS_BCD |

So: Coupled-like **fit**, Form-2-BCD-like **state and $T$ block**.

---

## API

```python
from hmm_lib.solvers import Structured_BCD_CPD

result = Structured_BCD_CPD(
    K=4, alpha=0.95, max_iter=500, lambda_T=0.0
).fit(jpts)
```

| Parameter | Role |
|-----------|------|
| `alpha` | blend ALS vs $BG$ / $BT$ in the ephemeral $A,C$ steps |
| `lambda_T` | shrink $T$ toward $`I_K`$ |
| `use_nnls_O` | NNLS instead of ALS for $B$ |
| `perm_method` | cross-channel align backend |
