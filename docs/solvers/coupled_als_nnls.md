# Coupled_ALS_NNLS_CPD

**Bridge between soft CoupledCPD and hard BCD:** the same
$\alpha$-blended factor updates as CoupledCPD, but the shared $T$ step
is a single stacked nonnegative least-squares solve across channels
instead of averaging $\mathrm{pinv}(B)C$.

Code: [`hmm_lib/solvers/cpd/coupled_als_nnls.py`](../../hmm_lib/solvers/cpd/coupled_als_nnls.py).

---

## Idea

| Aspect | Behaviour |
|--------|-----------|
| Factors $A,B,C$ | soft ($\alpha$-blend toward Form 2) |
| Shared $T$ | **hard joint LS** (NNLS) each outer iteration |

Use when soft factor updates are desirable but averaging per-channel
$T$ probes is too weak a coupler.

---

## Soft factor block

Identical spirit to [CoupledCPD](coupled.md):

```math
\begin{aligned}
A &\leftarrow \psi(\alpha A_{\mathrm{ALS}}+(1-\alpha)\,\mathrm{Form2}(B,T,\pi)), \\
B &\leftarrow \psi(B_{\mathrm{ALS}}), \\
C &\leftarrow \psi(\alpha C_{\mathrm{ALS}}+(1-\alpha)\, B T).
\end{aligned}
```

---

## $T$ block — stacked NNLS

Stack emission / mode-3 targets across channels:

```math
B_{\mathrm{stack}}
=
\begin{bmatrix} B^{(1)} \\ \vdots \\ B^{(N)} \end{bmatrix},
\qquad
C_{\mathrm{stack}}
=
\begin{bmatrix} C^{(1)} \\ \vdots \\ C^{(N)} \end{bmatrix}.
```

Solve (column-wise NNLS, then project to column-stochastic):

```math
\min_{T\ge 0}
\bigl\|
C_{\mathrm{stack}} - B_{\mathrm{stack}} T
\bigr\|_F.
```

Optional Tikhonov / identity shrink:

```math
T
\leftarrow
(1-w)\, T_{\mathrm{NNLS}} + w\, I_K,
\qquad
w=\frac{\lambda_T}{1+\lambda_T}.
```

Optional $\rho$-momentum (default $\rho=0$ here, unlike CoupledCPD’s
$0.85$). Channels are permutation-aligned before the stacked solve
([permutation matching](../permutation_matching.md)).

---

## API

```python
from hmm_lib.solvers import Coupled_ALS_NNLS_CPD

result = Coupled_ALS_NNLS_CPD(
    K=4, alpha=0.95, rho=0.0, lambda_T=0.0, max_iter=500
).fit(jpts)
```

| Parameter | Role |
|-----------|------|
| `alpha` | ALS vs Form-2 blend |
| `rho` | momentum on shared $T$ (often $0$) |
| `lambda_T` | shrink toward $`I_K`$ |
| `max_iter` | outer iterations |
| `perm_method` | cross-channel align backend |
