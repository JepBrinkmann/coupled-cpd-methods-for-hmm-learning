# Coupled_ALS_NNLS_CPD

Code: [`hmm_lib/solvers/coupled_als_nnls_cpd.py`](../../hmm_lib/solvers/coupled_als_nnls_cpd.py).

Hybrid method: **same soft A/B/C updates as CoupledCPD**, but the shared
$T$ step is a **single stacked nonnegative least-squares** solve
across channels instead of averaging $\mathrm{pinv}(B)C$.

## Minimization ( $T$ block )

Stack emission / mode-3 targets across channels:

$$
B_{\mathrm{stack}}
=
\begin{bmatrix} B^{(1)} \\ \vdots \\ B^{(N)} \end{bmatrix},
\qquad
C_{\mathrm{stack}}
=
\begin{bmatrix} C^{(1)} \\ \vdots \\ C^{(N)} \end{bmatrix}.
$$

Solve (column-wise NNLS, then project to column-stochastic):

$$
\min_{T\ge 0}
\bigl\|
C_{\mathrm{stack}} - B_{\mathrm{stack}} T
\bigr\|_F.
$$

Optional Tikhonov / identity shrink:

$$
T
\leftarrow
(1-w)\, T_{\mathrm{NNLS}} + w\, I_K,
\qquad
w=\frac{\lambda_T}{1+\lambda_T}.
$$

Optional $\rho$-momentum (default $\rho=0$ here, unlike CoupledCPD’s
$0.85$).

## Soft factor block

Identical spirit to [CoupledCPD](coupled.md):

$$
\begin{aligned}
A &\leftarrow \psi(\alpha A_{\mathrm{ALS}}+(1-\alpha)\,\mathrm{Form2}(B,T,\pi)), \\
B &\leftarrow \psi(B_{\mathrm{ALS}}), \\
C &\leftarrow \psi(\alpha C_{\mathrm{ALS}}+(1-\alpha)\, B T).
\end{aligned}
$$

## Coupling

| Aspect | Behaviour |
|--------|-----------|
| Factors $A,B,C$ | soft ($\alpha$-blend) |
| Shared $T$ | **hard joint LS** (NNLS) each outer iter |

Bridge between soft CoupledCPD and the hard BCD family.

## API

```python
from hmm_lib.solvers import Coupled_ALS_NNLS_CPD

result = Coupled_ALS_NNLS_CPD(
    K=4, alpha=0.95, rho=0.0, lambda_T=0.0, max_iter=500
).fit(jpts)
```

## When to use

When soft factor updates are desirable but averaging per-channel
$\mathrm{pinv}(B)C$ is too weak a coupler for $T$.
