# Coupled_ALS_NNLS_CPD — combo **1b** (als/nnls)

**Taxonomy:** fit **1** `cpd_als` × coupling **b** `stacked_nnls`
([combo taxonomy](combo_taxonomy.md)). Prefer
`make_named_solver("1b", …)`.

**Bridge between soft CoupledCPD (**1a**) and hard stacked $T$:** the same
$\alpha$-blended factor updates as **1a**, but the shared $T$ step
is a single stacked nonnegative least-squares solve across channels
instead of averaging $\mathrm{pinv}(B)C$.

Code: legacy shim → `JPTSolver(fit=cpd_als, coupling=stacked_nnls)`.
Math: [fit 1](fit_blocks.md), [coupling b](coupling_blocks.md).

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

Channels are permutation-aligned before the stacked solve
([permutation matching](../permutation_matching.md)).

### $\rho$ does nothing here

`StackedNNLSCoupling` never reads `rho`. Only **a** `soft_probe`,
**g** `probe_consensus`, and the experimental `soft_perm` use it.
`make_named_solver("1b", …)` sets `rho=0.0` so that the recorded
parameters match the legacy class, but any value would give the same
fit — there is no "optional $\rho$-momentum on **1b**".

The one momentum that *is* live in this coupling is a Nesterov step:

```math
T \leftarrow \psi\bigl(T + \beta\,(T - T_{\mathrm{prev}})\bigr),
\qquad
\beta = \texttt{momentum\_beta}\ \ (\text{default } 0,\ \text{off}).
```

Note `momentum_beta` is shared with fit **3**, where it is the
extrapolation $\gamma$: in combo **3b** one field drives both, and
`make_named_solver` defaults it to $0.1$ for any extrap combo.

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
| `alpha` | ALS vs Form-2 blend (fit **1**) |
| `rho` | **inert** — accepted for legacy signature compatibility only |
| `momentum_beta` | Nesterov step on $T$ (default $0$) |
| `lambda_T` | shrink toward $`I_K`$ |
| `max_iter` | outer iterations |
| `perm_method` | cross-channel align backend |

Mild (measured): $C_{\mathrm{total}}\approx 0.027$ — the best stacked
pairing under fit **1**, second only to **1h** ($0.0145$).
