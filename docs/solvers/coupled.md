# CoupledCPD (paper method) — combo **1a** (als/soft)

**Taxonomy:** fit **1** `cpd_als` × coupling **a** `soft_probe`
([combo taxonomy](combo_taxonomy.md)). Prefer
`make_named_solver("1a", …)` in new code.

**Soft coupling of channels through a shared transition matrix.**
Each channel runs ALS on its JPT; factors are $\alpha$-blended toward
Form-2 HMM structure; a single $T$ is maintained as a momentum average
of per-channel probes. This is the main soft method of
([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).

Code: legacy shim
[`hmm_lib/solvers/cpd/`](../../hmm_lib/solvers/cpd/) →
`JPTSolver(fit=cpd_als, coupling=soft_probe)`.
Math: [fit 1](fit_blocks.md), [coupling a](coupling_blocks.md).

---

## Idea

There is no single closed constrained program with a hard shared-$T$
block. The method iteratively reduces channel-wise CP residuals while
nudging factors toward

```math
B^{(n)}\approx O^{(n)},\quad
C^{(n)}\approx O^{(n)}T,\quad
A^{(n)}\approx\mathrm{Form2}(O^{(n)},T,\pi),
```

and keeping one $T$ via averaging (not a stacked least-squares solve).
Logged reconstruction uses Form-2 JPTs from the current
$(O^{(n)},T,\pi)$.

The three relations above are **targets**, not identities: the fit block
blends toward them with weight $1-\alpha$ and never writes $C\leftarrow OT$
outright. That distinction matters because the stacked couplings solve
for $T$ from the $C\approx OT$ residual, which would be vacuous if the
fit had already enforced it exactly (see
[fit blocks](fit_blocks.md#bcd-short-bcd--experimental)).

$\pi$ is always $\mathrm{stationary}(T)$ — this method never estimates it
from CP weights.

Good default for mild / medium emission overlap. **1a** is the weakest
cell in its own row on the mild panel ($0.105$ vs $0.027$ for **1b**);
it is kept as the paper baseline, not as the recommended pick. For
stronger couplings under the same fit, see
[ALS+NNLS](coupled_als_nnls.md) (**1b**) or **1c**–**1h**
([overview](overview.md)). The experimental `bcd` family is *not* the
step up it used to be described as ([hard_bcd](hard_bcd.md)).

---

## Outer iteration

Initialize factors / $T$ / $\pi$. Then repeat:

### 1. Soft factor updates (per channel)

```math
\begin{aligned}
A
&\leftarrow
\psi\bigl(
\alpha\, A_{\mathrm{ALS}}
+
(1-\alpha)\,\mathrm{Form2}(B,T,\pi)
\bigr),
\\
B
&\leftarrow
\psi(B_{\mathrm{ALS}}),
\\
C
&\leftarrow
\psi\bigl(
\alpha\, C_{\mathrm{ALS}}
+
(1-\alpha)\, B T
\bigr).
\end{aligned}
```

Here $`A_{\mathrm{ALS}},B_{\mathrm{ALS}},C_{\mathrm{ALS}}`$ are standard
mode-1/2/3 ALS updates on $\widehat{P}^{(n)}$. Default $\alpha=0.95$
(`DEFAULT_COUPLED_ALPHA`) — mostly data-driven, light structural pull.

### 2. Per-channel $T$ probes

```math
T^{(n)}
\leftarrow
\psi\bigl(\mathrm{pinv}(B^{(n)})\, C^{(n)}\bigr).
```

### 3. Align permutations

Match each $T^{(n)}$ to a reference labelling
([permutation matching](../permutation_matching.md)); permute $O^{(n)}$
(and factors) to follow. The default reference is the **previous shared
$T$** (`align_reference="prev_T"`), not channel 0.

### 4. Shared $T$ via $\rho$-momentum average

```math
T
\leftarrow
\psi\Bigl(
\rho\, T_{\mathrm{prev}}
+
(1-\rho)\,
\tfrac{1}{N}\sum_{n=1}^{N} T^{(n)}
\Bigr).
```

Default $\rho=0.85$. Then $\pi\leftarrow\mathrm{stationary}(T)$.

---

## Coupling strength

| Knob | Effect |
|------|--------|
| $\alpha\to 1$ | almost unconstrained ALS factors |
| $\alpha\to 0$ | factors forced to Form-2 given current $T$ |
| $\rho\to 1$ | slow-moving shared $T$ |
| $\rho\to 0$ | shared $T$ tracks the mean of probes immediately |

**Soft** means: $T$ is not the solution of a stacked
$`\min_T\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_F`$ each iteration
(contrast [ALS+NNLS](coupled_als_nnls.md) and the experimental
[Form-2 BCD](hard_bcd.md)). It refers to the **coupling** axis only —
fit **1** is equally "soft" under every coupling in **b**–**h**.

---

## API

```python
from hmm_lib.solvers import CoupledCPD

result = CoupledCPD(K=4, alpha=0.95, rho=0.85, max_iter=2500).fit(jpts)
```

| Parameter | Default | Role |
|-----------|---------|------|
| `alpha` | `0.95` | ALS vs structure blend |
| `rho` | `0.85` | momentum on shared $T$ |
| `max_iter` | `2500` | outer iterations |
| `tol` | `1e-15` | relative $`\|dT\|_F`$ stop |
| `perm_method` | `"brute"` | cross-channel align backend |
