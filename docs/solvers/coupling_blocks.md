# Coupling blocks

How each **coupling block** updates the **shared** transition matrix
$T$ (and $\pi$), given the current per-channel factors
$(A^{(n)}, O^{(n)}, C^{(n)})$ written by the fit block.

Parent: [combo taxonomy](combo_taxonomy.md). Matching:
[permutation](permutation_matching.md). Code:
`hmm_lib/solvers/coupled/coupling/`.

---

## Status (read this first)

| Status | Blocks |
|--------|--------|
| **Competitive** | **a** `soft`, **b** `nnls`, **d** `mirror`, **h** `perm_joint` |
| **Experimental** | **c** `pinv`, **f** `form2`, **g** `consensus` |
| **Written off** | **e** `manifold`, `soft_perm`, `struct_T`, `em_bridge` |
| **Future** | pair-consensus on $M$, … |

Overnight panel uses **a**/**b**/**d**/**h** only (see combo taxonomy).
**Experimental** ≠ written off: experimental may return; written off will
not as primary methods.

Sections below are ordered **competitive → experimental → written off →
future**.

---

## Shared setup

After a fit step, every channel has emissions $O^{(n)}\in\mathbb{R}^{D\times K}$
and a companion matrix $C^{(n)}$ (ALS factor, Form-2 $OT$, or mode-3 LS
target — depending on the fit). Soft probes and stacked methods both
start from the same algebraic relation suggested by Form 2:

```math
C^{(n)} \approx O^{(n)} T
\qquad\Rightarrow\qquad
T \approx (O^{(n)})^{+} C^{(n)}.
```

### Alignment (all blocks)

Hidden-state labels may differ across channels. Coupling blocks form
per-channel probes

```math
T^{(n)}
=
\psi\bigl(\mathrm{pinv}(O^{(n)})\, C^{(n)}\bigr),
```

align them to a common labelling (brute-force $K!$ or QAP on $T$), and
apply the same column permutation to $(A^{(n)},O^{(n)},C^{(n)})$. See
`align_AOC_by_T_probes`.

Every applied permutation is also accumulated into `state.channel_Pi`
(`record_channel_Pi`) so that fit blocks holding labelled caches — in
practice only fit **3** `extrap` — can bring those caches into the new
labelling on the next step.

**Letters here are taxonomy v2**: competitive **a**, **b**, **d**, **h**
(`perm_joint`). Experimental lettered couplings: **c**, **f**, **g**.
**Written off:** **e** `manifold`, plus unlettered `soft_perm`,
`struct_T`, `em_bridge` (v1 letters **h**/**i**/**k** — do not confuse
with current **h**). An archived combo id from that era does not mean
what the same string means now.

### Stacked system (**b**–**f**, **h**)

After alignment, stack channels vertically:

```math
O_{\mathrm{stack}}
=
\begin{bmatrix}
O^{(1)} \\ \vdots \\ O^{(N)}
\end{bmatrix}
\in\mathbb{R}^{ND\times K},
\qquad
C_{\mathrm{stack}}
=
\begin{bmatrix}
C^{(1)} \\ \vdots \\ C^{(N)}
\end{bmatrix}
\in\mathbb{R}^{ND\times K}.
```

The hard shared-$T$ least-squares problem is

```math
\min_{T\in\mathbb{R}^{K\times K}}
\|
C_{\mathrm{stack}} - O_{\mathrm{stack}} T
\|_{F}^{2}
\quad(+\;\text{constraints / regularizers}).
```

### Column projection and $\pi$

After any $T$ proposal,

```math
T \leftarrow \psi(T)
\quad\text{(column-stochastic or simplex)},
\qquad
\pi \leftarrow \mathrm{stationary}(T).
```

Optional identity shrink (`lambda_T`):

```math
T
\leftarrow
(1-w)\,T + w\, I_{K},
\qquad
w=\frac{\lambda_T}{1+\lambda_T}.
```

---

## Competitive couplings

## a — `soft_probe` (short: `soft`) — competitive

**Idea.** Do **not** solve a joint stacked LS. Average soft per-channel
probes with momentum toward the previous shared $T$.

**Update**

```math
\begin{aligned}
T^{(n)}
&\leftarrow
\psi\bigl(\mathrm{pinv}(O^{(n)})\, C^{(n)}\bigr),
\\
&\text{align }\{T^{(n)}\}\text{ and permute }(A,O,C),
\\
T_{\mathrm{avg}}
&=
\frac{1}{N}\sum_{n=1}^{N} T^{(n)},
\\
T
&\leftarrow
\psi\bigl(
\rho\, T_{\mathrm{prev}} + (1-\rho)\, T_{\mathrm{avg}}
\bigr),
\\
\pi
&\leftarrow
\mathrm{stationary}(T).
\end{aligned}
```

Default $\rho=0.85$ (CoupledCPD). The blend is unconditional here, so
$\rho=0$ simply means "take the probe mean".

**Optional channel weights.** When `use_channel_weights=True` on
`SolverParams`, the soft average becomes a weighted mean
$T_{\mathrm{avg}}=\sum_n w_n T^{(n)}/\sum_n w_n$ with
$w_n\propto\max(\varepsilon,\,1-\phi(O^{(n)}))$ ($\phi$ = mean column
cosine overlap). Default is off (uniform). Stacked couplings (**b**–**f**,
**h**, experimental stack users) apply the same $w_n$ as
$\sqrt{w_n}$-row weights so the stacked LS matches
$\sum_n w_n\|C^{(n)}-O^{(n)}T\|_F^2$. Full write-up:
[channel weights](channel_weights.md).

**Interpretation.** Soft consensus: each channel votes a $T^{(n)}$ from
its own $(O,C)$; the shared $T$ is a convex combination of the previous
iterate and the mean vote. Robust under observation noise; can collapse
at large $K$ when probes disagree.

**Legacy.** `CoupledCPD` = **1a**.

**Code.** `soft_probe.py`

---

## b — `stacked_nnls` (short: `nnls`) — competitive

**Idea.** Hard shared $T$: solve the stacked LS with **nonnegativity**
column by column (NNLS), then project to stochastic columns.

**Update**

```math
\begin{aligned}
&\text{align via }T^{(n)}=\psi(\mathrm{pinv}(O^{(n)})C^{(n)}),
\\
\text{for }j=1,\ldots,K:\quad
T_{:j}
&\leftarrow
\arg\min_{x\ge 0}
\|
C_{\mathrm{stack},:j} - O_{\mathrm{stack}}\, x
\|_{2}^{2},
\\
T
&\leftarrow
\psi\bigl(\mathrm{shrink}_{\lambda_T}(T)\bigr),
\\
T
&\leftarrow
\psi\bigl(
T + \beta (T - T_{\mathrm{prev}})
\bigr)
\quad(\beta=\texttt{momentum\_beta}\ge 0).
\end{aligned}
```

**Interpretation.** Enforces $T\ge 0$ in the LS step (natural for
transitions) before $\psi$ renormalizes columns. Best stacked coupler for
fit **1** on mild ($0.027$) and historically the hard-spread champion.

**Legacy.** `Coupled_ALS_NNLS_CPD` = **1b**, `Structured_BCD_CPD` =
**2b**, `NNLS_BCD_CPD` = `bcd+stacked_nnls` *(experimental — no
competitive ID)*.

**$\rho$ is inert here.** This block never reads `rho`; the only momentum
is the optional Nesterov $\beta$ = `momentum_beta` above. `make_named_solver`
sets `rho=0.0` for `1b` / `coupled_als_nnls` purely so the recorded
params match the legacy class, not because it changes the update. Note
`momentum_beta` is the *same* field fit **3** uses as its extrapolation
$\gamma$, so in **3b** one number drives both.

**Code.** `stacked_nnls.py`

---

## d — `stacked_mirror` (short: `mirror`) — competitive

**Idea.** Mix a stacked LS proposal with a **mirror-descent**
(exponentiated-gradient) step on the probability simplex, so updates
stay closer to a simplex-native geometry.

**Update**

```math
\begin{aligned}
T_{\mathrm{LS}}
&=
\psi\bigl(
\mathrm{pinv}(O_{\mathrm{stack}})\, C_{\mathrm{stack}}
\bigr),
\\
R
&=
C_{\mathrm{stack}} - O_{\mathrm{stack}} T_{\mathrm{prev}},
\\
G
&=
- O_{\mathrm{stack}}^{\top} R
\quad\text{(Euclidean gradient of }\tfrac12\|R\|_{F}^{2}\text{)},
\\
T_{\mathrm{MD}}
&=
\mathrm{MirrorDescentSimplicial}(
T_{\mathrm{prev}},\, G;\,
\eta=\texttt{md\_step\_T},\,
n_{\mathrm{inner}}=\texttt{md\_inner}
),
\\
T
&\leftarrow
\psi\bigl(
w\, T_{\mathrm{LS}} + (1-w)\, T_{\mathrm{MD}}
\bigr),
\quad
w=\texttt{ls\_weight},
\\
T
&\leftarrow
\mathrm{shrink}_{\lambda_T}(T).
\end{aligned}
```

Default mix $w\approx 0.6$ (more LS than MD).

**Interpretation.** LS jumps toward the unconstrained minimizer; MD
follows the simplex geometry with multiplicative updates. The convex
combination trades speed vs. stability.

**Legacy.** `Mirror_BCD_CPD` = `bcd+stacked_mirror` *(experimental — no
competitive ID; `make_named_solver` defaults it to
`init="identity_perturbed"`)*.

Note the mirror-descent proposal is taken around `state.T` as written by
the previous coupling step, not around $T_{\mathrm{LS}}$.

**Code.** `stacked_mirror.py`

---

## h — `perm_joint` (short: `perm_joint`) — competitive

**Idea.** Alternate hard per-channel $T$-probe alignment onto the current
shared $T$ with stacked NNLS (`md_inner` rounds). Approximates a joint
objective over labelling and $T$ without soft permutations.

**Target (schematic)**

```math
\min_{T,\{P_n\}}
\sum_{n=1}^{N}
\bigl\|
C^{(n)} - O^{(n)}\, P_n T P_n^{\mathsf T}
\bigr\|_F^{2}
\quad(+\;\psi\text{ on }T).
```

In code, $P_n$ is applied to factors $(A,O,C)$ so that after alignment the
stacked problem is ordinary $C\approx O T$ in a common labelling.

**Update (repeat $n_{\mathrm{inner}}=\max(2,\,\texttt{md\_inner}+1)$)**

```math
\begin{aligned}
T^{(n)}
&\leftarrow
\psi\bigl(\mathrm{pinv}(O^{(n)})\, C^{(n)}\bigr),
\\
&\text{hard-align each }T^{(n)}\text{ onto current shared }T
\text{ (permute }A,O,C\text{)},
\\
T
&\leftarrow
\psi\bigl(
\mathrm{NNLS}(O_{\mathrm{stack}},\, C_{\mathrm{stack}})
\bigr).
\end{aligned}
```

Then $\lambda_T$ shrink, column revive, $\pi\leftarrow\mathrm{stationary}(T)$.

`make_named_solver` sets `md_inner=2` whenever the coupling is
`perm_joint`, giving $n_{\mathrm{inner}}=3$ align/NNLS rounds per outer
step. That is the cost: **h** is the slowest competitive coupler
($3$–$6\,\mathrm{s}$ on mild vs $\sim 2.4\,\mathrm{s}$ for **c**).

**Mild (measured).** Best or joint-best cell under every competitive
fit: **1h** $0.0145$, **2h** $0.0155$, **3h** $0.0144$. Under fit **2**
it is clearly ahead of the rest of the row.

**What not to do.** Soft-warp emissions instead of hard $P_n$ on probes
(see `soft_perm` failures). One global $P$ for all channels is also
wrong — still one $P_n$ per channel (see [alignment notes](#alignment-notes-shared-variables-only)).

**Code.** `perm_joint.py`

---

## Experimental couplings

## c — `stacked_pinv` (short: `pinv`) — **experimental**

**Idea.** Closed-form stacked least squares via the Moore–Penrose
pseudoinverse — fastest hard coupler, no nonnegativity in the LS step.

**Update**

```math
\begin{aligned}
&\text{align as above},
\\
T
&\leftarrow
O_{\mathrm{stack}}^{+}
C_{\mathrm{stack}}
=
\mathrm{pinv}(O_{\mathrm{stack}})\, C_{\mathrm{stack}},
\\
T
&\leftarrow
\psi\bigl(\mathrm{shrink}_{\lambda_T}(T)\bigr),
\\
&\text{revive near-zero columns if }\texttt{min\_col\_sum}>0.
\end{aligned}
```

**Interpretation.** Exact minimizer of the unconstrained Frobenius
problem $\min_T\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_{F}$. Negative
entries are fixed only by $\psi$. Can be fragile when emissions overlap
(poorly conditioned $O_{\mathrm{stack}}$).

**Legacy.** `PINV_BCD_CPD` = `bcd+stacked_pinv` *(experimental — no
competitive ID)*. The **v2** IDs **2c** / **3c** are struct/pinv and
extrap/pinv, **not** PINV_BCD.

**Code.** `stacked_pinv.py`

---

## f — `combined_form2` (short: `form2`) — **experimental**

**Idea.** Use **both** mode-3-style $C\approx OT$ **and** mode-1-style
$A\approx\mathrm{Form2}(O,T,\pi)$ to define one $T$. Warm-start with
stacked NNLS, then refine with gradients of the combined loss.

**Loss** (the implemented gradients are those of the $\tfrac12$-scaled
version, so $\lambda_A$ is the only relative weight that matters)

```math
\mathcal{L}(T)
=
\tfrac12
\sum_{n=1}^{N}
\| C^{(n)} - O^{(n)} T \|_{F}^{2}
+
\frac{\lambda_A}{2}
\sum_{n=1}^{N}
\|
A^{(n)} - \mathrm{Form2}(O^{(n)}, T, \pi(T))
\|_{F}^{2}.
```

**Update (schematic)**

1. Align; form $O_{\mathrm{stack}},C_{\mathrm{stack}}$.
2. Warm start: column NNLS as in **b**; $T\leftarrow\psi(T)$.
3. For $\max(3,\min(5,\texttt{md\_inner}+2))$ projected-gradient steps,
   recomputing $\pi=\mathrm{stationary}(T)$ at the top of each step but
   holding $\pi$ and $\mathrm{diag}(T\pi)^{-1}$ fixed **within** it:

```math
\begin{aligned}
\nabla_{C}
&=
- O_{\mathrm{stack}}^{\top}
(C_{\mathrm{stack}} - O_{\mathrm{stack}} T),
\\
\nabla_{A}
&=
\sum_{n}
\frac{\partial}{\partial T}
\|
A^{(n)}-\mathrm{Form2}(O^{(n)},T,\pi)
\|_{F}^{2},
\\
T
&\leftarrow
\psi\bigl(
T - \eta (\nabla_{C} + \lambda_A \nabla_{A})
\bigr).
\end{aligned}
```

4. Optional $\lambda_T$ shrink; $\pi\leftarrow\mathrm{stationary}(T)$.

**This is plain projected gradient descent, not Gauss–Newton.** There is
no Jacobian product, no normal-equation solve, and no line search — just
$T\leftarrow\psi(T-\eta\nabla)$ with $\eta=$ `md_step_T` (fallback
$0.1$). Freezing $\pi$ and $\mathrm{diag}(T\pi)^{-1}$ inside a step makes
$\nabla_A$ an *approximate* gradient (it drops the dependence of $\pi$ on
$T$), which is a deliberate simplification, not a second-order method.

**Interpretation.** Couplings **b**–**e** ignore $A$. Combined Form-2
pulls $T$ so that **both** the forward map $C\approx OT$ and the Bayes
Form-2 map for $A$ are consistent — higher upside when fit blocks leave
a meaningful free $A$ (fits **1** and **2**). On mild it is the weakest
stacked variant under all three competitive fits ($0.019$–$0.042$).

**Code.** `combined_form2.py`

---

## g — `probe_consensus` (short: `consensus`) — **experimental**

**Idea.** Robust soft coupling that **skips stacked LS**. Work only with
shared-$T$ probes (never emissions). Medoid-align, trim outlier
channels, average inliers. Optional $\rho$ toward $T_{\mathrm{prev}}$.

**Orbit distance** (labelling-invariant, $T$/$\pi$ only):

```math
d(T_a, T_b)
=
\min_{P}
\| T_a - P T_b P^{\mathsf T} \|_F
```

**Medoid reference** (avoids a bad channel 0):

```math
r^{\star}
=
\arg\min_r
\sum_{n\neq r}
d\bigl(T^{(r)}, T^{(n)}\bigr)
```

**Update**

```math
\begin{aligned}
T^{(n)}
&\leftarrow
\psi\bigl(\mathrm{pinv}(O^{(n)}) C^{(n)}\bigr),
\\
&\text{align all probes to medoid }r^{\star}
\text{ (permute }A,O,C\text{ too)},
\\
\mathcal{I}
&=
\{\,n : d_n \text{ among the closest }\texttt{keep\_frac}\text{ of channels}\,\},
\\
T_{\mathrm{avg}}
&=
\frac{1}{|\mathcal{I}|}
\sum_{n\in\mathcal{I}} T^{(n)}_{\mathrm{aligned}},
\\
T
&\leftarrow
\psi\bigl(
\rho\, T_{\mathrm{prev}} + (1-\rho)\, T_{\mathrm{avg}}
\bigr).
\end{aligned}
```

Default `consensus_keep_frac=0.75` (always keep $\ge 2$ channels when
$N\ge 2$).

**Interpretation.** Soft (**a**) averages *every* channel, outliers
included, onto whatever reference `align_reference` selects (by default
the previous shared $T$, not channel 0). Stacked (**b**–**f**) push that
same labelling into one LS. Consensus **rejects** bad channels and never
needs a perfect global stack — likely stronger under noise /
heterogeneous $N$.

**Important:** alignment still uses **only** $T$ probes. Emissions
differ per channel and are never a matching signal.

**Code.** `consensus.py`

---

## Written-off couplings

## e — `manifold_pg` (short: `manifold`) — **written off**

**Written off.** Worst lettered cell on mild under fit **2** (**2e**
$\approx 0.26$); no regime where it beat **b**/**d**/**h**.

**Idea.** Projected gradient descent on the **product of simplices**
(column-stochastic manifold): a few Euclidean gradient steps on the
stacked LS loss, each followed by $\psi$.

**Update**

```math
\begin{aligned}
T &\leftarrow T_{\mathrm{prev}},
\\
\text{for }i=1,\ldots,n_{\mathrm{inner}}:&\quad
\begin{aligned}
\nabla_T
&=
- O_{\mathrm{stack}}^{\top}
(C_{\mathrm{stack}} - O_{\mathrm{stack}} T),
\\
T
&\leftarrow
\psi(T - \eta\, \nabla_T),
\end{aligned}
\\
T
&\leftarrow
\mathrm{shrink}_{\lambda_T}(T).
\end{aligned}
```

Step size $\eta=\texttt{md\_step\_T}$ (fallback $0.1$).

**Interpretation.** Unlike **c**, never forms an unconstrained
pseudoinverse solution; unlike **d**, uses projected Euclidean steps
rather than mirror (multiplicative) geometry. Columns are coupled
through the shared residual but projected **independently** per column
(product manifold, not a joint Birkhoff-type constraint).

**Code.** `manifold_pg.py`

---

## `soft_perm` — **written off**

**Written off.** Medians can look like **h**, but means are $2$–$3\times$
worse; soft floor produces occasional blow-ups. Not returning as a
primary coupler.

> **Not taxonomy h.** Coupling **h** is
> [`perm_joint`](#h--perm_joint-short-perm_joint--competitive).
> `soft_perm` held the letter **h** under v1 and now has none.

**Idea.** Soft assignments over the joint row/column permutation orbit
$P T P^{\mathsf T}$ (Boltzmann weights on Frobenius cost to
$T_{\mathrm{prev}}$), annealed toward a **fixed soft/NNLS blend** — not
toward a hard permutation. Factors take the MAP perm; shared $T$ blends
the soft-aligned probe average with stacked NNLS. Purely JPT / factor
based (no sequences).

**Probes**

```math
T^{(n)}
=
\psi\bigl(\mathrm{pinv}(O^{(n)})\, C^{(n)}\bigr).
```

**Soft orbit (implemented; $K\le 7$ enumerates $K!$)**

For each channel, every permutation $p\in S_K$ yields an aligned probe
$T^{(n)}_p = T^{(n)}[p,p]$ (simultaneous row/column reorder). Costs and
Boltzmann weights vs $T_{\mathrm{ref}}=T_{\mathrm{prev}}$:

```math
\begin{aligned}
c_p
&=
\| T_{\mathrm{ref}} - T^{(n)}_p \|_F,
\\
\tilde c_p
&=
\frac{c_p - \min_{p'} c_{p'}}{\tau},
\\
w_p
&=
\frac{e^{-\tilde c_p}}{\sum_{p'} e^{-\tilde c_{p'}}},
\\
T^{(n)}_{\mathrm{soft}}
&=
\psi\Bigl(
\sum_p w_p\, T^{(n)}_p
\Bigr).
\end{aligned}
```

Temperature anneals with the outer iteration:
$\tau=\max(\tau_{\min},\,\tau_0\cdot 0.94^{t})$
(defaults $\tau_0{=}0.15$, $\tau_{\min}{=}0.01$).

**Factor update.** Apply the **MAP** permutation only
($p^{\star}=\arg\max_p w_p$) to $(A^{(n)},O^{(n)},C^{(n)})$ — not a soft
mix of factor columns.

**Shared $T$**

```math
\begin{aligned}
T_{\mathrm{avg}}
&=
\tfrac{1}{N}\sum_n T^{(n)}_{\mathrm{soft}},
\\
T_{\mathrm{soft}}
&=
\psi\bigl(
\rho\, T_{\mathrm{ref}} + (1-\rho)\, T_{\mathrm{avg}}
\bigr)
\quad(\rho>0),
\\
T_{\mathrm{NNLS}}
&=
\text{column NNLS on }(O_{\mathrm{stack}},C_{\mathrm{stack}}),
\\
T
&=
\psi\bigl(
w_{\mathrm{soft}}\, T_{\mathrm{soft}}
+
(1-w_{\mathrm{soft}})\, T_{\mathrm{NNLS}}
\bigr),
\quad
w_{\mathrm{soft}}=\mathrm{clip}(\tau/\tau_0,\,0.1,\,0.75).
\end{aligned}
```

Then optional $\lambda_T$ shrink; $\pi\leftarrow\mathrm{stationary}(T)$.
For $K>7$, fall back to hard `transition_alignment_Pi` + the same NNLS
blend (no $K!$ sum).

**The annealing does not reach a hard permutation.** Two separate things
anneal, and neither ends at a pure hard align:

- $\tau\to\tau_{\min}=0.01$ makes the Boltzmann weights $w_p$ sharp, so
  $T^{(n)}_{\mathrm{soft}}$ does approach the MAP-aligned probe.
- $w_{\mathrm{soft}}=\mathrm{clip}(\tau/\tau_0,0.1,0.75)$ is **floored at
  $0.1$**. At convergence the shared $T$ is permanently
  $0.1\,T_{\mathrm{soft}}+0.9\,T_{\mathrm{NNLS}}$.

So the steady state is a fixed blend of a probe average and a stacked
NNLS solve — closer to "**b** with a $10\,\%$ soft-probe leak" than to a
hard permutation method. Note the factor permutation *is* hard (MAP)
from the first iteration; only the $T$ estimate stays mixed.

**$\rho$ applies** (unlike **b**): the probe average is damped toward
$T_{\mathrm{ref}}$ when $\rho>0$.

**What not to do (tried; discarded).**

1. **Sinkhorn soft-warp of emissions.** Doubly-stochastic $S$ from a
   column-matching cost, then $O\leftarrow O S^{\mathsf T}$ (and same for
   $A,C$) before stacked NNLS. Soft remapping of emission columns
   destroyed the fit on mild data — emissions are **not** a shared
   labelling signal; only $T$-probes are.
2. **Early Sinkhorn on probes with soft factor scramble, late harden.**
   Same failure mode whenever factors are multiplied by a non-permutation
   $S$. Softness belongs on the **probe orbit average**, not on $O$.

**Regime.** Mid $K$ / early label ambiguity — see
[regime guide](#regime-guide-paired-with-fits-1-3).

**Code.** `soft_perm.py`

---

## `struct_T` — **written off**

**Written off.** Never best on mild; extra knobs (`lambda_A` collision
with fit `joint` / **f**). Not returning as a primary coupler.

**Idea.** After hard probe alignment and stacked-NNLS warm start, refine
$T$ by projected gradient with stationarity and stickiness **inside** the
objective (not only post-hoc $\lambda_T$ shrink).

**Alignment.** Hard probe align as in **b**–**e**
(`align_AOC_by_T_probes`).

**Warm start.** Column NNLS on $(O_{\mathrm{stack}},C_{\mathrm{stack}})$;
$T\leftarrow\psi(T)$; freeze $\pi\leftarrow\mathrm{stationary}(T)$ for the
inner loop.

**Loss** ($\pi$ frozen inside the step)

```math
\begin{aligned}
\mathcal{L}(T)
&=
\tfrac12
\| C_{\mathrm{stack}} - O_{\mathrm{stack}} T \|_F^{2}
+
\frac{\lambda_{\mathrm{stat}}}{2}
\| T\pi - \pi \|_2^{2}
+
\frac{\lambda_{\mathrm{stick}}}{2}
\| T - I_K \|_F^{2}.
\end{aligned}
```

Parameter map: $\lambda_{\mathrm{stat}}\leftarrow$ `lambda_A`,
$\lambda_{\mathrm{stick}}\leftarrow$ `lambda_T`. The in-code fallbacks
($0.1$ and $0.05$) only fire when the parameter is $\le 0$, and
**`lambda_A` defaults to $1.0$ in `SolverParams`** — so an untouched
solver runs $\lambda_{\mathrm{stat}}=1.0$, ten times the $0.1$ fallback.
`lambda_T` does default to $0$, so $\lambda_{\mathrm{stick}}=0.05$ is the
usual stickiness. The mild smoke sets both explicitly
(`lambda_T=0.05, lambda_A=0.1`), so its numbers are the $0.1$ setting,
not the library default.

Reusing `lambda_A` here collides with fit `joint` (proximal weight) and
coupling **f** (Form-2 $A$ residual weight): one field, three meanings.

**Gradient / update**

```math
\begin{aligned}
\nabla\mathcal{L}
&=
O_{\mathrm{stack}}^{\top}(O_{\mathrm{stack}} T - C_{\mathrm{stack}})
+
\lambda_{\mathrm{stat}}\,(T\pi-\pi)\,\pi^{\top}
+
\lambda_{\mathrm{stick}}\,(T-I_K),
\\
T
&\leftarrow
\psi\bigl(T - \eta\,\nabla\mathcal{L}\bigr)
\quad(n_{\mathrm{inner}}\text{ times}).
\end{aligned}
```

Defaults: $\eta=$ `md_step_T` (else $0.2$),
$n_{\mathrm{inner}}=\max(3,\,\texttt{md\_inner}+2)$. Then column revive;
$\pi\leftarrow\mathrm{stationary}(T)$ from the refined $T$.

**What not to do.** Treat stickiness / stationarity as a substitute for a
good stacked residual on **non-sticky** or cyclic generators — the priors
bias $T$ toward $I$ and can hurt when the true chain is far from sticky.
Also do not confuse this with post-hoc `apply_lambda_T` alone (**b**–**e**):
those shrink after an unconstrained / NNLS solve; **struct_T** puts the
penalty in the PG objective.

**Regime.** Sticky $T$, small $m$ / high $\varepsilon$ — see
[regime guide](#regime-guide-paired-with-fits-1-3).

**Code.** `struct_T.py`

---

## `em_bridge` — **written off**

**Written off.** Slow ($17$–$40\,\mathrm{s}$/trial); collapses under
extrap (**3**); no win over stacked / **h** under **1**/**2**.

**Idea.** JPT-only local-triple EM for shared $T$: Form-2 soft joint
posteriors aggregated across channels, then M-step column normalisation.
**Not** full-path Baum–Welch; never reads sequences.

**Alignment.** Hard probe align as in **b**–**e**.

**E-step (per channel).** With current shared $(T,\pi)$ and channel
emission $O^{(n)}$, build Form-2 factors and the CP reconstruction mass

```math
\begin{aligned}
A
&=
\mathrm{Form2}(O,T,\pi),
\\
C
&=
O T,
\\
Z_{abc}
&=
\sum_{k=1}^{K}
\pi_k\, A_{a k}\, O_{b k}\, C_{c k}.
\end{aligned}
```

Importance weights vs the empirical JPT $P=\widehat{P}^{(n)}$:

```math
W_{abc}
=
\frac{P_{abc}}{\max(Z_{abc},\,\varepsilon)}.
```

Expected transition counts $\xi\in\mathbb{R}^{K\times K}$ (rows = to,
columns = from), matching the code convention:

```math
\begin{aligned}
S_{ij}
&=
\sum_{a,b,c}
W_{abc}\,
A_{a j}\,
O_{b j}\,
O_{c i},
\\
\xi_{ij}
&=
T_{ij}\,
\pi_j\,
S_{ij}.
\end{aligned}
```

Sum $\xi$ over channels $n=1,\ldots,N$.

**M-step**

```math
T
\leftarrow
\psi(\xi)
\quad(+\;\text{optional }\lambda_T\text{ shrink}),
```

then optional momentum toward $T_{\mathrm{prev}}$ if
`momentum_beta`$\,>0$; $\pi\leftarrow\mathrm{stationary}(T)$.

**Interpretation.** This is EM for the *local triple* complete-data
model implied by Form 2, not for the full hidden path. Soft counts live
on $D^{3}$ bins, not on time indices.

**What not to do.**

1. **Drop in as a cold coupler under extrapolated ALS (fit **3**).**
   Mild `cpd_als_extrap+em_bridge` collapsed to $\approx 0.15$ (vs
   $0.018$ for stacked couplers under the same fit): aggressive factor
   motion leaves $Z$ / responsibilities mismatched to $\widehat{P}$, and
   the M-step then fights the fit. Under fits **1** / **2** it is fine
   ($0.016$–$0.017$) but costs $17$–$23\,\mathrm{s}$ per trial.
2. **Claim equivalence to multistream BW.** Full-path $\gamma_t,\xi_t$
   use the whole sequence; this bridge never sees $Y_{1:m}$.
3. **Feed sequence data into this block.** Scope is `ctx.jpts` only; BW
   stays a separate solver.

**Regime.** Warm-start refinement (fragile under **3**) — see
[regime guide](#regime-guide-paired-with-fits-1-3).

**Code.** `em_bridge.py`

---

## Alignment notes (shared variables only)

Cross-channel labelling **must** use shared objects ($T$ probes and/or
$\pi$), never $O$/$A$/$C$ columns — emissions are channel-specific, so
there is nothing to match on emission-shaped matrices.

**Already shipped:** probe-aligning couplings (**a**–**f**) default to
matching each probe onto the previous shared $T$
(`SolverParams.align_reference = "prev_T"`). Alternatives:
`"medoid"` (orbit-distance medoid among probes) and `"first"` (legacy
channel 0). Coupling **g** always medoid-aligns internally for its
trim-and-average step.

### Clarifications of common misunderstandings

1. **One shared permutation for all channels** would mean a single $P$
   applied to every channel’s labelling at once. That is wrong when
   each channel’s CPD may have its own state order. What we do (and
   keep) is: **each channel gets its own** $P_n$ matching that channel’s
   probe onto a reference labelling. “Joint multi-graph matching”
   means choosing those $\{P_n\}$ *consistently* (not independently to
   a bad reference), still **one $P_n$ per channel**.

2. **Aligning on $O$ or $A,B,C$** is ruled out: different channels have
   different emissions, so column matching on those matrices has no
   shared meaning.

---

## Regime guide (paired with fits 1-3)

Mild smoke ($K{=}4$, $D{=}30$, $N{=}5$, $m{=}10^6$, $\varepsilon{=}0.1$,
emission spread $2$) is a **friendly** JPT regime: almost any stacked-ish
coupler lands near $C_{\mathrm{total}}\approx 0.02$–$0.05$ under **1–3**.
Exclusion from the overnight panel therefore means “never best + cost /
knobs,” not “broken.” Fit colouring:

| Fit | Factors handed to coupling | Mild coupling takeaway |
|-----|----------------------------|------------------------|
| **1** `als` | Free-ish $O,C$; soft Form-2 $\alpha$-blend only | Every hard coupler beats soft (**1a** $0.105$ is the worst cell in the row) |
| **2** `struct` | Soft ALS on $A,C$ then mode-2 $O$ | **2h** clearly first, **2c** second; **2a** is only *fifth*; **2b** and **2e** fight the structure badly |
| **3** `extrap` | Cleanest $(O,C)$ | Almost any coupler works; **b**–**h** all within $0.014$–$0.019$, **3a** the lone outlier |

Mild medians over 5 runs, ranked within each fit (competitive couplings
only), from `tests/output/data/analysis/coupled_combo_mild.json`:

| Fit | Ranking (best → worst) |
|-----|------------------------|
| **1** | **h** $0.0145$ · **b** $0.0266$ · **e** $0.0297$ · **d** $0.0316$ · **c** $0.0316$ · **f** $0.0351$ · **g** $0.0697$ · **a** $0.1050$ |
| **2** | **h** $0.0155$ · **c** $0.0310$ · **g** $0.0362$ · **d** $0.0363$ · **a** $0.0386$ · **f** $0.0422$ · **b** $0.1019$ · **e** $0.2599$ |
| **3** | **h** $0.0144$ · **g** $0.0172$ · **d** $0.0176$ · **c** $0.0176$ · **b** $0.0176$ · **e** $0.0177$ · **f** $0.0189$ · **a** $0.1034$ |

### Where each coupling should win or lose

| Block | Mild **1–3** (measured medians) | Likely strong when… | Likely weak when… |
|-------|----------------------------------|---------------------|-------------------|
| **a** soft | **1** $0.105$, **2** $0.039$, **3** $0.103$ | High $\varepsilon$ / small $m$; early iters; wants $\rho$ damping | Clean data + good $O$ (worst cell under **1** and **3**); large $K$ with disagreeing probes |
| **b** nnls | **1** $0.027$, **2** $0.102$, **3** $0.018$ | $T\ge 0$ matters; mid-$\varepsilon$; larger $K$; sticky / sparse columns | Ill-conditioned / overlapping emissions; **2**, where $C$ is messy after the soft $A,C$ pass |
| **c** pinv | **1** $0.032$, **2** $0.031$, **3** $0.018$ | Well-conditioned stack (high emission spread, large $D$); best speed/accuracy trade | Low spread / $D\approx K$; tiny $m$; negatives before $\psi$ warp columns |
| **d** mirror | **1** $0.032$, **2** $0.036$, **3** $0.018$ | Noisy stack where one-shot pinv swings; want simplex-native steps | Pinv already stable (little upside); mistuned $\eta$ / `ls_weight` |
| **e** manifold | **1** $0.030$, **2** $0.260$, **3** $0.018$ | Cautious steps when the stack is noisy but soft averaging is too weak | Needs a big early jump; short `md_inner` from a bad warm start — **2e** is the worst competitive cell measured |
| **f** form2 | **1** $0.035$, **2** $0.042$, **3** $0.019$ | Asymmetric / sticky $T$ where $A\leftrightarrow T$ consistency matters; free $A$ (**1**, sometimes **2**) | $A$ already Form-2-tied or garbage ($\lambda_A$ fights data); last stacked variant in all three rows |
| **g** consensus | **1** $0.070$, **2** $0.036$, **3** $0.017$ | Large / heterogeneous $N$; channel SNR mismatch; label chaos | Small equal $N$ (nothing to trim); **1g** is well behind **1b**/**1c** |
| **h** perm_joint | **1** $0.0145$, **2** $0.0155$, **3** $0.0144$ | Best median under all three fits; labelling is the bottleneck; drifting labels | Slowest competitive coupler; **1h** has a fat tail (mean $0.032$ vs median $0.015$) |
| soft_perm *(written off)* | **1** $0.0145$, **2** $0.024$, **3** $0.0144$ | Mid $K$ (esp. $5$–$7$ enum); early iters with near-tie permutations | Medians look like **h**, but means are $2$–$3\times$ worse (**2** mean $0.081$) — the $10\,\%$ soft floor produces occasional bad runs |
| struct_T *(written off)* | **1** $0.032$, **2** $0.034$, **3** $0.026$ | **Sticky** generators (diag-dominant $T$); small $m$ / high $\varepsilon$ needing $\|T-I\|$ + stationarity priors | Non-sticky / cyclic $T$; wrong $\lambda_{\mathrm{stick}}$ / $\lambda_{\mathrm{stat}}$; never best anywhere |
| em_bridge *(written off)* | **1** $0.016$, **2** $0.017$, **3** $0.154$ | Local-triple likelihood refinement after a good init; EM-flavoured fits | Extrapolated ALS (**3**) fighting stale $Z$; $17$–$40\,\mathrm{s}$ per trial; model misspec vs full-path BW |

**Caveat on the written-off rows.** `soft_perm`, `struct_T`, and
`em_bridge` are not in `COUPLING_BLOCK_ORDER`, so
`tests/smoke/smoke_coupled_combos.py` only runs them when you pass them
explicitly via `--couplings` (`--include-experimental` adds experimental
*fits* only — not these). The numbers above come from runs that did
exactly that.

### Experimental couplings worth targeted stress (not overnight)

These inductive biases are **under-tested** on mild data — keep them
experimental, not written off:

| Coupling | HMM / experiment knob to stress | Why |
|----------|--------------------------------|-----|
| **g** consensus | ↑ $N$, heterogeneous channel SNR / $\varepsilon$ per stream | Trims outliers that soft (**a**) and stacked (**b–f**) cannot |
| **c** pinv | High spread / large $D$; speed vs NNLS | Old axis-panel pick; dropped for stability |
| **f** form2 | Strongly asymmetric / non-symmetric $T$; fits with free $A$ (**1**) | Combined $A$ residual only pays when $C=OT$ under-identifies |

**h** (perm_joint) and **d** (mirror) are already on the overnight panel.
Do **not** reopen written-off `soft_perm` / `struct_T` / `em_bridge` /
**e** as primary methods.

---

## Ranked future coupling ideas

All historical sketches shipped. Competitive survivors: **a**, **b**,
**d**, **h**. Experimental letters **c**, **f**, **g** may return.
Written-off blocks stay constructible for ablation only. The v1 letters
below are **dead** — listed only to decode archived sweep keys:

| v1 letter | Name | v2 status |
|-----------|------|-----------|
| **h** | `soft_perm` | **written off**, no letter (the letter **h** was reassigned) |
| **i** | `struct_T` | **written off**, no letter |
| **j** | `prev_T_anchor` | shipped as `align_reference="prev_T"`, not a block |
| **k** | `em_bridge` | **written off**, no letter |
| **l** | `perm_joint` | competitive **h** |

Because **h** moved from `soft_perm` to `perm_joint`, a stored key like
`1h` is ambiguous across eras. `canonicalize_method` maps the v1 spelling
`1l` → `1h`; it cannot rescue a v1 `1h`.

**Already shipped:** `prev_T` / `medoid` / `first` reference modes,
consensus (**g**), perm_joint (**h**).
Regime detail: [above](#regime-guide-paired-with-fits-1-3).

---

## Parameters (coupling)

| Parameter | Blocks that read it | Role |
|-----------|---------------------|------|
| $\rho$ (`rho`) | **a**, **g**, `soft_perm` | Momentum on shared $T$ vs probe average. **Inert everywhere else** — in particular **b** ignores it |
| $\lambda_T$ (`lambda_T`) | **b**–**h**, `soft_perm`, `em_bridge` | Shrink $T$ toward $I_K$ (post-hoc). **a** is the only block that never shrinks; `struct_T` repurposes the same field as $\lambda_{\mathrm{stick}}$ **inside** its loss instead |
| `lambda_A` | **f** ($A$-residual weight), `struct_T` ($\lambda_{\mathrm{stat}}$) | Default $1.0$; also read by fit `joint` |
| `momentum_beta` | **b** (Nesterov on $T$), `em_bridge` (mix toward $T_{\mathrm{prev}}$) | Also read by fit **3** as $\gamma$ |
| `ls_weight` | **d** | Mix weight LS vs mirror proposal (default $0.6$) |
| `md_step_T` | **d**, **e**, **f**, `struct_T` | Step size (**e**/**f** fall back to $0.1$, `struct_T` to $0.2$, if $\le 0$) |
| `md_inner` | **d**, **e**, **f**, **h**, `struct_T` | Inner iterations; **h** uses $\max(2,\texttt{md\_inner}+1)$, `struct_T` $\max(3,\texttt{md\_inner}+2)$, **f** $\max(3,\min(5,\texttt{md\_inner}+2))$ |
| `min_col_sum` | **c**, **h**, `struct_T` | Revive dead $T$ columns — the other blocks do not |
| `perm_method` | all | `brute` / `qap` for $T$-matching ($K>7$ path of `soft_perm` too) |
| `align_reference` | **a**–**f**, `struct_T`, `em_bridge` | `"prev_T"` (default), `"medoid"`, `"first"`. **g** forces medoid; **h** and `soft_perm` ignore it and always align onto the shared $T$ / $T_{\mathrm{prev}}$ |
| `consensus_keep_frac` | **g** | Fraction of inlier channels (default $0.75$) |
| `use_channel_weights` | **a**–**f**, **h**, `soft_perm`, `struct_T`, `em_bridge` | Bool (default `False`). Soft: weighted probe mean; stacked: $\sqrt{w_n}$ row scaling. Formula $w_n\propto\max(\varepsilon,1-\phi(O^{(n)}))$. **g** ignores it. Distinct from the legacy `channel_weights=` *list* on `align_AOC_by_T_probes` (CP $\lambda$ vectors). See [channel weights](channel_weights.md). |

### Parameters that are *not* live

| Parameter | Reality |
|-----------|---------|
| `align_freq` | Stored on `SolverParams` and accepted by `make_solver`, but **no composable coupling block reads it** — the driver realigns every outer iteration, unconditionally. It is honoured only inside `legacy/nnls_bcd.py` and `legacy/mirror_bcd.py`. Passing `align_freq=5` to `make_solver` changes nothing. |

### Shared fields with the fit axis

`momentum_beta`, `lambda_A`, `md_inner`, and `md_step_*` all live on one
flat `SolverParams` shared by both blocks. So **3b** cannot use a
different `momentum_beta` for the extrapolation and the Nesterov step,
and `joint+combined_form2` cannot separate the proximal weight from the
$A$-residual weight. Treat "the axes are independent" as a statement
about *structure*, not about hyperparameters.

---

## Which coupling reads what

| Block | Reads | Solves |
|-------|-------|--------|
| **a** soft | $O,C$ per channel | average of probes |
| **b** nnls | stacked $O,C$ | NNLS columns |
| **c** pinv | stacked $O,C$ | pseudoinverse LS |
| **d** mirror | stacked $O,C$ | LS + mirror mix |
| **e** manifold | stacked $O,C$ | projected gradient |
| **f** form2 | stacked $O,C$ **and** $A$ | NNLS warm start + combined grad |
| **g** consensus | $O,C$ → $T$-probes only | trimmed mean of medoid-aligned probes |
| **h** perm_joint | $O,C$ + shared $T$ | alternate hard $\{P_n\}$ + NNLS |
| `soft_perm` *(written off)* | $O,C$ + $T_{\mathrm{prev}}$ | soft orbit average + NNLS blend |
| `struct_T` *(written off)* | stacked $O,C$ | NNLS + PG with stickiness / stationarity |
| `em_bridge` *(written off)* | JPTs + $O,T,\pi$ | local-triple soft-count M-step |

Since every fit block writes $A,O,C$, there is **no** separate
“NNLS on factors” vs “NNLS on $(O,\hat C)$” method — only how $T$ is
solved.

**$\pi$ is never estimated.** Every coupling block ends with
$\pi\leftarrow\mathrm{stationary}(T)$, and the driver re-imposes it if a
block forgets. No coupled solver reads a CP weight vector $\lambda$ for
$\pi$; that only happens in `UncoupledCPD` ([uncoupled](uncoupled.md)).

---

## See also

- [Fit blocks](fit_blocks.md)
- [Combo taxonomy](combo_taxonomy.md)
- [Hard BCD (legacy)](hard_bcd.md)
- [CoupledCPD soft $T$](coupled.md)
- [Permutation matching](permutation_matching.md)
