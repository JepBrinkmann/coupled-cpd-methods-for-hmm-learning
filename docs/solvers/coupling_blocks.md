# Coupling blocks

How each **coupling block** updates the **shared** transition matrix
$T$ (and $\pi$), given the current per-channel factors
$(A^{(n)}, O^{(n)}, C^{(n)})$ written by the fit block.

Parent: [combo taxonomy](combo_taxonomy.md). Matching:
[permutation](../permutation_matching.md). Code:
`hmm_lib/solvers/coupled/coupling/`.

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

### Stacked system (**b**–**f**)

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

## a — `soft_probe` (short: `soft`)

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

Default $\rho=0.85$ (CoupledCPD). Optional `channel_weights` replace the
uniform average.

**Interpretation.** Soft consensus: each channel votes a $T^{(n)}$ from
its own $(O,C)$; the shared $T$ is a convex combination of the previous
iterate and the mean vote. Robust under observation noise; can collapse
at large $K$ when probes disagree.

**Legacy.** CoupledCPD (**1+a**).

**Code.** `soft_probe.py`

---

## b — `stacked_nnls` (short: `nnls`)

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
transitions) before $\psi$ renormalizes columns. Strongest coupling in
spreads / mid-$\varepsilon$ / large-$K$ among implemented hard methods
when paired with fit **1**.

**Legacy.** Coupled_ALS_NNLS (**1+b**), NNLS_BCD (**3+b**),
Structured (**4+b**). ALS+NNLS typically uses $\rho=0$ (no soft
momentum; momentum here is the optional Nesterov $\beta$).

**Code.** `stacked_nnls.py`

---

## c — `stacked_pinv` (short: `pinv`)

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

**Legacy.** PINV_BCD (**3+c**).

**Code.** `stacked_pinv.py`

---

## d — `stacked_mirror` (short: `mirror`)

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

**Legacy.** Mirror_BCD (**3+d**).

**Code.** `stacked_mirror.py`

---

## e — `manifold_pg` (short: `manifold`)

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

## f — `combined_form2` (short: `form2`)

**Idea.** Use **both** mode-3-style $C\approx OT$ **and** mode-1-style
$A\approx\mathrm{Form2}(O,T,\pi)$ to define one $T$. Warm-start with
stacked NNLS, then refine with gradients of the combined loss.

**Loss**

```math
\mathcal{L}(T)
=
\sum_{n=1}^{N}
\| C^{(n)} - O^{(n)} T \|_{F}^{2}
+
\lambda_A
\sum_{n=1}^{N}
\|
A^{(n)} - \mathrm{Form2}(O^{(n)}, T, \pi(T))
\|_{F}^{2}.
```

**Update (schematic)**

1. Align; form $O_{\mathrm{stack}},C_{\mathrm{stack}}$.
2. Warm start: column NNLS as in **b**; $T\leftarrow\psi(T)$.
3. For a few refine steps (freeze $\pi=\mathrm{stationary}(T)$ inside
   the step — cheap Gauss–Newton-style approx):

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

**Interpretation.** Couplings **b**–**e** ignore $A$. Combined Form-2
pulls $T$ so that **both** the forward map $C\approx OT$ and the Bayes
Form-2 map for $A$ are consistent — higher upside when fit blocks leave
a meaningful free $A$ (especially **1** / **2** / **4**).

**Code.** `combined_form2.py`

---

## g — `probe_consensus` (short: `consensus`) — **implemented**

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

**Interpretation.** Soft (**a**) averages *every* channel (including
outliers) onto channel 0’s labelling. Stacked (**b**–**f**) trusts that
labelling into one LS. Consensus **rejects** bad channels and never
needs a perfect global stack — likely stronger under noise /
heterogeneous $N$.

**Important:** alignment still uses **only** $T$ probes. Emissions
differ per channel and are never a matching signal.

**Code.** `consensus.py`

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

## Ranked future coupling ideas

Expected upside for robustness / accuracy, given “shared $T$/$\pi$ only
for alignment” and “more HMM structure”:

| Rank | ID sketch | Name | Idea | Why promising |
|:----:|-----------|------|------|---------------|
| **1** | **h** | `soft_perm` | Replace hard $P_n$ by Sinkhorn (doubly-stochastic) soft assignments that anneal to a permutation; stack with soft-warped $(O,C)$ or average soft-aligned probes | Fixes brittle early alignment without using emissions |
| **2** | **i** | `struct_T` | Stacked solve with stationarity $\pi=T\pi$ and stickiness (shrink to $I_K$) built into the objective, not post-hoc | More HMM structure in the $T$ step itself |
| **3** | **j** | `prev_T_anchor` | ~~Align each probe to $T_{\mathrm{prev}}$~~ — **shipped** as `align_reference="prev_T"` (default) | Uses the running shared $T$ as labelling anchor |
| **4** | **k** | `em_bridge` | From current $(O,T)$, build soft state posteriors on short sequences / JPT-consistent counts; M-step for $T$ like BW, while fit stays CPD | Strong HMM structure; CPD uniqueness kept in the fit |
| **5** | **l** | `perm_joint` | Alternating minimisation $\min_{T,\{P_n\}}\sum_n\|C^{(n)}-O^{(n)} P_n T P_n^{\top}\|_F^2$ | Honest permutation-aware stack; heavier |

**Already implemented upgrades (do not re-propose):** `prev_T` / `medoid` /
`first` reference modes (**a**–**f**), consensus coupling (**g**).

### Recommended next coupling to build

1. **`h` soft_perm** — highest leverage on robustness.  
2. **`i` struct_T** — most “more HMM structure” per line of code on top of **b**.  
3. Re-screen **1g** (als/consensus) on noise and hard spread before inventing more.

---

## Parameters (coupling)

| Parameter | Blocks | Role |
|-----------|--------|------|
| $\rho$ (`rho`) | **a**, **g** | Momentum on shared $T$ vs probe average |
| `channel_weights` | **a** | Weighted probe average |
| $\lambda_T$ | **b**–**g** | Shrink $T$ toward $I_K$ |
| `momentum_beta` | **b** (optional) | Nesterov-style step after NNLS |
| `ls_weight` | **d** | Mix weight LS vs mirror proposal |
| `md_step_T`, `md_inner` | **d**, **e**, **f** | Step size / inner iterations |
| `align_freq` | **b**–**e** (drivers) | How often to realign channels |
| $\lambda_A$ | **f** | Weight of Form-2 $A$ residual vs $C=OT$ |
| `perm_method` | all | `brute` / `qap` for $T$-matching |
| `align_reference` | **a**–**f** | `"prev_T"` (default), `"medoid"`, or `"first"` (**g** forces medoid) |
| `consensus_keep_frac` | **g** | Fraction of inlier channels (default $0.75$) |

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

Once fit always writes $A,O,C$, there is **no** separate
“NNLS on factors” vs “NNLS on $(O,\hat C)$” method — only how $T$ is
solved.

---

## See also

- [Fit blocks](fit_blocks.md)
- [Combo taxonomy](combo_taxonomy.md)
- [Hard BCD (legacy)](hard_bcd.md)
- [CoupledCPD soft $T$](coupled.md)
- [Permutation matching](../permutation_matching.md)
