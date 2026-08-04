# Fit blocks

How each **fit block** updates $(A^{(n)}, O^{(n)}, C^{(n)})$ against the
empirical JPTs $^{(m)}\underline{\mathbf{P}}^{(n)}$, given the current shared
$(T,\pi)$ from the coupling block.

Parent: [combo taxonomy](combo_taxonomy.md). Notation: [CPD / Form 2](../theory/cpd.md),
[ALS / unfoldings](../math/tensor_ops.md). Code:
`hmm_lib/solvers/coupled/fit/`.

---

## Shared setup

Per channel $n=1,\ldots,N$, the third-order JPT has unfoldings

```math
\widehat{P}^{(n)}_{(1)},\quad
\widehat{P}^{(n)}_{(2)},\quad
\widehat{P}^{(n)}_{(3)}
\in\mathbb{R}^{D\times D^{2}}.
```

A weighted CP model is

```math
\widehat{P}^{(n)}
\approx
[\![\lambda;\, A^{(n)}, O^{(n)}, C^{(n)}]\!],
```

with column-stochastic factors (after projection $\psi$). Under **Form 2**
the HMM maps are

```math
\begin{aligned}
O^{(n)} &= B^{(n)}, \\
C^{(n)} &= O^{(n)} T, \\
A^{(n)}
&=
\mathrm{Form2}(O^{(n)},T,\pi)
:=
O^{(n)}\,\mathrm{diag}(\pi)\,T^{\top}\,
\mathrm{diag}(T\pi)^{-1}.
\end{aligned}
```

One ALS mode update (`als_update`) is the LS solve

```math
X^{\star}
=
\arg\min_{X}
\bigl\|
P_{(n)} - X\,(V\odot W)^{\top}
\bigr\|_{F}^{2},
```

then typically $X\leftarrow\psi(X^{\star})$ (column-stochastic /
simplex projection).

**Contract.** Every fit block **writes** $A,O,C$ on `SolverState`. The
coupling block then reads those matrices to update $T$.

Display short for fit **4** is **`struct`** (registry key remains
`hybrid`) so it is not confused with fit **5** `joint`.

---

## 1 — `cpd_als` (short: `als`)

**Idea.** Free CP factors with an **inline** soft pull toward Form 2:
blend happens *inside* each $A$ and $C$ update, before the next mode
sees the result. Emission $O$ is a plain mode-2 ALS step (no Form-2
blend on $O$).

**Per channel, one outer step**

```math
\begin{aligned}
A_{\mathrm{ALS}}
&\leftarrow
\mathrm{ALS}_{1}(\widehat{P}_{(1)};\, O, C),
\\
A
&\leftarrow
\psi\bigl(
\alpha\, A_{\mathrm{ALS}}
+
(1-\alpha)\,\mathrm{Form2}(O,T,\pi)
\bigr),
\\[0.5em]
O_{\mathrm{ALS}}
&\leftarrow
\mathrm{ALS}_{2}(\widehat{P}_{(2)};\, A, C),
\\
O
&\leftarrow
\psi(O_{\mathrm{ALS}}),
\\[0.5em]
C_{\mathrm{ALS}}
&\leftarrow
\mathrm{ALS}_{3}(\widehat{P}_{(3)};\, A, O),
\\
C
&\leftarrow
\psi\bigl(
\alpha\, C_{\mathrm{ALS}}
+
(1-\alpha)\, O T
\bigr).
\end{aligned}
```

Default $\alpha=0.95$: mostly data-driven ALS, light structural nudge.

**What it optimizes (informally).** Channel-wise CP residual with a
moving structural prior from the current shared $T$. It is **not** a
single constrained program; the blend is a fixed-point heuristic that
matches [CoupledCPD](coupled.md).

**Writes.** Free $A,O,C$ (persisted across outer iterations).

**Used by.** Legacy Coupled (**1+a**), ALS+NNLS (**1+b**). Empirically
the strongest fit family on mild and hard sweeps.

**Code.** `hmm_lib/solvers/coupled/fit/cpd_als.py`

---

## 2 — `cpd_als_delay` (short: `delayed`)

**Idea.** Same three unfoldings as **1**, but **decouple** the ALS
pass from the Form-2 projection: first a pure CP-ALS cycle on
$(A,O,C)$, then **one** delayed $\alpha$-blend on $A$ and $C$ only.
$O$ is never blended toward structure here.

**Per channel**

```math
\begin{aligned}
A &\leftarrow \psi\bigl(\mathrm{ALS}_{1}(\widehat{P}_{(1)};\, O, C)\bigr),
\\
O &\leftarrow \psi\bigl(\mathrm{ALS}_{2}(\widehat{P}_{(2)};\, A, C)\bigr),
\\
C &\leftarrow \psi\bigl(\mathrm{ALS}_{3}(\widehat{P}_{(3)};\, A, O)\bigr),
\\[0.5em]
A &\leftarrow
\psi\bigl(
\alpha\, A + (1-\alpha)\,\mathrm{Form2}(O,T,\pi)
\bigr),
\\
C &\leftarrow
\psi\bigl(
\alpha\, C + (1-\alpha)\, O T
\bigr).
\end{aligned}
```

**Why delay.** Inline blending (**1**) feeds a partially structured $A$
into the $O$ and $C$ ALS steps. Delayed blending lets the CP fit a
full free-factor residual first, then projects once. Hypothesis: cleaner
$O$ before the coupling block reads $(O,C)$.

**Writes.** Same as **1** (persisted free factors after the delayed
projection).

**Code.** `hmm_lib/solvers/coupled/fit/cpd_als_delay.py`

---

## 3 — `bcd` (short: `bcd`)

**Idea.** True **Form-2 block coordinate descent** on emissions: do
**not** treat $A,C$ as free CP factors during the $O$ update. Fix
$(T,\pi)$, set structural $A,C$ from Form 2, solve mode-2 LS for $O$,
then **replace** state $A,C$ with targets suitable for coupling.

**$O$ block** (optionally `o_passes` sweeps)

```math
\begin{aligned}
A_{\mathrm{tmp}}
&=
\mathrm{Form2}(O,T,\pi),
\qquad
C_{\mathrm{tmp}}
=
O T,
\\
O
&\leftarrow
\psi\Bigl(
\arg\min_{X}
\bigl\|
\widehat{P}_{(2)} - X\,(A_{\mathrm{tmp}}\odot C_{\mathrm{tmp}})^{\top}
\bigr\|_{F}^{2}
\Bigr).
\end{aligned}
```

**Populate $A,C$ for coupling** (after $O$ sweeps)

```math
\begin{aligned}
A
&\leftarrow
\psi\bigl(\mathrm{Form2}(O,T,\pi)\bigr),
\\
C
&\leftarrow
\psi\bigl(
\mathrm{ALS}_{3}(\widehat{P}_{(3)};\, A, O)
\bigr).
\end{aligned}
```

The mode-3 LS for $C$ is a **data-driven** target $C_{\mathrm{hat}}$ —
**not** $OT$. Using $C\leftarrow OT$ would make any stacked solve
$\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_{F}$ tautological.

**What it optimizes.** Approximate

```math
\min_{O^{(1:N)}}
\sum_{n}
\bigl\|
\widehat{P}^{(n)}
-
[\![\pi;\, \mathrm{Form2}(O^{(n)},T,\pi),\, O^{(n)},\, O^{(n)}T]\!]
\bigr\|_{F}
```

with $T$ held fixed inside the fit step (coupling updates $T$ next).

**Writes.** $O$ optimized; $A=\mathrm{Form2}$; $C=$ mode-3 LS target.

**Used by.** PINV (**3+c**), NNLS_BCD (**3+b**), Mirror (**3+d**).

**Code.** `hmm_lib/solvers/coupled/fit/bcd.py`

---

## 4 — `hybrid` (short: **`struct`**)

**Idea.** Structured / hybrid $O$ block: build $A,C$ with the same
$\alpha$-blended ALS as Coupled, **then** update $O$ on mode 2 using
those $A,C$. Persist the ALS $A,C$ (unlike legacy Structured which
treated them as ephemeral — the composable driver keeps them for
coupling). Registry key `hybrid`; legends use **`struct`**.

**Per channel**

Start from current $O$ and a structural $C\leftarrow OT$ seed, then:

```math
\begin{aligned}
A_{\mathrm{ALS}}
&\leftarrow
\mathrm{ALS}_{1}(\widehat{P}_{(1)};\, O,\, OT),
\\
A
&\leftarrow
\psi\bigl(
\alpha\, A_{\mathrm{ALS}}
+
(1-\alpha)\,\mathrm{Form2}(O,T,\pi)
\bigr),
\\[0.5em]
C_{\mathrm{ALS}}
&\leftarrow
\mathrm{ALS}_{3}(\widehat{P}_{(3)};\, A, O),
\\
C
&\leftarrow
\psi\bigl(
\alpha\, C_{\mathrm{ALS}}
+
(1-\alpha)\, O T
\bigr),
\\[0.5em]
O
&\leftarrow
\begin{cases}
\psi\bigl(\mathrm{ALS}_{2}(\widehat{P}_{(2)};\, A, C)\bigr),
& \texttt{use\_nnls\_O}=\mathrm{false},
\\[0.3em]
\text{column NNLS on }
\widehat{P}_{(2)}\approx O\,(A\odot C)^{\top},
& \texttt{use\_nnls\_O}=\mathrm{true}.
\end{cases}
\end{aligned}
```

The NNLS-$O$ variant cycles columns $j=1,\ldots,K$, solving a
nonnegative LS residual against the Khatri–Rao column
$(A\odot C)_{:j}$ and projecting onto the simplex.

**Contrast with 1 and 3**

| | **1** als | **3** bcd | **4** struct |
|--|-----------|-----------|--------------|
| $A,C$ during $O$ update | free, just updated | Form-2 only | $\alpha$-ALS then used for $O$ |
| Modes used | 1,2,3 | 2 (then 3 for $C$ target) | 1,3, then 2 |
| Multilinear free CP? | yes | no | soft / hybrid |

**Writes.** Soft $A,C$ and updated $O$ (all persisted).

**Used by.** Structured_BCD (**4+b**).

**Code.** `hmm_lib/solvers/coupled/fit/hybrid.py`

---

## 5 — `joint` (short: `joint`)

**Idea.** Keep CP uniqueness from the data ALS term, but pull $A$ and $C$
toward Form-2 / $OT$ **inside the normal equations** (proximal / ridge
ALS), not as a post-hoc convex mix of the unconstrained ALS solution.
This is the principled fix of the earlier dualised ADMM-lite version
(which clipped duals and stalled on the mild panel).

**Proximal ALS** (`proximal_als_update`) solves

```math
\min_X
\| P_{(n)} - X (V\odot W)^{\top} \|_F^2
+
\lambda \| X - X_{\mathrm{target}} \|_F^2
```

with closed form

```math
X
\leftarrow
\bigl(P_{(n)}(V\odot W) + \lambda X_{\mathrm{target}}\bigr)
\bigl((V^{\top}V)\ast(W^{\top}W) + \lambda I\bigr)^{\dagger}.
```

**Per channel**

```math
\begin{aligned}
\lambda
&=
\frac{1-\alpha}{\alpha}\,\lambda_A,
\\
A
&\leftarrow
\psi\Bigl(
\mathrm{proxALS}_{1}(\widehat{P}_{(1)}; O, C;\;
\mathrm{Form2}(O,T,\pi),\,\lambda)
\Bigr),
\\
O
&\leftarrow
\psi\bigl(\mathrm{ALS}_{2}(\widehat{P}_{(2)}; A, C)\bigr),
\\
C
&\leftarrow
\psi\Bigl(
\mathrm{proxALS}_{3}(\widehat{P}_{(3)}; A, O;\;
OT,\,\lambda)
\Bigr).
\end{aligned}
```

Defaults $\alpha=0.95$, $\lambda_A=1$ give $\lambda\approx 0.053$ (light
structural pull, comparable in strength to the soft convex blend but
honest in the normal equations).

**Writes.** Proximal-structured $A,O,C$.

**Empirical note.** The previous dualised version was weak on the mild
panel ($C_{\mathrm{total}}\gtrsim 1.7$). This proximal rewrite is the
intended fix; re-screen before promoting to overnight.

**Code.** `hmm_lib/solvers/coupled/fit/joint.py`

---

## Parameters (fit)

| Parameter | Blocks | Role |
|-----------|--------|------|
| $\alpha$ (`alpha`) | **1**, **2**, **4**, **5** | ALS vs structure blend weight (default $0.95$) |
| `o_passes` | **3**, `cyclic` | Repeated mode-2 / cyclic sweeps |
| `use_nnls_O` | **4** | Column NNLS instead of ALS for $O$ |
| $\lambda_A$ (`lambda_A`) | **5** | Proximal strength multiplier toward Form-2 / $OT$ |
| `momentum_beta` | `extrap` | Extrapolation $\gamma$ (clamped to $[0,0.25]$) |
| `md_step_O`, `md_inner` | `form2_mm` | PG step size / inner iters |
| `simplex_proj`, `min_col_sum` | all | Column projection / dead-column revival |

---

## Ranked future fit ideas

Design target: keep CP uniqueness (Kruskal-type free factors **or** an
identifiable Form-2 map) while tying updates more tightly to
$(O,T,\pi)$. Ranked by expected upside for accuracy / robustness:

| Rank | Sketch name | Idea | Why it might beat **1** / **4** |
|:----:|-------------|------|--------------------------------|
| **1** | `form2_gn` | Projected Gauss–Newton / LM on $\sum_n\|\widehat{P}^{(n)}-[\![\pi;\mathrm{Form2}(O^{(n)},T),O^{(n)},O^{(n)}T]\!]\|_F^2$ in $(O^{(n)},T)$ jointly | One honest Form-2 objective; full HMM structure; successor to failed `form2_mm` (which froze $T$ and used plain PG) |
| **2** | `prox_schedule` | Fit **5** proximal ALS with $\alpha\!\to\!1$ early (uniqueness) then anneal structural $\lambda$ up | Same proximal math already in **5**, but schedule exploits uniqueness then structure |
| **3** | `two_phase` | Pure ALS until CP residual stalls, then hard switch to Form-2 GN or **3** | Uniqueness first, structure second — harder schedule than delayed blend (**2**) |
| **4** | `em_regularized_als` | Fit **1** plus a small penalty matching $(O,T)$ to Baum–Welch soft counts every $k$ iters | More HMM structure / noise robustness; still CPD-primary |
| **5** | `tied_struct` | $A^{(n)}=O^{(n)}G$, $C^{(n)}=O^{(n)}H$ with $H=T$, optimize $(O^{(n)},T)$ only | Identifiability from Form-2 constraints rather than free CP |

### Salvage notes on unused / weak fits

| Fit | Salvage? | Verdict |
|-----|----------|---------|
| `extrap` | Only as tiny $\gamma$ on top of **1** with line search | Unlikely to beat **1**; acceleration, not structure |
| `cyclic` | No | Same CP objective, worse numerics — leave dead |
| `form2_mm` | **Yes, as `form2_gn`** | Fixed-$T$ PG is the failure mode; joint GN on $(O,T)$ is the interesting version |
| **5** joint (old dual) | **Fixed** via proximal ALS | Re-screen; if still weak, try $\lambda$-annealing (`prox_schedule`) |
| **2** delayed | Minor | Hard two-phase schedule may beat soft delayed blend |

### Recommended next fit to build

1. **`form2_gn`** — highest chance to beat **1**/**4** on hard regimes.  
2. Re-screen fixed **5** (`joint` proximal) before inventing more soft variants.  
3. **`prox_schedule`** if **5** is close but sticky.

---

## Fit **6** — `cpd_als_extrap` (short: `extrap`) — **promising**

**Idea.** Mild Bro-style **extrapolated** CP-ALS: cache the previous
*projected ALS proposals* (not the blended state) and take a small
Nesterov-like step before the $\alpha$ Form-2 blend. Taxonomy IDs
**6a–6g**; axis panel uses **6a** / **6b**.

**Per factor** $X\in\{A,O,C\}$ (structure only on $A,C$ as in fit **1**)

```math
\begin{aligned}
X_{\mathrm{ALS}}
&\leftarrow
\psi\bigl(\mathrm{ALS}(\ldots)\bigr),
\\
X_{\mathrm{ex}}
&\leftarrow
\psi\bigl(
X_{\mathrm{ALS}}
+
\gamma\,(X_{\mathrm{ALS}}-X_{\mathrm{ALS}}^{\mathrm{prev}})
\bigr),
\\
X
&\leftarrow
\begin{cases}
\alpha X_{\mathrm{ex}}+(1-\alpha)\,X_{\mathrm{struct}}
& X\in\{A,C\}, \\
X_{\mathrm{ex}}
& X=O,
\end{cases}
\end{aligned}
```

with $\gamma=\texttt{momentum\_beta}$ (smoke/sweeps: $0.1$; clamped to
$[0,0.25]$). Mild: ≈ fit **1** (sometimes a better median, heavier tail).
Fast enough for full axes; included because it may win off-mild.

**Code.** `hmm_lib/solvers/coupled/fit/cpd_als_extrap.py`

---

## Experimental fits (not in 1–6) — unused

Registry also exposes two exploratory fit blocks used only in the
mild combo panel. They are **not** in the promising overnight panel.

**Why unused.** On the mild screen, pairings give
$C_{\mathrm{total}}\gtrsim 1.5$, and `form2_mm` is $3$–$10\times$
slower per trial. Kept for ablation / debugging only.

| Key | Short | Mild $C_{\mathrm{total}}$ (typical) | Wall vs **1** |
|-----|-------|--------------------------------------|---------------|
| `cpd_cyclic` | `cyclic` | $\sim 1.5$–$2.8$ | often tiny time (stalls / weak move) |
| `form2_mm` | `form2_mm` | $\sim 1.4$–$1.6$ | $\sim 20$–$28\,\mathrm{s}$ vs $\sim 3\,\mathrm{s}$ |

See [promising sweep plan](promising_sweep_plan.md).

---

### `cpd_cyclic` (short: `cyclic`) — **unused**

**Idea.** **Column-cyclic** (rank-1 residual) CP-ALS: for each component
$k$, form the residual tensor that still needs that component, solve
three rank-1 LS updates, and soft-blend $A_{:k}$, $C_{:k}$ toward Form 2.
Repeat `o_passes` full $K$-cycles, then a final matrix-level $\alpha$
blend.

**Residual for column $k$**

```math
R
=
\widehat{P}
-
\sum_{\ell\neq k}
A_{:\ell}\otimes O_{:\ell}\otimes C_{:\ell},
```

i.e. subtract the current reconstruction and add back component $k$.
Mode-$n$ LS for the rank-1 factor against the other two vectors
$v,w$:

```math
x^{\star}
=
\frac{R_{(n)}\,(v\odot w)}{\|v\odot w\|_{2}^{2}+\varepsilon}.
```

**Per column** (then project)

```math
\begin{aligned}
A_{:k}
&\leftarrow
\psi\bigl(
\alpha\, a^{\star}
+
(1-\alpha)\, \mathrm{Form2}(O,T,\pi)_{:k}
\bigr),
\\
O_{:k}
&\leftarrow
\psi(o^{\star}),
\\
C_{:k}
&\leftarrow
\psi\bigl(
\alpha\, c^{\star}
+
(1-\alpha)\, (OT)_{:k}
\bigr).
\end{aligned}
```

**Final matrix blend** after the sweeps (same spirit as delayed
structure):

```math
A\leftarrow\psi(\alpha A+(1-\alpha)\mathrm{Form2}),
\quad
C\leftarrow\psi(\alpha C+(1-\alpha)OT).
```

**Why it failed.** Mild $C_{\mathrm{total}}$ stays $\gtrsim 1.5$. Early
single-pass versions also falsely “converged” in $\ll 1\,\mathrm{s}$
(almost no factor movement); multi-sweep fixes the clock but not the
error. Coordinate-cyclic ALS is a valid CPD variant, but here it does
not compete with full-matrix ALS (**1**).

**Code.** `hmm_lib/solvers/coupled/fit/cpd_cyclic.py`

---

### `form2_mm` (short: `form2_mm`) — **unused**

**Idea.** Optimize emissions **directly** under Form-2 reconstruction
of the full JPT (moment matching / projected gradient), not free-factor
CPD. Optional mode-2 ALS warm-start each outer step, then normalized
projected gradient on

```math
L(O)
=
\tfrac12
\bigl\|
\widehat{P}
-
[\![\pi;\, \mathrm{Form2}(O,T,\pi),\, O,\, OT]\!]
\bigr\|_{F}^{2}.
```

**Inner step** (Frobenius-normalized; raw grads are huge)

```math
\begin{aligned}
g
&=
\nabla_O L(O),
\\
O
&\leftarrow
\psi\Bigl(
O - \eta\,\frac{g}{\|g\|_{F}}
\Bigr),
\end{aligned}
```

with $\eta=\texttt{md\_step\_O}$ (default $0.1$) and
`md_inner` gradient steps. After $O$ updates, write coupling targets
exactly as in fit **3**:

```math
A\leftarrow\psi(\mathrm{Form2}(O,T,\pi)),
\qquad
C\leftarrow\psi(\mathrm{ALS}_{3}(P_{(3)};A,O)).
```

The gradient $\nabla_O L$ chains through $A=\mathrm{Form2}$, $B=O$, and
$C=OT$ (see `grad_O_moment_loss` in code).

**Why it failed.** Mild error $\sim 1.5$ with **every** coupling, and
wall time $\sim 20$–$28\,\mathrm{s}$/trial (vs $\sim 2.5$–$4\,\mathrm{s}$
for **1**). Principled Form-2 moment matching, but too slow and too
inaccurate versus ALS / struct fits under the same coupling blocks.

**Code.** `hmm_lib/solvers/coupled/fit/form2_mm.py`

---

## See also

- [Coupling blocks](coupling_blocks.md)
- [Combo taxonomy](combo_taxonomy.md)
- [CPD / Form 2](../theory/cpd.md)
- [Tensor ALS](../math/tensor_ops.md)
- [Promising sweep plan](promising_sweep_plan.md)
