# Fit blocks

How each **fit block** updates $(A^{(n)}, O^{(n)}, C^{(n)})$ against the
empirical JPTs $^{(m)}\underline{\mathbf{P}}^{(n)}$, given the current shared
$(T,\pi)$ from the coupling block.

Parent: [combo taxonomy](combo_taxonomy.md). Notation: [CPD / Form 2](../theory/cpd.md),
[ALS / unfoldings](../math/tensor_ops.md). Code:
`hmm_lib/solvers/coupled/fit/`.

## Status (read this first)

| Status | Blocks |
|--------|--------|
| **Competitive** | **1** `als`, **2** `struct`, **3** `extrap`, **4** `sync` |
| **Experimental** | `delayed`, `bcd`, `moment_em` |
| **Written off** | `joint`, `cyclic`, `form2_mm` |
| **Future** | `form2_gn`, `prox_schedule`, `two_phase`, … |

Overnight combos use fits **1–4** only. **Experimental** ≠ written off:
experimental may return; written off will not as primary methods.

Sections below are ordered **competitive → experimental → written off →
future**.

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

**Taxonomy v2.** Competitive fits are **1** `als`, **2** `struct`
(registry `hybrid`), **3** `extrap`, **4** `sync`. Fit **1** is frozen.
`delayed`, `bcd`, and `moment_em` are **experimental**. `joint`,
`cyclic`, and `form2_mm` are **written off** (math kept below for
archive).

**Numbering on this page is v2 only:** **1** = `cpd_als`, **2** =
`hybrid`, **3** = `cpd_als_extrap`, **4** = `sync_cpd`. Non-competitive
fits are referred to by registry key and never by a number — under v1
some *were* numbered (old fit 2/3/5/7). Remap tables:
[combo taxonomy](combo_taxonomy.md#v1--v2-remap-aliases-still-accepted).

---

## Competitive fits

## 1 — `cpd_als` (short: `als`) — competitive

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

**Structural circularity.** The $(1-\alpha)$ term pulls $C$ toward $OT$
with the *current* shared $T$, so the stacked residual
$\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_F$ that couplings **b**–**f**
minimise is already partly satisfied by construction. At $\alpha=0.95$
the circular part is small (5 % of $C$); it is not a tautology as
$C\leftarrow OT$ would be (see [`bcd`](#bcd-short-bcd--experimental)).

**Used by.** Legacy Coupled (**1a**), ALS+NNLS (**1b**).

**Code.** `hmm_lib/solvers/coupled/fit/cpd_als.py`

---

## 2 — `hybrid` (short: **`struct`**) — competitive

**Idea.** Structured / hybrid $O$ block: build $A,C$ with the same
$\alpha$-blended ALS as Coupled, **then** update $O$ on mode 2 using
those $A,C$. All of $A,O,C$ are **persisted** on `SolverState` (the old
"ephemeral $A,C$" description of legacy `Structured_BCD` no longer
applies — the composable driver keeps them for the coupling block).
Registry key `hybrid`; legends use **`struct`**.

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
\psi\bigl(\mathrm{ALS}_{2}(\widehat{P}_{(2)};\, A, C)\bigr).
\end{aligned}
```

**Contrast with fit 1 and the experimental `bcd`**

| | **1** als | `bcd` *(exp)* | **2** struct |
|--|-----------|---------------|--------------|
| $A,C$ during $O$ update | free, just updated | Form-2 plugs only | $\alpha$-ALS then used for $O$ |
| Modes used | 1,2,3 | 2 (then 3 for the $C$ target) | 1,3, then 2 |
| Multilinear free CP? | yes | no | soft / hybrid |

**Writes.** Soft $A,C$ and updated $O$ — all persisted; $O$ additionally
goes through dead-column revival (`min_col_sum`).

**Used by.** Overnight: **2b**, **2d**. Legacy `Structured_BCD_CPD` =
**2b**. Mild-best stacked pairing was **2c** (struct/pinv; experimental
coupler) — not on the overnight panel.

**Code.** `hmm_lib/solvers/coupled/fit/hybrid.py`

---

## 3 — `cpd_als_extrap` (short: `extrap`) — competitive

**Idea.** Mild Bro-style **extrapolated** CP-ALS: cache the previous
*projected ALS proposals* (not the blended state) and take a small
Nesterov-like step before the $\alpha$ Form-2 blend. Taxonomy IDs
**3a–3h**.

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

with $\gamma=\texttt{momentum\_beta}$, clamped to $[0,0.25]$. Values in
$[0.05,0.2]$ work; $\gamma\approx 0.4$ overshoots and collapses accuracy
(the clamp is what stops it).

**$\gamma$ default depends on how you construct the solver.**

| Construction | $\gamma$ |
|--------------|----------|
| `make_named_solver("3c", …)` (any `3*` ID, `6*` alias, or a name resolving to `cpd_als_extrap`) | $0.1$ |
| `make_solver("cpd_als_extrap", …)` | $0.0$ — extrapolation **off** |
| either, with an explicit `momentum_beta=…` | your value |

`make_named_solver` only fills the default via `setdefault`, so an
explicit argument always wins. A bare `make_solver` run of fit **3** is
therefore plain ALS-with-blend unless you pass $\gamma$ yourself.

**Cache relabelling.** The block caches
$A_{\mathrm{ALS}}^{\mathrm{prev}}, O_{\mathrm{ALS}}^{\mathrm{prev}},
C_{\mathrm{ALS}}^{\mathrm{prev}}$ per channel, which are only meaningful
in a fixed state labelling. When a coupling block permutes a channel it
records the map in `state.channel_Pi`; at the top of the next fit step
the caches are permuted the same way ($F\leftarrow F\Pi^{\mathsf T}$) and
`channel_Pi` is cleared. Without this the extrapolation difference
$X_{\mathrm{ALS}}-X_{\mathrm{ALS}}^{\mathrm{prev}}$ would mix two
labellings after every relabelling — this is the one fit block that has
to cooperate with the coupling axis.

**Mild (measured).** $\approx 0.0176$ with **b**/**c**/**d**/**e**,
$0.0172$ with **g**, $0.0144$ with **h** — the best fit family on the
mild panel. Soft coupling (**3a**) is the outlier at $\approx 0.10$.

**Code.** `hmm_lib/solvers/coupled/fit/cpd_als_extrap.py`

---

## 4 — `sync_cpd` (short: `sync`) — competitive

**Idea.** Same inline Form-2 $\alpha$-blend ALS as fit **1** on each
channel JPT, but the emission update is a **second soft blend**: mode-2
ALS from $\widehat{P}_{(2)}$ mixed with a proposal from
**same-time cross-channel pairwise moments**. Keeps JPT + coupling
intact; adds product-emission synchrony that univariate triples never
see.

**Name.** Registry key `sync_cpd`, short `sync`, taxonomy fit **4**
(combos `4a`–`4h`; legend e.g. `4b — sync/nnls`). Prefer this over a
longer “cross-channel extended ALS” label — the distinctive ingredient
is the sync moment, not a new ALS variant.

### Cross-channel pair matrices

At a fixed time $t$, under product emissions

```math
M^{(n,n')}[a,b]
=
\mathbb{P}\bigl(Y_t^{(n)}=a,\, Y_t^{(n')}=b\bigr)
=
\sum_{k=1}^{K}
\pi_k\,
O^{(n)}[a,k]\,
O^{(n')}[b,k],
```

i.e. $M^{(n,n')}=O^{(n)}\,\mathrm{diag}(\pi)\,(O^{(n')})^{\top}$.
This is a $D\times D$ matrix (rank $\le K$), **not** a $D^N$ tensor and
**not** a $D\times D\times K$ object — $K$ is the CP / mixture rank.

Empirical estimate: histogram of synchronized pairs
$(y_t^{(n)}, y_t^{(n')})$ over $t=1,\ldots,m$. Builder:
`JPTBuilder.cross_channel_pairs` → `CrossChannelPairs` with array
shape $(N,N,D,D)$.

**Grid geometry.** $N(N-1)$ off-diagonal slots; $M^{(n',n)}=(M^{(n,n')})^{\top}$,
so $\tfrac12 N(N-1)$ unique matrices. Diagonal unused (would be the
marginal $\mathrm{diag}$-free $P(Y_t^{(n)})$ only).

**What pairwise gives up vs $D^N$.** The full same-time joint factors as
an $N$-mode CP of the $\{O^{(n)}\}$. Pairwise margins discard genuine
higher-order residual structure beyond the product model, and lose some
finite-sample efficiency vs counting the full tuple. Under an exact
product-emission HMM they are usually enough to identify the $\{O^{(n)}\}$
(with $N\ge 3$ and mild Kruskal-type conditions). For $D=200$, $N=150$,
$D^N$ is impossible; $D\times D$ pairs are the scalable surrogate.
Sample burden is $\sim D^2$ cells per pair (far lighter than a JPT’s
$D^3$, and incomparable to $D^N$).

**What pairs do *not* identify.** Transitions $T$. Same-time moments have
no lag. Shared $T$ still comes from JPT structure ($C\approx OT$) + the
coupling block.

### Per-channel outer step

**Requires** `cross_pairs` on `SolverContext` (pass
`cross_pairs=…` into `JPTSolver.fit`). Without it the fit block raises —
use fit **1** if you only have per-channel JPTs.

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
O_{\mathrm{sync}}
&\leftarrow
\psi\Bigl(
\frac{1}{N-1}
\sum_{n'\neq n}
\widehat{O}^{(n\mid n')}
\Bigr),
\\
O
&\leftarrow
\psi\bigl(
\alpha_{\mathrm{sync}}\, O_{\mathrm{ALS}}
+
(1-\alpha_{\mathrm{sync}})\, O_{\mathrm{sync}}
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
\bigr).
\end{aligned}
```

Partner proposal from the population identity
$M^{(n,n')}=O^{(n)}\,\mathrm{diag}(\pi)\,(O^{(n')})^{\top}$:

```math
\widehat{O}^{(n\mid n')}
=
M^{(n,n')}\,
\bigl(
\mathrm{diag}(\pi)\,(O^{(n')})^{\top}
\bigr)^{+}.
```

Channels are visited sequentially (Gauss–Seidel): later channels see
already-updated partners within the same outer fit step. That is the
“$N-1$ partners per channel” loop — one ALS pass per channel, then
$N-1$ pair proposals averaged into $O_{\mathrm{sync}}$.

Default $\alpha_{\mathrm{sync}}=\texttt{sync\_alpha}=0.95$.  The sync blend is
**skipped** whenever the previous coupling step permuted any channel
($n_{\mathrm{perm}}>0$ on ``state.last_n_perm``); only plain mode-2 ALS
runs until labels stabilise.  $\alpha$ (default $0.95$) still governs the
$A$/$C$ Form-2 blend exactly as in fit **1**.

### State labelling / permutations

The empirical pair matrix $M^{(n,n')}$ is **label-free** (it counts
$(y_t^{(n)}, y_t^{(n')})$). The sync **solve** is not: it assumes column
$k$ of $O^{(n)}$ and column $k$ of $O^{(n')}$ refer to the same hidden
state.

**No extra alignment inside the fit block.** Partner $O^{(n')}$ is read
off ``state.O`` as-is — same contract as stacked coupling, which stacks
$(O,C)$ without re-matching inside the fit step. The **coupling block**
aligns $(A,O,C)$ via $T$-probes **after every fit step**; at the start
of the next outer iteration all channels should share the coupling's
labelling.

**Does $M$ “fix” misalignment?** No. $M$ is fixed counts; a wrong
partner labelling still yields a valid-looking LS update for
$O^{(n)}$, but one that mixes co-occurrence mass across the wrong state
columns. Coupling can **reorder** columns on the next step; it does not
undo arbitrary corruption inside column values from a bad sync blend.

**Will it fail to converge?** Unlikely to diverge forever — coupling keeps
re-estimating $T$ and re-permuting. The realistic failure modes are
**slower convergence**, **permutation churn** (sync pushes $O$, coupling
swaps labels), or a **mediocre fixed point** if $\alpha_{\mathrm{sync}}$
is too high while labels are still wrong. Same class of risk as stacked
$C=OT$, but sync is **more sensitive** because it compares channels
directly during fit (univariate JPT ALS never does).

**Recommended mitigation — gate sync on perm stability:**

Sync runs only when ``state.last_n_perm == 0`` (set by the driver after
each coupling step).  While any channel is still being relabelled,
``sync_cpd`` reduces to fit **1** for that outer iteration.

**Writes.** Free $A,O,C$ (same contract as **1**). Coupling blocks are
unchanged.

**Bias–variance framing.** Extra HMM / product constraints push the
iterate onto the multivariate HMM manifold — usually good on synthetic
HMM data; on real processes that are only *approximately* HMM, stronger
structure can hurt likelihood fit while still helping a shared-$T$
parameter error if the approximation is useful.

**Code.** `hmm_lib/solvers/coupled/fit/sync_cpd.py`

---

## Experimental fits

## `cpd_als_delay` (short: `delayed`) — **experimental**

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
projection). No dead-column revival here.

**Mild (measured).** Very coupling-sensitive: $0.014$ with `perm_joint`,
$0.14$ with `stacked_nnls`, $0.86$ with `soft_probe`. The delayed blend
does not survive a weak coupler.

**Code.** `hmm_lib/solvers/coupled/fit/cpd_als_delay.py`

---

## `bcd` (short: `bcd`) — **experimental**

**Idea.** True **Form-2 block coordinate descent** on emissions: do
**not** treat $A,C$ as free CP factors during the $O$ update. Fix
$(T,\pi)$, set structural $A,C$ from Form 2 *inside* the $O$ solve, then
**write** state $A,C$ as targets suitable for coupling. All three of
$A,O,C$ are persisted on `SolverState` — the Form-2 plugs are internal
to the mode-2 step, not the stored values.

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

The mode-3 LS for $C$ is `mode3_C_target(P_(3), O, T, π)`, a
**data-driven** target — **not** $OT$. Using $C\leftarrow OT$ would make
any stacked solve $\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_{F}$
tautological: the coupling would recover exactly the $T$ it was handed.
The same concern in weaker form applies to fits **1**–**3**, whose
$(1-\alpha)$ blend makes $C$ *partly* circular; at $\alpha=0.95$ that is
a 5 % contamination rather than an identity.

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

**Writes.** All of $A,O,C$ persisted: $O$ optimized (with dead-column
revival), $A=\psi(\mathrm{Form2})$, $C=\psi(\texttt{mode3\_C\_target})$.

**Used by.** Legacy `PINV_BCD_CPD` = `bcd+stacked_pinv`, `NNLS_BCD_CPD`
= `bcd+stacked_nnls`, `Mirror_BCD_CPD` = `bcd+stacked_mirror`. These have
**no** competitive combo ID; see [hard_bcd](hard_bcd.md).

**Mild (measured).** Best cells are `bcd+perm_joint` $\approx 0.12$ and
`bcd+stacked_nnls` $\approx 0.15$; `bcd+stacked_pinv` $\approx 0.99$ and
the soft / consensus / form2 couplings collapse to $\gtrsim 1.4$.

**Code.** `hmm_lib/solvers/coupled/fit/bcd.py`

---

## `moment_em` (short: `moment_em`) — **experimental**

**Idea.** EM on empirical JPTs under Form-2 structure. Overlapping
windows share observations, so the JPT is **not** a genuine multinomial
likelihood over independent triples — this is a **pseudo-likelihood**,
and the usual EM monotonicity guarantee does not carry over.

**E-step.** With current $(O,T,\pi)$ build $A=\mathrm{Form2}(O,T,\pi)$
and $C=OT$ *internally*, form $Z_{abc}=\sum_k \pi_k A_{ak}O_{bk}C_{ck}$
and weights $W=P/\max(Z,\varepsilon)$.

**M-step.** Middle-slice soft counts
$\mathrm{soft}_{bk}=\sum_{a,c}W_{abc}\,\pi_k A_{ak}O_{bk}C_{ck}$ give
$O\leftarrow\psi(\mathrm{soft})$ with dead-column revival, repeated
`md_inner` times.

**Coupling targets written to state**

```math
A\leftarrow\psi(\mathrm{Form2}(O,T,\pi)),
\qquad
C\leftarrow\psi\bigl(\texttt{mode3\_C\_target}(P_{(3)},O,T,\pi)\bigr).
```

$C$ is the **data-driven** mode-3 target, **not** $OT$ — the internal
$C=OT$ above is used only inside the E-step. Writing $C=OT$ to state
would make the stacked couplings tautological (same argument as
[`bcd`](#bcd-short-bcd--experimental)).

This is **local-triple** EM (CPD mixture with HMM structure) — **not**
full-path Baum–Welch. Uses only `ctx.jpts` (no sequences).

**Mild (measured).** $0.52$ (with `em_bridge`) up to $2.9$; best cell is
far worse than any of **1**–**3**, and most couplings cost $20$–$50$ s
per trial. Cold-start pseudo-likelihood EM is not competitive here.

**Code.** `hmm_lib/solvers/coupled/fit/moment_em.py`

---

## Written-off fits

## `joint` (short: `joint`) — **written off**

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

**Writes.** Proximal-structured $A,O,C$ (no dead-column revival).

**Empirical note — the rewrite did not fix it.** The dualised ADMM-lite
version was weak on mild ($C_{\mathrm{total}}\gtrsim 1.7$); the proximal
rewrite has now been screened and lands at
$C_{\mathrm{total}}\approx 0.96$–$1.7$ across **every** coupling (best
`joint+stacked_mirror` $\approx 0.96$, worst `joint+combined_form2`
$\approx 1.71$). That is two orders of magnitude off fits **1**–**3**, so
`joint` is **written off** as a primary fit (mild $\approx 0.96$–$1.7$).
A $\lambda$-schedule (`prox_schedule` below) is the only salvage path
worth considering later.

**Code.** `hmm_lib/solvers/coupled/fit/joint.py`

---

Registry also exposes `cyclic` and `form2_mm`. They are **written off**
(not experimental): screened poorly on mild, not on the overnight panel,
and not expected back as primary fits. Code remains for ablation /
debugging only.

| Key | Short | Mild $C_{\mathrm{total}}$ (measured range) | Wall vs **1** |
|-----|-------|--------------------------------------------|---------------|
| `cpd_cyclic` | `cyclic` | $1.58$–$3.27$ | $0.04$–$54\,\mathrm{s}$ (stalls with cheap couplings) |
| `form2_mm` | `form2_mm` | $0.58$–$1.60$ | $\sim 18$–$69\,\mathrm{s}$ vs $\sim 2.5$–$4\,\mathrm{s}$ |

---

## `cpd_cyclic` (short: `cyclic`) — **written off**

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

**Why it failed.** Mild $C_{\mathrm{total}}$ stays $\gtrsim 1.58$. Early
single-pass versions also falsely “converged” in $\ll 1\,\mathrm{s}$
(almost no factor movement); multi-sweep fixes the clock for the
expensive couplings but not the error — cheap couplings still finish in
$\sim 0.05\,\mathrm{s}$ at $C_{\mathrm{total}}\approx 1.6$, which is the
same stall. Coordinate-cyclic ALS is a valid CPD variant, but here it
does not compete with full-matrix ALS (**1**). $O$ goes through
dead-column revival; $A,C$ do not.

**Code.** `hmm_lib/solvers/coupled/fit/cpd_cyclic.py`

---

## `form2_mm` (short: `form2_mm`) — **written off**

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

with $\eta=\texttt{md\_step\_O}$ and `md_inner` gradient steps. The
`SolverParams` default is $\eta=0.3$; the block falls back to $0.1$ only
when `md_step_O` $\le 0$. The mild smoke passes `md_step_O=0.1`
explicitly, so published mild numbers are the $0.1$ setting, not the
library default. $O$ also goes through dead-column revival each inner
step.

After $O$ updates, write the same coupling targets as `bcd`:

```math
A\leftarrow\psi(\mathrm{Form2}(O,T,\pi)),
\qquad
C\leftarrow\psi\bigl(\texttt{mode3\_C\_target}(P_{(3)},O,T,\pi)\bigr).
```

The gradient $\nabla_O L$ chains through $A=\mathrm{Form2}$, $B=O$, and
$C=OT$ (see `grad_O_moment_loss` in code).

**Why it failed.** Mild error $0.58$–$1.60$ depending on coupling, and
wall time $\sim 18$–$69\,\mathrm{s}$/trial (vs $\sim 2.5$–$4\,\mathrm{s}$
for **1**). Principled Form-2 moment matching, but too slow and too
inaccurate versus ALS / struct fits under the same coupling blocks. The
diagnosis is the frozen $T$ inside the PG, which is why the salvage
route is `form2_gn` (joint $(O,T)$) rather than tuning $\eta$.

**Code.** `hmm_lib/solvers/coupled/fit/form2_mm.py`

---

## Parameters (fit)

| Parameter | Blocks that read it | Role |
|-----------|---------------------|------|
| $\alpha$ (`alpha`) | **1**, **2**, **3**, `delayed`, `cyclic`, `joint`, `sync_cpd` | ALS vs structure blend weight (default $0.95$); `joint` uses it only to form $\lambda=\frac{1-\alpha}{\alpha}\lambda_A$ |
| `sync_alpha` | `sync_cpd` | Blend of mode-2 ALS vs pairwise sync on $O$ (default $0.95$); sync off unless previous coupling had $n_{\mathrm{perm}}=0$ |
| `o_passes` | `bcd` (mode-2 sweeps), `cyclic` ($K$-cycles) | Repeated inner sweeps |
| $\lambda_A$ (`lambda_A`) | `joint` | Proximal strength multiplier toward Form-2 / $OT$ (default $1.0$) |
| `momentum_beta` | **3** | Extrapolation $\gamma$ (clamped to $[0,0.25]$) |
| `md_step_O` | `form2_mm` | Normalized PG step $\eta$ (SolverParams default $0.3$; falls back to $0.1$ only if $\le 0$) |
| `md_inner` | `form2_mm` (PG steps), `moment_em` (EM sweeps) | Inner iterations |
| `simplex_proj` | all | `"abs"` column-stochastic vs `"exact"` simplex projection |
| `min_col_sum` | **2**, `bcd`, `cyclic`, `form2_mm`, `moment_em` | Dead-column revival — **not** applied by **1**, **3**, `delayed`, `joint` |

### Shared hyperparameters across axes

The two axes are independent in *structure* but **share one flat
`SolverParams`**, so a few names are overloaded:

| Name | Fit meaning | Coupling meaning |
|------|-------------|------------------|
| `momentum_beta` | fit **3**: extrapolation $\gamma$ | **b**: Nesterov step on $T$; `em_bridge`: mix toward $T_{\mathrm{prev}}$ |
| `lambda_A` | `joint`: proximal weight | **f**: Form-2 $A$ residual weight; `struct_T`: $\lambda_{\mathrm{stat}}$ |
| `md_inner` | `form2_mm`, `moment_em`: inner steps | **d**, **e**, **f**, **h**, `struct_T`: inner steps |
| `md_step_T` / `md_step_O` | `form2_mm` reads `md_step_O` | **d**, **e**, **f**, `struct_T` read `md_step_T` |

You cannot tune, say, `momentum_beta` for **3** without also changing
**b** in the combo **3b**. Sweep scripts that vary a shared knob are
varying it on both axes at once.

---

## Ranked future fit ideas

Design target: keep CP uniqueness (Kruskal-type free factors **or** an
identifiable Form-2 map) while tying updates more tightly to
$(O,T,\pi)$. Ranked by expected upside for accuracy / robustness:

| Rank | Sketch name | Idea | Why it might beat **1** / **2** |
|:----:|-------------|------|--------------------------------|
| **1** | `form2_gn` | Projected Gauss–Newton / LM on $\sum_n\|\widehat{P}^{(n)}-[\![\pi;\mathrm{Form2}(O^{(n)},T),O^{(n)},O^{(n)}T]\!]\|_F^2$ in $(O^{(n)},T)$ jointly | One honest Form-2 objective; full HMM structure; successor to failed `form2_mm` (which froze $T$ and used plain PG) |
| **2** | `prox_schedule` | `joint` proximal ALS with $\alpha\!\to\!1$ early (uniqueness) then anneal structural $\lambda$ up | Same proximal math already in `joint`, but the schedule exploits uniqueness first, structure second |
| **3** | `two_phase` | Pure ALS until CP residual stalls, then hard switch to Form-2 GN or `bcd` | Uniqueness first, structure second — harder schedule than the soft delayed blend (`delayed`) |
| **4** | `em_regularized_als` | Fit **1** plus a small penalty matching $(O,T)$ to Baum–Welch soft counts every $k$ iters | More HMM structure / noise robustness; still CPD-primary |
| **5** | `tied_struct` | $A^{(n)}=O^{(n)}G$, $C^{(n)}=O^{(n)}H$ with $H=T$, optimize $(O^{(n)},T)$ only | Identifiability from Form-2 constraints rather than free CP |

### Salvage notes on weak / written-off / experimental fits

| Fit | Salvage? | Verdict |
|-----|----------|---------|
| `cyclic` | No | Same CP objective, worse numerics — leave dead |
| `form2_mm` | **Yes, as `form2_gn`** | Fixed-$T$ PG is the failure mode; joint GN on $(O,T)$ is the interesting version |
| `joint` | Unclear | Proximal rewrite screened at $0.96$–$1.7$ on mild — the dualisation was not the only problem; try $\lambda$-annealing (`prox_schedule`) |
| `delayed` | Minor | Hard two-phase schedule may beat the soft delayed blend |
| `bcd` | Only with hard couplings | Usable with `perm_joint` / `stacked_nnls`; collapses under soft/pinv/form2 |
| `moment_em` | As a refinement stage | Pseudo-likelihood EM from a cold start is worse than ALS everywhere |

Fit **3** `extrap` is competitive but is acceleration, not structure: on
mild it matches or slightly beats **1** with most couplings and adds a
heavier tail with $\rho$-damped soft coupling.

### Recommended next fit to build

1. **`form2_gn`** — highest chance to beat **1**/**2** on hard regimes.  
2. **`prox_schedule`** — the only cheap idea left for `joint`.  
3. Do **not** add more soft $\alpha$-blend variants; **1**, **2**, **3**,
   and `delayed` already span that design space.
4. Fit **4** `sync` is already competitive on the overnight panel;
   keep screening under hard spread / heterogeneous channels.

---

## See also

- [Coupling blocks](coupling_blocks.md)
- [Combo taxonomy](combo_taxonomy.md)
- [CPD / Form 2](../theory/cpd.md)
- [Tensor ALS](../math/tensor_ops.md)
- [Promising sweep plan](promising_sweep_plan.md)
