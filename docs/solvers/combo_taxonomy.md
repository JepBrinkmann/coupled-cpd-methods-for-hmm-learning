# Fit-block × Coupling-block taxonomy

Solvers decompose into two **largely independent** axes:

1. **Fit block (method)** — how factors / emissions are updated against
   the JPT data $\widehat{P}^{(n)}$.
2. **Coupling block (method)** — how a **shared** transition matrix
   $\hat T$ (and $\hat\pi$, channel label alignment) is imposed.

**Methods** are discrete algorithm choices (numbered fit blocks **1–5**,
lettered coupling blocks **a–f**). **Parameters** tune a method and are
not separate methods.

**Math detail (one page per axis):**

- [Fit blocks](fit_blocks.md) — ALS, delayed, BCD, struct, joint
- [Coupling blocks](coupling_blocks.md) — soft, nnls, pinv, mirror,
  manifold, form2

Scope of the composable framework: **coupled** JPT solvers only.
`UncoupledCPD` and `BaumWelch` stay as standalone legacy drivers.

Code lives under [`hmm_lib/solvers/coupled/`](#package-layout)
(legacy named classes still re-exported from `hmm_lib.solvers`).

See [overview](overview.md). Empirical claims use
**$C_{\mathrm{total}}=C(T)+C(O)$** from `tests/output/sweeps/`.

---

## Naming

| Role | Preferred name | Avoid |
|------|----------------|-------|
| Data / JPT update | **Fit block** | “CPD block” (BCD is not CPD) |
| Shared-$T$ update | **Coupling block** | “T block” |

Letter / number IDs are the stable references in docs and registry keys.

### Combo display names (plots / sweep JSON)

| Layer | Example | Rule |
|-------|---------|------|
| **Data key** | `1a`, `1b`, `4b` | `{fit_id}{coupling_id}` |
| **Legend** | `1a — als/soft` | `{id} — {fit_short}/{coupling_short}` |

Fit shorts: `als`, `delayed` (not `cpd_als_delay`), `bcd`, **`struct`**
(fit **4** / registry `hybrid` — kept distinct from **`joint`**), `joint`.

Coupling shorts: `soft`, `nnls`, `pinv`, `mirror`, `manifold`, `form2`.

Standalones stay `Uncoupled` / `BW_multistream`. See
`hmm_lib/solvers/coupled/naming.py`. Legacy sweep names
(`Coupled`, `Coupled_ALS_NNLS`, …) are accepted as aliases.

---

## Design decisions

### Persistent $A$, $O$, $C$ on `SolverState`

**Yes — persist all three.** Emission is stored only as $O$ (no separate
$B$; historically $B=O$). Fit blocks always leave $A$ and $C$ populated:

| Fit | How $A,C$ are set |
|-----|-------------------|
| **1** `cpd_als`, **2** `cpd_als_delay` | CP-ALS (with / after $\alpha$ blend) |
| **3** `bcd` | $A\leftarrow\mathrm{Form2}(O,T,\pi)$; $C\leftarrow$ mode-3 LS on $P_{(3)}$ (data target — **not** $OT$, or the stacked $T$ solve would be tautological) |
| **4** `hybrid` (`struct`) | Soft ALS for $A,C$, then mode-2 for $O$; keep the ALS $A,C$ on state |
| **5** `joint` | Soft ALS with dualized Form-2 / $OT$ targets |

**Ownership:**

| Owner | Writes |
|-------|--------|
| Fit block | $A$, $O$, $C$ |
| Coupling block | $T$, $\pi$; may permute columns of $A,O,C$ when aligning |
| Driver | `iter`, history; never invents $C$ vs $\hat C$ |

### No public $C$ vs $C_{\mathrm{hat}}$

The old split existed because fit **3** did not store $C$ and rebuilt a
mode-3 LS target inside the coupling step. That is a **fit-block
responsibility**, not a coupling parameter.

Outside fit/coupling, there is one matrix $C$ on state. Internally a fit
step may temporarily compute a mode-3 LS residual; what it **writes** is
still `state.C`.

Coupling always stacks $\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_F$
(or soft probes from $(O,C)$). If $C$ were somehow missing, a coupling
block could rebuild it as a last resort — prefer **always requiring fit
to populate $A,C$**.

### Stacked methods are solver-only differences

Once $O$ and $C$ are always on state, former “NNLS on factors” and “NNLS
on $(O,\hat C)$” are the **same** method: **`stacked_nnls`**. Same for
pinv / mirror / manifold — they differ only in how they solve

```math
\min_T \| C_{\mathrm{stack}} - O_{\mathrm{stack}} T \|_F
```

(plus projections / mirror mix), not in what tensors they read.

### Init and context

- **`SolverContext`**: frozen at `fit()` start — JPTs, unfoldings, $K,N,D$,
  rng, params. Never mutated during the run.
- **`init.build(ctx) → SolverState`**: outside fit/coupling; cold / warm /
  identity-perturbed starts.
- Fit and coupling only implement `step(state, ctx) → state`.

### Legacy out of scope

`UncoupledCPD`, `BaumWelch` remain raw modules (no coupling **a** /
reconcile in the coupled registry).

---

## Methods vs parameters

### Fit-block parameters

| Parameter | Applies to | Role |
|-----------|------------|------|
| **`alpha`** | **1**, **2**, **4**, **5** | ALS vs Form-2 blend on $A,C$. Default $0.95$. |
| **`use_nnls_O`** | **4** | NNLS instead of ALS for $O$. |
| **`o_passes`** | **3** | Repeated mode-2 $O$ sweeps. |
| **`lambda_A`** | **5** | Dual step $\beta$ on Form-2 residuals (also **f**). |

### Coupling-block parameters

| Parameter | Applies to | Role |
|-----------|------------|------|
| **`rho`** | **a**, **b** | Momentum on shared $T$. CoupledCPD default $0.85$; ALS+NNLS default $0$. |
| **`channel_weights`** | **a** | Weighted probe average. |
| **`lambda_T`** | **b**–**f** | Shrink $T$ toward $I_K$. |
| **`momentum_beta`** | **b**–**e** | Nesterov-style momentum after stacked solve. |
| **`ls_weight`** | **d** | LS vs mirror mix. |
| **`align_freq`** | **b**–**e** | How often to align channels. |
| **`lambda_A`** | **f** | Weight of $A=\mathrm{Form2}$ residual vs $C=OT$. |
| **`md_step_T`**, **`md_inner`** | **d**, **e**, **f** | Step size / inner iters for MD / PG / refine. |

Full math: [fit parameters](fit_blocks.md#parameters-fit),
[coupling parameters](coupling_blocks.md#parameters-coupling).

---

## Fit blocks (methods)

One-line summary; full update equations in [fit_blocks.md](fit_blocks.md).

| ID | Key | Short | Mechanism | Status |
|----|-----|-------|-----------|--------|
| **1** | `cpd_als` | `als` | Inline $\alpha$-blend CP-ALS; $O$ from mode-2 | Implemented |
| **2** | `cpd_als_delay` | `delayed` | Pure ALS cycle, **then** one $\alpha$ Form-2 projection | Implemented |
| **3** | `bcd` | `bcd` | Form-2 BCD on $O$; $A=\mathrm{Form2}$, $C=$ mode-3 LS | Implemented |
| **4** | `hybrid` | **`struct`** | Soft ALS on $A,C$ then mode-2 $O$; persist ALS $A,C$ | Implemented |
| **5** | `joint` | `joint` | Soft ALS + dualized Form-2 / $OT$ targets | Implemented |

### Sketch (per outer fit step)

```math
\begin{aligned}
\mathbf{1}\;\mathrm{als}:\quad
&A\leftarrow\psi(\alpha A_{\mathrm{ALS}}+(1-\alpha)\mathrm{Form2}),\;
O\leftarrow\psi(O_{\mathrm{ALS}}),\;
C\leftarrow\psi(\alpha C_{\mathrm{ALS}}+(1-\alpha)OT)
\\
\mathbf{2}\;\mathrm{delayed}:\quad
&(A,O,C)\leftarrow\text{pure ALS};\quad
\text{then one }A,C\text{ Form-2 blend}
\\
\mathbf{3}\;\mathrm{bcd}:\quad
&O\leftarrow\mathrm{ALS}_{2}(P_{(2)};\mathrm{Form2},OT);\quad
A\leftarrow\mathrm{Form2},\;
C\leftarrow\mathrm{ALS}_{3}(P_{(3)};A,O)
\\
\mathbf{4}\;\mathrm{struct}:\quad
&A,C\leftarrow\alpha\text{-ALS};\quad
O\leftarrow\mathrm{ALS}_{2}\text{ or NNLS}
\\
\mathbf{5}\;\mathrm{joint}:\quad
&\text{as }\mathbf{1}\text{ with Form-2}/OT\text{ dual shifts }U_A,U_C
\end{aligned}
```

### Fit block — estimated vs measured

| Block | Estimated | Measured |
|-------|-----------|----------|
| **1** `als` | Best general-purpose | **1+a** / **1+b** dominate sweeps |
| **2** `delayed` | Cleaner $O$ before structure | Mild: ok with **b**; weaker than **1** |
| **3** `bcd` | Principled; cold-start fragile | **3+c** weak on spread; **3+b** competitive |
| **4** `struct` | Strong structure during $O$ | Mild very strong with soft/pinv/mirror; hard spread weaker |
| **5** `joint` | One honest objective | Mild poor ($C\gtrsim 1$) |
| **6** `extrap` | Mild Bro ALS acceleration | Mild ≈ **1**; on promising panel (**6a**/**6b**); may win off-mild |

Still-experimental registry fits (`cyclic`, `form2_mm`) are documented
in [fit_blocks.md § Experimental](fit_blocks.md#experimental-fits-not-in-1-6--unused)
but **not** used in sweeps (mild $C\gtrsim 1.5$, and `form2_mm` is slow).

---

## Coupling blocks (methods)

One-line summary; full update equations in
[coupling_blocks.md](coupling_blocks.md).

| ID | Key | Short | Mechanism |
|----|-----|-------|-----------|
| **a** | `soft_probe` | `soft` | Per-channel $T^{(n)}\leftarrow\mathrm{pinv}(O)C$; align; $\rho$-momentum average |
| **b** | `stacked_nnls` | `nnls` | Column-wise NNLS on $\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_F$ |
| **c** | `stacked_pinv` | `pinv` | $T\leftarrow\mathrm{pinv}(O_{\mathrm{stack}})\,C_{\mathrm{stack}}$ |
| **d** | `stacked_mirror` | `mirror` | LS + mirror descent on the same stacked system |
| **e** | `manifold_pg` | `manifold` | Projected gradient on stacked LS + column simplex $\psi$ |
| **f** | `combined_form2` | `form2` | $\min_T \sum_n(\|C^{(n)}-O^{(n)}T\|^2+\lambda_A\|A^{(n)}-\mathrm{Form2}\|^2)$ |

All of **b–e** read the same fields $(O,C)$ (and **f** also $A$). No
`stacked_nnls_factors` vs `stacked_nnls_oc` split.

### Sketch (after alignment)

```math
\begin{aligned}
\mathbf{a}\;\mathrm{soft}:\quad
&T\leftarrow\psi\bigl(\rho T_{\mathrm{prev}}+(1-\rho)\tfrac1N\sum_n T^{(n)}\bigr)
\\
\mathbf{b}\;\mathrm{nnls}:\quad
&T_{:j}\leftarrow\mathrm{NNLS}(O_{\mathrm{stack}},C_{\mathrm{stack},:j})
\\
\mathbf{c}\;\mathrm{pinv}:\quad
&T\leftarrow O_{\mathrm{stack}}^{+} C_{\mathrm{stack}}
\\
\mathbf{d}\;\mathrm{mirror}:\quad
&T\leftarrow\psi\bigl(w T_{\mathrm{LS}}+(1-w)T_{\mathrm{MD}}\bigr)
\\
\mathbf{e}\;\mathrm{manifold}:\quad
&T\leftarrow\psi(T-\eta\nabla\tfrac12\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_F^2)
\\
\mathbf{f}\;\mathrm{form2}:\quad
&\text{NNLS warm start + grad of }\|C-OT\|^2+\lambda_A\|A-\mathrm{Form2}\|^2
\end{aligned}
```

### Coupling block — estimated vs measured

| Block | Estimated | Measured (legacy / mild) |
|-------|-----------|--------------------------|
| **a** | Stable under noise | **1+a** best noise sweep |
| **b** | Hard shared $T$ | **1+b** best spread / states / mid-$\varepsilon$ |
| **c** | Fast closed form | **3+c** weakest among old panel; fine under fit **1**/**4** on mild |
| **d** | Simplex-native stability | **3+d**; strong under fit **1**/**4** on mild |
| **e** | Product-simplex PG | Competitive under fit **1** on mild |
| **f** | Mode-1 + mode-3 for one $T$ | Competitive under fit **1**/**4** on mild |

---

## Implemented combos (legacy names → IDs)

| Code today | Fit | Coupling | Legend |
|------------|-----|----------|--------|
| `CoupledCPD` | **1** `cpd_als` | **a** `soft_probe` | `1a — als/soft` |
| `Coupled_ALS_NNLS_CPD` | **1** `cpd_als` | **b** `stacked_nnls` | `1b — als/nnls` |
| `PINV_BCD_CPD` | **3** `bcd` | **c** `stacked_pinv` | `3c — bcd/pinv` |
| `NNLS_BCD_CPD` | **3** `bcd` | **b** `stacked_nnls` | `3b — bcd/nnls` |
| `Mirror_BCD_CPD` | **3** `bcd` | **d** `stacked_mirror` | `3d — bcd/mirror` |
| `Structured_BCD_CPD` | **4** `hybrid` | **b** `stacked_nnls` | `4b — struct/nnls` |
| `UncoupledCPD` | *(legacy standalone)* | — | `Uncoupled` |
| `BaumWelch` | *(legacy standalone)* | — | `BW_multistream` |

Composable registry: any fit **1–5** × coupling **a–f** via
`make_solver(fit, coupling, …)` / taxonomy IDs `1a`, `1b`, …

### Combo matrix

|  | **a** soft | **b** nnls | **c** pinv | **d** mirror | **e** manifold | **f** form2 |
|--|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** als | Coupled / **1a** | ALS+NNLS / **1b** | **1c** | **1d** | **1e** | **1f** |
| **2** delayed | **2a** | **2b** | **2c** | **2d** | **2e** | **2f** |
| **3** bcd | **3a** | NNLS_BCD / **3b** | PINV / **3c** | Mirror / **3d** | **3e** | **3f** |
| **4** struct | **4a** | Structured / **4b** | **4c** | **4d** | **4e** | **4f** |
| **5** joint | **5a** | **5b** | **5c** | **5d** | **5e** | **5f** |

Bold legacy names mark combos that existed as named classes before the
composable driver. All cells are constructible in
`hmm_lib/solvers/coupled/`.

---

## Package layout

```text
hmm_lib/solvers/
├── coupled/                      # composable coupled JPT solvers
│   ├── state.py                  # SolverState, SolverContext, SolverParams
│   ├── init.py                   # build_initial_state(ctx) → SolverState
│   ├── driver.py                 # outer loop → FitResult
│   ├── registry.py               # combo keys → (fit, coupling)
│   ├── naming.py                 # 1a / legend helpers
│   │
│   ├── fit/
│   │   ├── cpd_als.py            # 1
│   │   ├── cpd_als_delay.py      # 2
│   │   ├── bcd.py                # 3
│   │   ├── hybrid.py             # 4  (display: struct)
│   │   └── joint.py              # 5
│   │
│   └── coupling/
│       ├── soft_probe.py         # a
│       ├── stacked_nnls.py       # b
│       ├── stacked_pinv.py       # c
│       ├── stacked_mirror.py     # d
│       ├── manifold_pg.py        # e
│       └── combined_form2.py     # f
│
├── cpd/                          # thin CPD helpers + legacy class shims
├── legacy/                       # monolith ports (coupled, pinv_bcd, …)
└── em/
    └── baum_welch.py
```

### `protocol.py` rules

- Define `CouplingBlock` / `FitBlock` protocols and tiny orchestration
  helpers (e.g. stack lists, call align).
- **Do not** reimplement ALS, NNLS, projections, Khatri–Rao — import from
  `hmm_lib.utils.cpd`, `hmm_lib.utils.math`, `hmm_lib.utils.matching`.

### `SolverState` (coupled)

```text
A : List[(D,K)]     # fit writes; coupling may permute
O : List[(D,K)]     # emissions (sole emission storage)
C : List[(D,K)]     # fit writes; coupling stacks for T
T : (K,K)           # coupling writes
pi: (K,)            # coupling writes (stationary(T))
iter, T_prev        # driver
```

### Driver loop

```text
ctx   = SolverContext.from_jpts(jpts, params)   # frozen
state = init.build(ctx)
for it in range(max_iter):
    state = fit_block.step(state, ctx)          # writes A, O, C
    state = coupling_block.step(state, ctx)     # writes T, pi; may permute A,O,C
    history.record(...)
    if converged: break
return FitResult(T, O, pi, ...)                 # public export unchanged
```

Named methods become registry factories, e.g.
`CoupledCPD → JPTSolver(fit=cpd_als, coupling=soft_probe)`.

---

## Staged evaluation plan

See also [promising sweep plan](promising_sweep_plan.md) for the
current overnight queue.

**Phase A** — all coupling **a–f** on fit **1** (`cpd_als`).  
Isolates coupling quality; no $C$/`C_{\mathrm{hat}}$ adapters needed if
`cpd_als` always fills $A,O,C$.

| Scope | CPU |
|-------|-----|
| Hard-spread screen (~8×10) | **~1.5–2 h** |
| One axis 20×10 | **~4 h** |
| Three axes | **~12 h** |

**Phase B** — top 2 couplings × fits **2–4**.

| Scope | CPU |
|-------|-----|
| One axis | **~2.5–3 h** |
| Three axes | **~8 h** |

**A+B full:** ~**20 h** CPU (~1 overnight). Prefer this over a full
$5\times 6$ grid.

---

## Empirical summary ($m=10^6$)

| Regime | Best combo | Comment |
|--------|------------|---------|
| Hard spread | **1+b** | **3+c** worse |
| Easy spread | **1+b** ≈ **1+a** ≈ Uncoupled | coupling irrelevant |
| Observation noise | **1+a** | soft avg more robust |
| Mid sticky $\varepsilon$ | **1+b** | sweet spot $\sim 0.01$–$0.05$ |
| Large $K$ | **1+b**; **1+a** collapses | |
| Large $D$ | BW; among CPD **1+a** / **1+b** | |

---

## Expectations

**Strongest existing:** **1+b**, **1+a**.

**Highest upside:** Phase A on **1** especially **1+f**, **1+e**, **1+d**;
then **2+b** / **2+f**; struct couplings **4a/c/d/f** look strong on mild.

**Low expectation:** expanding **3+\*** as primary until Phase A shows
stacked coupling is strong under fit **1**; **5+\*** weak on mild.

---

## Recommended next steps

1. Keep public imports stable via legacy wrappers / registry IDs.
2. Hard-regime screen of promising cells (see
   [promising_sweep_plan.md](promising_sweep_plan.md)).
3. Promote screen winners to full axis sweeps.
4. Prefer documenting new behaviour in
   [fit_blocks.md](fit_blocks.md) /
   [coupling_blocks.md](coupling_blocks.md).

---

## See also

- [Fit blocks (math)](fit_blocks.md)
- [Coupling blocks (math)](coupling_blocks.md)
- [Overview](overview.md)
- [Promising sweep coverage](promising_sweep_plan.md)
- [Emission difficulty](../theory/emission_difficulty.md)
- [Experiments](../usage/experiments.md)
