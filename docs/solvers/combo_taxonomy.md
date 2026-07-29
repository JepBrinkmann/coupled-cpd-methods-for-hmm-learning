# Fit-block × Coupling-block taxonomy

Solvers decompose into two **largely independent** axes:

1. **Fit block (method)** — how factors / emissions are updated against
   the JPT data $\widehat{P}^{(n)}$.
2. **Coupling block (method)** — how a **shared** transition matrix
   $\hat T$ (and $\hat\pi$, channel label alignment) is imposed.

**Methods** are discrete algorithm choices (numbered fit blocks **1–5**,
lettered coupling blocks **a–f**). **Parameters** tune a method and are
not separate methods.

Scope of the composable framework: **coupled** JPT solvers only.
`UncoupledCPD` and `BaumWelch` stay as standalone legacy drivers.

Target package layout: [`hmm_lib/solvers/coupled/`](#package-layout)
(refactor planned; current code still under `hmm_lib/solvers/cpd/`).

See [overview](overview.md). Empirical claims use
**$C_{\mathrm{total}}=C(T)+C(O)$** from `tests/output/sweeps/`.

---

## Naming

| Role | Preferred name | Avoid |
|------|----------------|-------|
| Data / JPT update | **Fit block** | “CPD block” (BCD is not CPD) |
| Shared-$T$ update | **Coupling block** | “T block” |

Letter / number IDs are the stable references in docs and registry keys.

---

## Design decisions

### Persistent $A$, $O$, $C$ on `SolverState`

**Yes — persist all three.** Emission is stored only as $O$ (no separate
$B$; historically $B=O$). Fit blocks always leave $A$ and $C$ populated:

| Fit | How $A,C$ are set |
|-----|-------------------|
| **1** `cpd_als`, **2** `cpd_als_delay` | CP-ALS (with / after $\alpha$ blend) |
| **3** `bcd` | $A\leftarrow\mathrm{Form2}(O,T,\pi)$; $C\leftarrow$ mode-3 LS on $P_{(3)}$ (data target — **not** $OT$, or the stacked $T$ solve would be tautological) |
| **4** `hybrid` | Soft ALS for $A,C$, then mode-2 for $O$; keep the ALS $A,C$ on state |
| **5** `joint` | From the joint penalty variables |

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
| **`alpha`** | **1**, **2**, **4** | ALS vs Form-2 blend on $A,C$. Default $0.95$. |
| **`use_nnls_O`** | **4** | NNLS instead of ALS for $O$. |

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

---

## Fit blocks (methods)

| ID | Registry key | Mechanism | In repo today |
|----|--------------|-----------|---------------|
| **1** | `cpd_als` | Inline-blend CP-ALS: $\alpha$ inside each $A,C$ update; $O$ from mode-2 | CoupledCPD, Coupled_ALS_NNLS fit loop |
| **2** | `cpd_als_delay` | Pure CP-ALS cycle, **then** one $\alpha$ Form-2 projection | **Not implemented** |
| **3** | `bcd` | Form-2 BCD on $O$; always write $A=\mathrm{Form2}$, $C=$ mode-3 LS | PINV / NNLS / Mirror |
| **4** | `hybrid` | Soft ALS on $A,C$ + mode-2 $O$ (structured $BG$/$BT$ pull) | Structured_BCD |
| **5** | `joint` | Single CP + Form-2 penalty objective | **Not implemented** |

### Fit block — estimated vs measured

| Block | Estimated | Measured |
|-------|-----------|----------|
| **1** `cpd_als` | Best general-purpose | Coupled / ALS+NNLS dominate sweeps |
| **2** `cpd_als_delay` | Cleaner $O$ before structure | Not implemented |
| **3** `bcd` | Principled; cold-start fragile | PINV weak (0/20 spread wins) |
| **4** `hybrid` | Strong structure during $O$ | Weak at hard spread |
| **5** `joint` | One honest objective | Not implemented |

---

## Coupling blocks (methods)

| ID | Registry key | Mechanism |
|----|--------------|-----------|
| **a** | `soft_probe` | Per-channel $T^{(n)}\leftarrow\mathrm{pinv}(O)C$; align; $\rho$-momentum average |
| **b** | `stacked_nnls` | Column-wise NNLS on $\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_F$ |
| **c** | `stacked_pinv` | $T\leftarrow\mathrm{pinv}(O_{\mathrm{stack}})\,C_{\mathrm{stack}}$ |
| **d** | `stacked_mirror` | LS + mirror descent on the same stacked system |
| **e** | `manifold_pg` | Projected gradient + **joint** simplex projection |
| **f** | `combined_form2` | $\min_T \sum_n(\|C^{(n)}-O^{(n)}T\|^2+\lambda_A\|A^{(n)}-\mathrm{Form2}\|^2)$ |

All of **b–e** read the same fields $(O,C)$ (and **f** also $A$). No
`stacked_nnls_factors` vs `stacked_nnls_oc` split.

### Coupling block — estimated vs measured

| Block | Estimated | Measured (legacy combo) |
|-------|-----------|-------------------------|
| **a** | Stable under noise | CoupledCPD (**1+a**) best noise sweep |
| **b** | Hard shared $T$ | Coupled_ALS_NNLS (**1+b**) best spread / states / mid-$\varepsilon$ |
| **c** | Fast closed form | PINV_BCD (**3+c**) weakest among standard panel |
| **d** | Simplex-native stability | Mirror_BCD (**3+d**); hard_variants pending |
| **e** | Joint column coupling | Not implemented |
| **f** | Mode-1 + mode-3 for one $T$ | Not implemented |

---

## Implemented combos (legacy names → IDs)

| Code today | Fit | Coupling |
|------------|-----|----------|
| `CoupledCPD` | **1** `cpd_als` | **a** `soft_probe` |
| `Coupled_ALS_NNLS_CPD` | **1** `cpd_als` | **b** `stacked_nnls` |
| `PINV_BCD_CPD` | **3** `bcd` | **c** `stacked_pinv` |
| `NNLS_BCD_CPD` | **3** `bcd` | **b** `stacked_nnls` |
| `Mirror_BCD_CPD` | **3** `bcd` | **d** `stacked_mirror` |
| `Structured_BCD_CPD` | **4** `hybrid` | **b** `stacked_nnls` |
| `UncoupledCPD` | *(legacy standalone)* | — |
| `BaumWelch` | *(legacy standalone)* | — |

### Combo matrix

|  | **a** soft | **b** nnls | **c** pinv | **d** mirror | **e** manifold | **f** combined |
|--|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** `cpd_als` | Coupled | ALS+NNLS | — | — | — | — |
| **2** `cpd_als_delay` | — | — | — | — | — | — |
| **3** `bcd` | — | NNLS_BCD | PINV | Mirror | — | — |
| **4** `hybrid` | — | Structured | — | — | — | — |
| **5** `joint` | — | — | — | — | — | — |

---

## Package layout (target)

Refactor plan (not yet applied on disk — current monoliths still in
`hmm_lib/solvers/cpd/`):

```text
hmm_lib/solvers/
├── coupled/                      # composable coupled JPT solvers
│   ├── __init__.py
│   ├── state.py                  # SolverState, SolverContext, SolverParams
│   ├── init.py                   # build_initial_state(ctx) → SolverState
│   ├── driver.py                 # outer loop → FitResult
│   ├── registry.py               # combo keys → (fit, coupling)
│   │
│   ├── fit/
│   │   ├── __init__.py
│   │   ├── cpd_als.py            # 1
│   │   ├── cpd_als_delay.py      # 2
│   │   ├── bcd.py                # 3
│   │   ├── hybrid.py             # 4
│   │   └── joint.py              # 5 (future)
│   │
│   └── coupling/
│       ├── __init__.py
│       ├── protocol.py           # CouplingBlock Protocol; thin glue only
│       ├── soft_probe.py         # a
│       ├── stacked_nnls.py       # b
│       ├── stacked_pinv.py       # c
│       ├── stacked_mirror.py     # d
│       ├── manifold_pg.py        # e
│       └── combined_form2.py     # f
│
├── cpd/
│   └── cpd.py                    # solver-layer CPD helpers (Form-2 maps,
│                                 #   factor scaling wrappers). Prefer calling
│                                 #   hmm_lib.utils.cpd / math directly —
│                                 #   no duplicated ALS / projection code.
│
├── legacy/                       # was hmm_lib/solvers/cpd/
│   ├── coupled.py                # thin wrappers → coupled.driver until deleted
│   ├── coupled_als_nnls.py
│   ├── pinv_bcd.py
│   ├── nnls_bcd.py
│   ├── mirror_bcd.py
│   ├── structured_bcd.py
│   └── uncoupled.py              # stays raw (not on coupled driver)
│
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
then **2+b** / **2+f**.

**Low expectation:** expanding **3+\*** as primary until Phase A shows
stacked coupling is strong under fit **1**.

---

## Recommended next steps

1. Implement package layout under `coupled/`; move current `cpd/` → `legacy/`;
   add `solvers/cpd/cpd.py` helpers; keep public imports stable via wrappers.
2. Port **1+a** and **1+b** onto the driver (behaviour parity).
3. Ensure every fit writes $A,O,C$; port **b–d** as pure stacked solvers.
4. Phase A screen; then Phase B.

---

## See also

- [Overview](overview.md)
- [Emission difficulty](../theory/emission_difficulty.md)
- [Experiments](../usage/experiments.md)
