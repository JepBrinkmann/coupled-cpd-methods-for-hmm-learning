# Fit-block × Coupling-block taxonomy

Solvers decompose into two **structurally independent** axes:

1. **Fit block (method)** — how factors / emissions are updated against
   the JPT data $\widehat{P}^{(n)}$.
2. **Coupling block (method)** — how a **shared** transition matrix
   $\hat T$ (and $\hat\pi$, channel label alignment) is imposed.

## Status legend

| Status | Meaning |
|--------|---------|
| **Competitive** | On the overnight / sweep panel (or frozen baseline). Primary IDs. |
| **Experimental** | Still constructible; not sure yet — may return to panel. |
| **Written off** | Tried, screened poorly; **not** coming back as a primary method. |
| **Future** | Sketch / successor idea; not implemented (or not as named). |

**Competitive panel (taxonomy v2):**

```text
Uncoupled, 1a, 1b, 1h, 2b, 2d, 3b, 3h, 4b, 4h
```

| Axis | Competitive |
|------|-------------|
| Fits | **1** als, **2** struct, **3** extrap, **4** sync |
| Couplings | **a** soft, **b** nnls, **d** mirror, **h** perm_joint |

**Frozen forever:** fit **1** = `cpd_als` (als) and coupling **a** =
`soft_probe` (soft).

Letters **c**, **e**, **f**, **g** and demoted registry keys stay in
code; see sections below. Do **not** call written-off blocks
“experimental.”

**"Independent" means structural, not hyperparametric.** Both blocks read
one flat `SolverParams`, and several fields are shared: `momentum_beta`
(fit **3** $\gamma$ *and* coupling **b** Nesterov *and* `em_bridge`),
`lambda_A` (fit `joint` *and* coupling **f** *and* `struct_T`),
`md_inner` / `md_step_*` (several of each). A combo like **3b** cannot
set those two uses apart. See
[fit params](fit_blocks.md#shared-hyperparameters-across-axes).

**Math detail (one page per axis):**

- [Fit blocks](fit_blocks.md)
- [Coupling blocks](coupling_blocks.md)

Scope: **coupled** JPT solvers only. `UncoupledCPD`, `BaumWelch`, and
`STDecode` stay as standalone drivers.

Code: [`hmm_lib/solvers/coupled/`](#package-layout).
See [overview](overview.md).

---

## Naming

| Role | Preferred name | Avoid |
|------|----------------|-------|
| Data / JPT update | **Fit block** | “CPD block” (BCD is not CPD) |
| Shared-$T$ update | **Coupling block** | “T block” |

### Combo display names (plots / sweep JSON)

| Layer | Example | Rule |
|-------|---------|------|
| **Data key** | `1a`, `1b`, `2d`, `4b` | `{fit_id}{coupling_id}` |
| **Legend** | `4b — sync/nnls` | `{id} — {fit_short}/{coupling_short}` |

Fit shorts: `als`, **`struct`** (fit **2** / registry `hybrid`),
**`extrap`** (fit **3** / `cpd_als_extrap`), **`sync`** (fit **4** /
`sync_cpd`).

Coupling shorts (competitive): `soft`, `nnls`, `mirror`, **`perm_joint`**.
Also in code: `pinv`, `manifold`, `form2`, `consensus`.

Standalones stay `Uncoupled` / `BW_multistream` / `STDecode`.
See `hmm_lib/solvers/coupled/naming.py`.

### What `make_named_solver` accepts

It no longer takes only the hard-coded `NAMED_COMBOS` keys. Resolution
order is: exact key → lower-cased/`-`→`_` key → `canonicalize_method(name)`
→ registry-style `fit+coupling` split. In practice that means all of:

| Form | Example |
|------|---------|
| v2 combo ID | `make_named_solver("2c", …)` |
| v1 alias | `make_named_solver("4c", …)` / `"6l"` |
| Legacy class name | `make_named_solver("Structured_BCD", …)` / `"PINV_BCD"` |
| Legacy combo name | `make_named_solver("pinv_bcd", …)` |
| **Registry key pair** | `make_named_solver("bcd+stacked_pinv", …)` |

The last form is the one to use for experimental blocks: they have no ID,
and `make_named_solver` will happily build any `fit+coupling` pair whose
halves are in `FIT_BLOCKS` / `COUPLING_BLOCKS`.

**Defaults applied only on the named path.** `make_named_solver` fills a
few `setdefault`s that `make_solver` does not:
`momentum_beta=0.1` for anything resolving to `cpd_als_extrap`,
`md_inner=2` for `perm_joint`, `rho=0.85` for `1a`, `3a`/`6a` and the
`g` combos, `rho=0.0` for `1b`, `max_iter=2500` for `1a`, and
`init="identity_perturbed"` for `mirror_bcd`. An explicit keyword always
wins over these — every one is a `setdefault`.

### v1 → v2 remap (aliases still accepted)

| v1 | v2 | Notes |
|----|----|-------|
| **1** als | **1** als | frozen |
| **4** struct | **2** struct | |
| **6** extrap | **3** extrap | |
| **a–g** | **a–g** | frozen letters |
| **l** perm_joint | **h** perm_joint | |
| **2** delayed, **3** bcd, **5** joint, **7** moment_em | *(non-competitive)* | registry keys only |
| **h** soft_perm, **i** struct_T, **k** em_bridge | *(written off)* | registry keys only |
| *(new)* sync | **4** sync | competitive |

Legacy class names (`Coupled` → `1a`, `Structured_BCD` → `2b`, …) and
old IDs (`4c`, `6c`) still resolve via `canonicalize_method` /
`NAMED_COMBOS`.

### Archived v1 IDs that silently collide

Some v1 ids are **still valid strings in v2 with a different meaning**.
Nothing raises for those; you just get the wrong solver or mislabelled
data. (The ids built on fit 5 / 7 are the benign case — they no longer
parse at all, so `make_named_solver` raises.)

| String | v1 meaning | v2 meaning | Safe replacement |
|--------|------------|------------|------------------|
| `2a`–`2h` | delayed/… | **struct/…** | `cpd_als_delay+stacked_pinv`, … |
| `3a`–`3h` | bcd/… | **extrap/…** | `bcd+stacked_pinv`, … |
| `1h` | als/soft_perm | **als/perm_joint** | `cpd_als+soft_perm` |
| `5b`, `7b`, … | joint/…, moment_em/… | *(raises)* | `joint+stacked_nnls`, `moment_em+stacked_nnls` |

Rules of thumb:

- Reading **archived JSON written before the v2 rename**: do not assume
  `2c` / `3c` mean what they mean today. Overnight axis files that were
  keyed `3c` but ran `PINV_BCD` were renamed to `bcd+stacked_pinv` and
  parked under `tests/output/obsolete/mislabeled_3c_was_bcd_pinv/`
  (2026-08-04); live JSONs no longer carry that series.
- Writing **new** keys for demoted fits: always use registry keys
  (`bcd+stacked_pinv`), never a number. `fit_hard_variants` /
  `HARD_VARIANT_IDS` already do this.
- The v1 ids that *do* remap safely are the surviving competitive ones:
  `4*` → `2*`, `6*` → `3*`, and `…l` → `…h`. `canonicalize_method` only
  auto-maps a leading `1`, `4`, or `6` for exactly this reason.
  Exception: ``3c λ=…`` (lambda suffix) still remaps to
  ``bcd+stacked_pinv λ=…`` because those curves were always PINV ridge.

---

## Design decisions

### Persistent $A$, $O$, $C$ on `SolverState`

**Yes — persist all three.** Emission is stored only as $O$. **Every**
fit block leaves $A$ and $C$ populated, including `bcd`, `moment_em`, and
`form2_mm`, which compute Form-2 quantities internally but still *write*
$A=\psi(\mathrm{Form2})$ and a data-driven
$C=\psi(\texttt{mode3\_C\_target})$ to state. No fit block writes
$C\leftarrow OT$ to state; doing so would make the stacked couplings
tautological. Ownership unchanged: fit writes $A,O,C$; coupling writes
$T,\pi$ (and may permute factor columns, recording the map in
`state.channel_Pi`).

### $\pi$ is always $\mathrm{stationary}(T)$

Coupled solvers never estimate $\pi$ from a CP weight vector $\lambda$.
`build_initial_state` sets $\pi=\mathrm{stationary}(T)$, each coupling
block re-derives it after updating $T$, and the driver re-imposes it if a
block forgets. Only `UncoupledCPD` reads $\pi$ off $\lambda$ — and even
there the value returned is $\mathrm{stationary}(T_{\mathrm{final}})$
after reconciliation.

### Stacked methods

Once $O$ and $C$ are on state, stacked couplings solve

```math
\min_T \| C_{\mathrm{stack}} - O_{\mathrm{stack}} T \|_F
```

(plus projections / mirror mix).

### Init and context

- **`SolverContext`**: frozen at `fit()` start.
- **`init.build(ctx) → SolverState`**: outside fit/coupling.
- Fit and coupling only implement `step(state, ctx) → state`.

---

## Competitive fit blocks

| ID | Key | Short | Mechanism |
|----|-----|-------|-----------|
| **1** | `cpd_als` | `als` | Inline $\alpha$-blend CP-ALS; $O$ from mode-2 (**frozen**) |
| **2** | `hybrid` | `struct` | Soft ALS on $A,C$ then mode-2 $O$; persist ALS $A,C$ |
| **3** | `cpd_als_extrap` | `extrap` | Mild Bro extrapolated ALS + $\alpha$ Form-2 blend |
| **4** | `sync_cpd` | `sync` | Fit **1** + pairwise same-time sync blend on $O$ (`cross_pairs`) |

Full equations: [fit_blocks.md](fit_blocks.md).

### Fit — mild measured (competitive couplings)

Medians over 5 runs, $K{=}4$, $D{=}30$, $N{=}5$, $m{=}10^6$,
$\varepsilon{=}0.1$, spread $2$.

| Block | Best cell | Worst cell | Mild note |
|-------|-----------|------------|-----------|
| **1** `als` | **1h** $0.0145$ | **1a** $0.1050$ | Every hard coupler beats soft; **1b** $0.0266$ is the best stacked pairing |
| **2** `struct` | **2h** $0.0155$ | **2e** $0.2599$ | Overnight keeps **2b**, **2d** (stability); **h** still best on mild alone |
| **3** `extrap` | **3h** $0.0144$ | **3a** $0.1034$ | Overnight keeps **3b**, **3h** |
| **4** `sync` | **4b** / **4h** | — | On overnight panel; needs sequences for `cross_pairs` |

---

## Competitive coupling blocks

| ID | Key | Short | On overnight panel? | Mechanism |
|----|-----|-------|---------------------|-----------|
| **a** | `soft_probe` | `soft` | **1a** | Probe average + $\rho$ (**frozen**) |
| **b** | `stacked_nnls` | `nnls` | **1b**, **2b**, **3b**, **4b** | Column-wise NNLS on stacked $(O,C)$ |
| **d** | `stacked_mirror` | `mirror` | **2d** | LS + mirror descent |
| **h** | `perm_joint` | `perm_joint` | **1h**, **3h**, **4h** | Alternate hard $\{P_n\}$ + NNLS |

Full equations: [coupling_blocks.md](coupling_blocks.md).

---

## Experimental (kept; may return)

Still constructible via `make_solver` / `make_named_solver("fit+coupling")`.
**Not** “written off” — under-screened or niche, not on the overnight panel.

### Experimental fits

| Key | Short | Note |
|-----|-------|------|
| `cpd_als_delay` | delayed | Soft delayed structure; weaker / coupling-sensitive vs **1**/**3** |
| `bcd` | bcd | Usable with hard couplers only; collapses under soft/pinv/form2 |
| `moment_em` | moment_em | Local-triple pseudo-likelihood EM; slow; maybe refinement only |

### Experimental couplings

| Key | Short | Note |
|-----|-------|------|
| **c** `stacked_pinv` | pinv | Solid stacked LS; old axis panel used **2c**/**3c**; dropped for stability picks |
| **f** `combined_form2` | form2 | Stacked $C{=}OT$ + Form-2 $A$ residual |
| **g** `probe_consensus` | consensus | Medoid + trim + average |

### Running them

`tests/smoke/smoke_coupled_combos.py` defaults to competitive fits ×
competitive lettered couplings.

- `--include-experimental` appends experimental **fits**.
- Extra couplings: name them explicitly (`--couplings stacked_pinv …`).

---

## Written off (screened; not returning)

| Key | Kind | Why |
|-----|------|-----|
| `joint` | fit | $\approx 0.96$–$1.7$ on mild with every coupling |
| `cpd_cyclic` | fit | Same CP objective, worse numerics ($\ge 1.58$) |
| `form2_mm` | fit | Fixed-$T$ PG failure; slow; successor is future `form2_gn` |
| **e** `manifold_pg` | coupling | Worst competitive-letter cell on mild (**2e** $\approx 0.26$) |
| `soft_perm` | coupling | Means $2$–$3\times$ worse than **h**; no win |
| `struct_T` | coupling | Never best; extra knobs; `lambda_A` collision |
| `em_bridge` | coupling | Slow; breaks under extrap |

Code may still import these for old checkpoints / smoke; do not put them
on panels or call them experimental.

---

## Future (not implemented / successors)

| Sketch | Axis | Idea |
|--------|------|------|
| `form2_gn` | fit | Joint Gauss–Newton on Form-2 objective in $(O,T)$ |
| `prox_schedule` | fit | Annealed proximal ALS (salvage path for `joint`) |
| `two_phase` | fit | Pure ALS then hard Form-2 / BCD switch |
| pair-consensus | coupling | Align labels from same-time $M^{(n,n')}$ + sync |

See [fit_blocks — future](fit_blocks.md#ranked-future-fit-ideas),
[coupling_blocks — future](coupling_blocks.md#ranked-future-coupling-ideas).

---

## Implemented combos (legacy names → IDs)

| Code today | Fit | Coupling | Legend |
|------------|-----|----------|--------|
| `CoupledCPD` | **1** `cpd_als` | **a** `soft_probe` | `1a — als/soft` |
| `Coupled_ALS_NNLS_CPD` | **1** `cpd_als` | **b** `stacked_nnls` | `1b — als/nnls` |
| `Structured_BCD_CPD` | **2** `hybrid` | **b** `stacked_nnls` | `2b — struct/nnls` |
| *(registry)* | **2** `hybrid` | **d** `stacked_mirror` | `2d — struct/mirror` |
| *(registry)* | **3** `cpd_als_extrap` | **b** / **h** | `3b` / `3h` |
| *(registry)* | **4** `sync_cpd` | **b** / **h** | `4b` / `4h` |
| `PINV_BCD_CPD` | `bcd` *(exp)* | `stacked_pinv` | *(experimental fit)* |
| `NNLS_BCD_CPD` | `bcd` *(exp)* | `stacked_nnls` | *(experimental fit)* |
| `Mirror_BCD_CPD` | `bcd` *(exp)* | `stacked_mirror` | *(experimental fit)* |
| `UncoupledCPD` | *(standalone)* | — | `Uncoupled` |
| `BaumWelch` | *(standalone)* | — | `BW_multistream` |
| `STDecode` | *(standalone)* | — | same-time decode |

### Overnight panel vs full letter grid

Overnight runs only **a / b / d / h** with fits **1–4** (plus Uncoupled).
Other letters remain constructible; **e** is written off.

|  | **a** soft | **b** nnls | **d** mirror | **h** perm_joint |
|--|:---:|:---:|:---:|:---:|
| **1** als | **1a** ✓ | **1b** ✓ | 1d | **1h** ✓ |
| **2** struct | 2a | **2b** ✓ | **2d** ✓ | 2h |
| **3** extrap | 3a | **3b** ✓ | 3d | **3h** ✓ |
| **4** sync | 4a | **4b** ✓ | 4d | **4h** ✓ |

✓ = on `THESIS_CP_METHODS` overnight panel.

---

## Package layout

```text
hmm_lib/solvers/coupled/
├── fit/
│   ├── cpd_als.py            # 1  competitive (frozen)
│   ├── hybrid.py             # 2  competitive (struct)
│   ├── cpd_als_extrap.py     # 3  competitive (extrap)
│   ├── sync_cpd.py           # 4  competitive (sync)
│   ├── cpd_als_delay.py      # experimental
│   ├── bcd.py                # experimental
│   ├── moment_em.py          # experimental
│   ├── joint.py              # written off
│   ├── cpd_cyclic.py         # written off
│   └── form2_mm.py           # written off
└── coupling/
    ├── soft_probe.py         # a  competitive (frozen)
    ├── stacked_nnls.py       # b  competitive
    ├── stacked_mirror.py     # d  competitive
    ├── perm_joint.py         # h  competitive
    ├── stacked_pinv.py       # c  experimental
    ├── combined_form2.py     # f  experimental
    ├── consensus.py          # g  experimental
    ├── manifold_pg.py        # e  written off
    ├── soft_perm.py          # written off
    ├── struct_T.py           # written off
    └── em_bridge.py          # written off
```

### Driver loop

```text
for it in range(max_iter):
    state = fit_block.step(state, ctx)       # A, O, C
    state = coupling_block.step(state, ctx)  # T, pi; may permute
```

---

## Empirical summary (mild, $m=10^6$)

Medians over 5 runs from `tests/output/data/analysis/coupled_combo_mild.json`.

| Regime | Best combo | Comment |
|--------|------------|---------|
| Mild panel overall | **3h** $0.0144$ ≈ **1h** $0.0145$ | `perm_joint` tops every fit row |
| Among fit **1** | **1h**, then **1b** $0.0266$ | **1b** is the best *stacked* pairing |
| Among fit **2** | **2h** $0.0155$, then **2c** $0.0310$ | Overnight prefers **2b**/**2d** (stability) |
| Among fit **3** | **3h** $0.0144$ | Overnight prefers **3b**/**3h** |

Overnight panel: `Uncoupled,1a,1b,1h,2b,2d,3b,3h,4b,4h`
(**1a** = paper baseline; **4\*** = sync; stability picks for fits **2**/**3**).

---

## See also

- [Fit blocks (math)](fit_blocks.md)
- [Coupling blocks (math)](coupling_blocks.md)
- [Overview](overview.md)
- [Promising sweep coverage](promising_sweep_plan.md)
