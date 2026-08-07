# Solvers overview

**Two ways to learn the multivariate HMM:** fit third-order moments
(JPTs) with a **fit × coupling** combo, or maximise sequence likelihood
with Baum–Welch.

Coupled JPT solvers are built from two structurally independent axes
(independent in *composition* — several hyperparameters are still shared,
see [combo taxonomy](combo_taxonomy.md)):

| Axis | Role | Competitive IDs |
|------|------|-----------------|
| **Fit block** | Update $(A,O,C)$ against $^{(m)}\underline{\mathbf{P}}^{(n)}$ | **1–4** |
| **Coupling block** | Align channels; impose shared $T$ (and $\pi$) | **a**, **b**, **d**, **h** |

**Frozen:** fit **1** = als (`cpd_als`), coupling **a** = soft.
Combo ID `{fit}{coupling}` (e.g. **`1a`**, **`4b`**, **`3h`**). Full
status matrix: [combo taxonomy](combo_taxonomy.md). Math:
[fit blocks](fit_blocks.md), [coupling blocks](coupling_blocks.md).

`UncoupledCPD`, `BaumWelch`, and `STDecode` stay **outside** that grid.
Non-competitive blocks stay constructible via registry keys — see
**experimental** vs **written off** in the taxonomy (do not conflate).

Code: [`hmm_lib/solvers/`](../../hmm_lib/solvers/),
registry [`hmm_lib/solvers/coupled/registry.py`](../../hmm_lib/solvers/coupled/registry.py).

Soft Coupled CPD (**`1a`**) is the paper baseline
([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).
Multistream Baum–Welch follows product-emission EM
([Baggenstoss, 2001](../references.md#ref-baggenstoss2001)).

---

## Inputs and outputs

| Family | Input | Output |
|--------|-------|--------|
| JPT-based (fit × coupling / Uncoupled) | list of $^{(m)}\underline{\mathbf{P}}^{(n)}$ of shape $(D,D,D)$ | `FitResult` with $(\hat T,\{\hat O^{(n)}\},\hat\pi)$ |
| Baum–Welch | raw multi-channel sequences | same `FitResult` |

---

## Taxonomy

```
sequences / JPTs
    │
    ├─ BaumWelch ──────────────── classical EM (not a JPT tensor fit)
    ├─ STDecode ───────────────── same-time M + consensus decode
    │
    └─ JPT-based
         ├─ UncoupledCPD
         │
         └─ Coupled combos ────── make_named_solver("1a") / make_solver(…)
              │
              ├─ Fit 1 als | 2 struct | 3 extrap | 4 sync
              └─ Coupling a soft | b nnls | d mirror | h perm_joint

Status (not all lettered couplings are competitive):

  competitive fits:      1 als, 2 struct, 3 extrap, 4 sync
  competitive couplings: a soft, b nnls, d mirror, h perm_joint
  experimental fits:     delayed, bcd, moment_em
  experimental couplings: c pinv, f form2, g consensus
  written off fits:      joint, cyclic, form2_mm
  written off couplings: e manifold, soft_perm, struct_T, em_bridge

Any fit pairs with any coupling via registry keys
(`make_solver("bcd", "stacked_nnls", …)`). Overnight / sweeps use the
competitive panel only.
```

**Fit mechanisms (competitive).**

| Mechanism | Fits | Multilinear CP? |
|-----------|------|-----------------|
| **CP-ALS** | **1**, **3**, **4** | yes (**4** adds sync on $O$) |
| **Hybrid** | **2** struct | hybrid |

**Coupling.** Soft (**a**) averages probes; **b**/**d**/**h** stacked or
alternating shared-$T$. Default alignment: support-size ladder on $T$,
then QAP when needed. Every block ends with
$\pi\leftarrow\mathrm{stationary}(T)$.

---

## Named combos (preferred IDs)

| ID | Legend | Legacy class | Notes |
|----|--------|--------------|-------|
| **1a** | als/soft | `CoupledCPD` | Paper soft baseline (**frozen**) |
| **1b** | als/nnls | `Coupled_ALS_NNLS_CPD` | Soft ALS + stacked NNLS $T$ |
| **1h** | als/perm_joint | — | Best mild median under fit 1 |
| **2b** | struct/nnls | `Structured_BCD_CPD` | Hybrid + NNLS (overnight) |
| **2d** | struct/mirror | — | Hybrid + mirror (overnight) |
| **3b** / **3h** | extrap/nnls · extrap/perm_joint | — | Overnight extrap picks |
| **4b** / **4h** | sync/nnls · sync/perm_joint | — | Sync fit + hard couplers |
| `Uncoupled` | — | `UncoupledCPD` | Standalone |
| `BW_multistream` | — | `BaumWelch` | Standalone EM |

BCD legacy classes (`PINV_BCD`, …) use **experimental** fit `bcd`
(registry `bcd+stacked_*`); see [hard_bcd](hard_bcd.md).

**Competitive overnight / sweep panel:**

```text
Uncoupled, 1a, 1b, 1h, 2b, 2d, 3b, 3h, 4b, 4h
```

([promising plan](promising_sweep_plan.md), [combo taxonomy](combo_taxonomy.md)).

```python
from hmm_lib.solvers.coupled.registry import make_named_solver

make_named_solver("1b", K=4, max_iter=500).fit(jpts)
make_named_solver("bcd+stacked_pinv", K=4).fit(jpts)   # experimental fit
```

---

## What they optimize

| Family | Coupling of $T$ | Typical goal |
|--------|-----------------|--------------|
| Uncoupled CP-ALS | none until post-hoc | per-channel CP residual |
| Coupled fit × coupling | soft or stacked / consensus | same under shared $T$ |
| Baum–Welch | hard (EM) | sequence likelihood |

---

## When to use which

| Situation | Prefer |
|-----------|--------|
| Baseline without coupling | `Uncoupled` |
| Paper soft method / mild regimes | **1a** (als/soft) |
| Soft ALS + joint $T$ LS | **1b** (als/nnls) |
| Soft ALS + joint perms | **1h** (als/perm_joint) |
| Hybrid emissions + stacked $T$ | **2b** / **2d** |
| Extrapolated ALS + hard coupler | **3b** / **3h** |
| Cross-channel sync on $O$ | **4b** / **4h** |
| Fair classical likelihood baseline | `BW_multistream` |

---

## Shared algorithmic pieces

| Piece | Role | Doc |
|-------|------|-----|
| Form 2 | $A,O,C$ ↔ $(O,T,\pi)$ | [CPD](../theory/cpd.md) |
| ALS update | mode-$n$ least squares | [tensor ops](../math/tensor_ops.md) |
| $\psi$ | column-stochastic projection | [projections](../math/projections.md) |
| $T$-matching | align via $T\mapsto PTP^\top$ | [permutation](permutation_matching.md) |
| $\alpha$-blend | soft ALS vs structure | [fit 1](fit_blocks.md) / [1a](coupled.md) |
| Stacked $C\approx OT$ | joint $T$ least squares | [coupling b–d](coupling_blocks.md) |

Common hyperparameters: $\alpha$ (fits), $\rho$ (couplings **a**/**g**
only), $\lambda_T$, `momentum_beta` (fit **3** *and* coupling **b**),
`align_reference`. See [notation](../theory/notation.md).
`align_freq` is accepted by `make_solver` but unused by composable
couplings (legacy BCD only). `use_channel_weights` (default off) down-weights
channels with overlapping emissions when forming shared $T$; see
[channel weights](channel_weights.md).

---

## Common output: `FitResult`

Every solver returns a [`FitResult`](../usage/api.md#fitresult) with
`T`, `O`, `pi`, iteration counts, optional history, and `.to_hmm()`.

---

## See also

- [Combo taxonomy](combo_taxonomy.md)
- [Fit blocks](fit_blocks.md) · [Coupling blocks](coupling_blocks.md)
- [Promising sweep plan](promising_sweep_plan.md)
