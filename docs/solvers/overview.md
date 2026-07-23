# Solvers overview

Code: [`hmm_lib/solvers/`](../../hmm_lib/solvers/).

Taxonomy of methods in this library; soft Coupled CPD is the paper
baseline ([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).
Multistream Baum–Welch follows the product-emission idea of
([Baggenstoss, 2001](../references.md#ref-baggenstoss2001)).

All CPD-family solvers take a list of empirical JPTs
$\hat P^{(1)},\ldots,\hat P^{(N)}$ of shape $(D,D,D)$ and return a
`FitResult` with $(\hat T, \{\hat O^{(n)}\}, \hat\pi)$. Baum–Welch
takes raw sequences instead.

## Taxonomy

```
sequences / JPTs
    │
    ├─ BaumWelch ──────────────── classical EM (not CPD)
    │     default: multistream (shared T, product emissions)
    │
    └─ CPD family
         ├─ UncoupledCPD ──────── no shared T during fit
         ├─ CoupledCPD ────────── soft shared T (α-blend + average)
         ├─ Coupled_ALS_NNLS_CPD  soft A/B/C, joint NNLS for T
         └─ hard BCD (one joint T each outer iteration)
              ├─ PINV_BCD_CPD       T ← stacked pseudoinverse
              ├─ NNLS_BCD_CPD       T ← stacked nonnegative LS
              ├─ Mirror_BCD_CPD     O/T ← mirror descent (+ LS mix)
              └─ Structured_BCD_CPD A=BG, C=BH structured factors
```

## What they optimize (spirit)

Let $P_{\mathrm{rec}}^{(n)}(O^{(n)},T,\pi)=[\![\pi; A^{(n)}, O^{(n)}, O^{(n)}T]\!]$
be the Form-2 reconstruction ([CPD](../theory/cpd.md)).

| Family | Coupling of $T$ | Typical reconstruction goal |
|--------|-------------------|-----------------------------|
| Uncoupled | none until post-hoc reconcile | per-channel $\min\|\hat P^{(n)}-[\![\lambda;A,B,C]\!]\|_F$ |
| Soft / hybrid | soft average or joint NNLS | same + pull toward Form-2 / shared $T$ |
| Hard BCD | one $T$ every outer iter | $\sum_n\|\hat P^{(n)}-P_{\mathrm{rec}}^{(n)}\|_F$ under shared $T$ |
| Baum–Welch | hard (EM) | maximize $P(Y_{1:m}^{(1:N)})$ — **not** a JPT loss |

CPD methods never see the full path likelihood; BW never builds a CPD.

## Comparison table

| Method | Shared $T$ | Factor updates | $T$ update | Page |
|--------|--------------|----------------|--------------|------|
| `UncoupledCPD` | after fit only | independent ALS | from $B,C$ then reconcile | [uncoupled](uncoupled.md) |
| `CoupledCPD` | soft | $\alpha$-blended ALS | average of per-channel pinv | [coupled](coupled.md) |
| `Coupled_ALS_NNLS_CPD` | soft factors / hard $T$ | $\alpha$-blended ALS | stacked NNLS | [als+nnls](coupled_als_nnls.md) |
| `PINV_BCD_CPD` | hard | mode-2 ALS for $O$ | stacked pinv | [hard BCD](hard_bcd.md) |
| `NNLS_BCD_CPD` | hard | mode-2 ALS for $O$ | stacked NNLS | [hard BCD](hard_bcd.md) |
| `Mirror_BCD_CPD` | hard | mirror + LS mix | mirror + LS mix | [hard BCD](hard_bcd.md) |
| `Structured_BCD_CPD` | hard | structured $A,B,C$ | stacked NNLS | [structured](structured.md) |
| `BaumWelch` (`multistream`) | hard (EM) | product-emission FB | EM M-step | [BW](baum_welch.md) |

## When to use which

| Situation | Prefer |
|-----------|--------|
| Baseline without coupling | `UncoupledCPD` |
| Paper soft method / mild regimes | `CoupledCPD` |
| Soft factors but want a joint $T$ LS | `Coupled_ALS_NNLS_CPD` |
| Hard shared $T$, fast closed form | `PINV_BCD_CPD` |
| Hard $T$ with nonnegativity in the LS step | `NNLS_BCD_CPD` |
| Simplex-native updates, LS/MD blend | `Mirror_BCD_CPD` |
| Strongest Form-2 factor structure | `Structured_BCD_CPD` |
| Fair classical likelihood baseline | `BaumWelch(mode="multistream")` |

**Rule of thumb.** With well-separated emissions and large $m$, uncoupled
≈ coupled. When emissions overlap (low `emission_spread`), sharing $T$
helps; hard / structured BCD often wins in that regime. See notebooks
`01_coupling_soft_vs_hard` and `02_bcd_variants`.

## Common output: `FitResult`

Every solver returns a [`FitResult`](../usage/api.md#fitresult) with
`T`, `O`, `pi`, iteration counts, optional `loss_history` /
`jpt_recon_history`, and `.to_hmm()`.
