# Solvers overview

**Two ways to learn the multivariate HMM:** fit third-order moments
(JPTs) with **CP-ALS** or **Form-2 BCD**, or maximise sequence
likelihood with Baum–Welch. The codebase lives under
`hmm_lib/solvers/cpd/`, but not everything there is CPD — the hard BCD
solvers are block coordinate descent on $(O,T,\pi)$ with Form-2
structure, not rank-$K$ tensor factorization with free factors.

Within the JPT family, **coupled** methods differ by (1) the **fit
block** (how $A,O,C$ are updated against $\widehat{P}^{(n)}$) and (2) the
**coupling block** (how a shared $T$ is imposed). IDs: fit **1–5**,
coupling **a–f**. Full matrix, package layout, and staged experiments:
[combo taxonomy](combo_taxonomy.md). Uncoupled CPD and Baum–Welch stay
outside that framework.

Code: [`hmm_lib/solvers/`](../../hmm_lib/solvers/).

Soft Coupled CPD is the paper baseline
([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).
Multistream Baum–Welch follows product-emission EM
([Baggenstoss, 2001](../references.md#ref-baggenstoss2001)).

---

## Inputs and outputs

| Family | Input | Output |
|--------|-------|--------|
| JPT-based (CP-ALS or Form-2 BCD) | list of empirical JPTs $^{(m)}\underline{\mathbf{P}}^{(n)}$ of shape $(D,D,D)$ | `FitResult` with $(\hat T,\{\hat O^{(n)}\},\hat\pi)$ |
| Baum–Welch | raw multi-channel sequences | same `FitResult` |

All methods target the same parameter space; they differ in loss and in
how $T$ is coupled. Evaluation uses permutation-aligned relative
Frobenius error ([norms](../math/norms.md)).

---

## Taxonomy

```
sequences / JPTs
    │
    ├─ BaumWelch ──────────────── classical EM (not JPT tensor fit)
    │     default: multistream (shared T, product emissions)
    │
    └─ JPT-based
         │
         ├─ CP-ALS family  (true CPD: free A,B,C persisted across iters)
         │    ├─ UncoupledCPD ──────── no shared T during fit
         │    ├─ CoupledCPD ────────── soft shared T (α-blend + average)
         │    └─ Coupled_ALS_NNLS_CPD  soft factors, joint NNLS for T
         │
         ├─ Structured_BCD_CPD ────── hybrid (see below)
         │
         └─ Form-2 BCD family  (NOT CPD: store O,T,π; A,C derived)
              ├─ PINV_BCD_CPD       T ← stacked pseudoinverse
              ├─ NNLS_BCD_CPD       T ← stacked nonnegative LS
              └─ Mirror_BCD_CPD     O/T ← mirror descent (+ LS mix)
```

**CP-ALS vs Form-2 BCD.** CP-ALS treats $\widehat{P}^{(n)}$ as a
rank-$K$ CP decomposition with **independent** factor matrices
$A^{(n)},B^{(n)},C^{(n)}$ updated by alternating least squares on
mode-1/2/3 unfoldings and **kept across outer iterations**. Form-2 BCD
never keeps free $A,C$: it stores $(O^{(n)},T,\pi)$, sets
$A^{(n)}=\mathrm{Form2}(O^{(n)},T,\pi)$ and $C^{(n)}=O^{(n)}T$ by
construction, and alternates LS blocks on $O^{(n)}$ and $T$. That is
**not** multilinear CP. The code reuses `als_update` as a matrix LS
helper, but Form-2 BCD never touches $P_{(1)}$.

**Structured_BCD** sits between them: like Form-2 BCD it only
**stores** $(O,T,\pi)$, and its $T$ block is identical to NNLS_BCD
($C_{\mathrm{hat}}$ from $P_{(3)}$, stacked NNLS). But its $O$ block
is Coupled-style: ephemeral $A,C$ get $\alpha$-blended ALS updates on
$P_{(1)}$ and $P_{(3)}$ before the mode-2 update of $B=O$. So it uses
all three unfoldings in the fit block, without being free-factor CPD.

---

## Two operational blocks

Every JPT-based solver alternates two kinds of work
([combo taxonomy](combo_taxonomy.md#naming)):

| Block | What it does | Also called |
|-------|--------------|-------------|
| **Fit block** | Update emissions / factors against $\widehat{P}^{(n)}$ | CP-ALS or $O$ update — [math](fit_blocks.md) |
| **Coupling block** | Impose (or recover) a **shared** $T$, align channel labels, set $\pi$ | formerly “T block” — [math](coupling_blocks.md) |

The **fit block** splits into two genuinely different mechanisms:

| Mechanism | Variables stored | Unfoldings used | Multilinear CP? |
|-----------|------------------|-----------------|-----------------|
| **CP-ALS** | free $A,B,C,\lambda$ | $P_{(1)},P_{(2)},P_{(3)}$ — all three modes | yes |
| **Form-2 BCD** | $O,T,\pi$; $A,C$ derived each step | $P_{(2)}$ for $O$; $P_{(3)}$ only to build $C_{\mathrm{hat}}$ targets for $T$ | **no** |

**Do hard BCD solvers differ only in the $T$ block?** Within Form-2 BCD
(PINV / NNLS / Mirror), yes — they share the same $O$ block and differ
only in how the stacked $C_{\mathrm{hat}}\approx OT$ system is solved.
But Form-2 BCD as a whole is a **different fit mechanism** from CP-ALS,
not a different $T$ coupler on the same CPD loop.

**Do Form-2 BCD methods “do CPD”?** No. They minimize JPT reconstruction
error under Form-2 structure, but they do not maintain or alternate free
CP factors. $A$ and $C$ are **computed** from $(O,T,\pi)$; only $O$ is
optimized in the fit block (via a mode-2 LS step on $P_{(2)}$). The
$T$ block runs a separate mode-3 LS to get $C_{\mathrm{hat}}^{(n)}$,
then solves for $T$ — again not a CP mode update.

$\pi$ is always $\mathrm{stationary}(T)$ in coupled / hard loops.
Uncoupled CP-ALS recovers per-channel $\pi^{(n)}$ from $\lambda^{(n)}$,
then averages after alignment.

### Per-method breakdown

| Method | Fit block | $T$ / $\pi$ / permutation block |
|--------|-----------|----------------------------------|
| **`UncoupledCPD`** | **CP-ALS:** independent mode-1/2/3 updates on free $(A,B,C,\lambda)$ per channel. | **Post-hoc:** Form-2 inversion; align; average $T^{(n)}\to\hat T$. |
| **`CoupledCPD`** | **CP-ALS + $\alpha$-structure:** ALS on $A,B,C$ with $A,C$ blended toward Form-2 given current $T$. | **Soft:** $T^{(n)}\leftarrow\mathrm{pinv}(B^{(n)})C^{(n)}$; align; $\rho$-momentum average; $\pi\leftarrow\mathrm{stationary}(T)$. |
| **`Coupled_ALS_NNLS_CPD`** | **Same CP-ALS block as CoupledCPD.** | **Hard:** stacked NNLS on $(B_{\mathrm{stack}},C_{\mathrm{stack}})$; optional $\rho$, $\lambda_T$; $\pi\leftarrow\mathrm{stationary}(T)$. |
| **`PINV_BCD_CPD`** | **Form-2 BCD on $O$:** $A=\mathrm{Form2}(O,T,\pi)$, $C=OT$ fixed; mode-2 LS on $P_{(2)}$ for $O^{(n)}$ only. No $P_{(1)}$. | **Hard:** align; $C_{\mathrm{hat}}^{(n)}\leftarrow$ mode-3 LS on $P_{(3)}$; $T\leftarrow\mathrm{pinv}(O_{\mathrm{stack}})\,C_{\mathrm{stack}}$; $\pi\leftarrow\mathrm{stationary}(T)$. |
| **`NNLS_BCD_CPD`** | **Same Form-2 BCD on $O$** as PINV. | **Hard:** same $C_{\mathrm{hat}}$; stacked NNLS; align by $C$; $\pi\leftarrow\mathrm{stationary}(T)$. |
| **`Mirror_BCD_CPD`** | **Form-2 BCD on $O$**, LS + mirror mix on $P_{(2)}$. | **Hard:** mirror + LS on stacked $(O,C_{\mathrm{hat}})$; align by $C$; $\pi\leftarrow\mathrm{stationary}(T)$. |
| **`Structured_BCD_CPD`** | **Hybrid:** stores only $O$; ephemeral $A,C$ get $\alpha$-blended ALS on $P_{(1)},P_{(3)}$ then mode-2 ALS for $B=O$ on $P_{(2)}$. | **Hard (same as NNLS_BCD):** $C_{\mathrm{hat}}$ from $P_{(3)}$; stacked NNLS; align; $\pi\leftarrow\mathrm{stationary}(T)$. |

**Form-2 BCD variants (PINV / NNLS / Mirror)** — same $O$ block, different
$T$-block solver:

| | $T$ update |
|--|-----------|
| PINV | closed-form stacked pseudoinverse |
| NNLS | stacked nonnegative LS (per column) |
| Mirror | LS proposal + mirror descent on simplex columns |

**CP-ALS vs Form-2 BCD vs Structured — quick contrast**

```
CP-ALS (Uncoupled, Coupled, ALS+NNLS):
  persist free A, B, C  →  ALS on P_(1), P_(2), P_(3)

Form-2 BCD (PINV, NNLS, Mirror):
  store O, T, π  →  derive A, C  →  LS on P_(2) for O only
                 →  LS on P_(3) for C_hat  →  solve for T

Structured_BCD (hybrid):
  store O, T, π  →  ephemeral A,C via α-ALS on P_(1),P_(3)
                 →  LS on P_(2) for O
                 →  T block = NNLS_BCD (C_hat, stacked NNLS)
```

---

## What they optimize

Let
$`\underline{\mathbf{P}}^{(n)}(O^{(n)},T,\pi)=[\![\pi; A^{(n)}, O^{(n)}, O^{(n)}T]\!]`$
be the Form-2 reconstruction map ([CPD](../theory/cpd.md)). At
convergence this is written $\widehat{\underline{\mathbf{P}}}^{(n)}$.

| Family | Coupling of $T$ | Typical goal |
|--------|-----------------|--------------|
| CP-ALS (uncoupled) | none until post-hoc reconcile | per-channel $`\min\|{}^{(m)}\underline{\mathbf{P}}^{(n)}-[\![\lambda;A,B,C]\!]\|_F`$ |
| CP-ALS (soft / hybrid) | soft average or joint NNLS on factors | same + pull toward Form-2 / shared $T$ |
| Form-2 BCD | one $T$ every outer iter | $`\sum_n\|{}^{(m)}\underline{\mathbf{P}}^{(n)}-\underline{\mathbf{P}}^{(n)}(O^{(n)},T,\pi)\|_F`$ under shared $T$ |
| Baum–Welch | hard (EM) | maximize $`P(Y_{1:m}^{(1:N)})`$ — **not** a JPT loss |

JPT methods never see the full path likelihood; BW never builds a JPT fit.

---

## Comparison table

See [Two operational blocks](#two-operational-blocks) and
[combo taxonomy](combo_taxonomy.md) for the fit × coupling split.
Summary:

| Method | Fit block | Shared $T$ block | Page |
|--------|-----------|------------------|------|
| `UncoupledCPD` | CP-ALS (all modes) / channel | reconcile after fit | [uncoupled](uncoupled.md) |
| `CoupledCPD` | CP-ALS + soft $\alpha$ on $A,C$ | soft average of pinv probes | [coupled](coupled.md) |
| `Coupled_ALS_NNLS_CPD` | CP-ALS + soft $\alpha$ (same as coupled) | hard stacked NNLS | [als+nnls](coupled_als_nnls.md) |
| `PINV_BCD_CPD` | Form-2 BCD: $P_{(2)}$ only for $O$ | hard stacked pinv | [hard BCD](hard_bcd.md) |
| `NNLS_BCD_CPD` | Form-2 BCD: $P_{(2)}$ only for $O$ | hard stacked NNLS | [hard BCD](hard_bcd.md) |
| `Mirror_BCD_CPD` | Form-2 BCD: $P_{(2)}$ + mirror | hard stacked mirror/LS | [hard BCD](hard_bcd.md) |
| `Structured_BCD_CPD` | hybrid: α-ALS on ephemeral $A,C$; store $O$ | hard stacked NNLS ($C_{\mathrm{hat}}$) | [structured](structured.md) |
| `BaumWelch` (`multistream`) | *(none — sequence EM)* | hard EM M-step | [BW](baum_welch.md) |

---

## When to use which

| Situation | Prefer |
|-----------|--------|
| Baseline without coupling | `UncoupledCPD` |
| Paper soft method / mild regimes | `CoupledCPD` |
| Soft factors but want a joint $T$ LS | `Coupled_ALS_NNLS_CPD` |
| Hard shared $T$, fast closed form | `PINV_BCD_CPD` (Form-2 BCD) |
| Hard $T$ with nonnegativity in the LS step | `NNLS_BCD_CPD` (Form-2 BCD) |
| Simplex-native updates, LS/MD blend | `Mirror_BCD_CPD` (Form-2 BCD) |
| Hybrid: Coupled-style $O$ block + hard NNLS $T$ | `Structured_BCD_CPD` |
| Fair classical likelihood baseline | `BaumWelch(mode="multistream")` |

**Rule of thumb.** With well-separated emissions (low $\phi$, high
`emission_spread`) and large $m$, uncoupled ≈ coupled. When emissions
overlap, sharing $T$ helps; Form-2 BCD and structured CP-ALS often win in
that regime ([emission geometry](../theory/emission_difficulty.md)).
Notebooks: `03_solvers`, plus `notebooks/experiments/` for difficulty axes.

---

## Shared algorithmic pieces

Regardless of solver, the same building blocks recur:

| Piece | Role | Doc |
|-------|------|-----|
| Form 2 | $A,B,C$ ↔ $(O,T,\pi)$ | [CPD](../theory/cpd.md) |
| ALS update | mode-$n$ least squares | [tensor ops](../math/tensor_ops.md) |
| $\psi$ | column-stochastic projection | [projections](../math/projections.md) |
| $T$-matching | align channel labels via $T\mapsto PTP^\top$ | [permutation](../permutation_matching.md) |
| $\alpha$-blend | soft ALS vs structure | [CoupledCPD](coupled.md) |
| Stacked $C\approx OT$ | joint $T$ least squares | [hard BCD](hard_bcd.md) |

Common hyperparameters: $\alpha$ (structure blend), $\rho$ (momentum on
$T$), $`\lambda_T`$ (shrink toward $`I_K`$), $\varepsilon$ (stickiness of
synthetic $T$). See [notation](../theory/notation.md).

---

## Common output: `FitResult`

Every solver returns a [`FitResult`](../usage/api.md#fitresult) with
`T`, `O`, `pi`, iteration counts, optional `loss_history` /
`jpt_recon_history`, and `.to_hmm()`.
