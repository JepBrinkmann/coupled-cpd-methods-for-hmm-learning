# Structured_BCD_CPD — combo **2b** (struct/nnls)

**Taxonomy:** fit **2** `hybrid` (short `struct`) × coupling **b**
`stacked_nnls` ([combo taxonomy](combo_taxonomy.md)). Prefer
`make_named_solver("2b", …)`. v1 alias **`4b`** still resolves.

On mild, **`2c`** (struct/pinv, $0.031$) and **`2h`** (struct/perm_joint,
$0.0155$) both beat **2b** ($0.102$) by a wide margin — the NNLS stack
fights this fit's already-structured $C$. Treat **2b** as the legacy
entry point, not the recommended pairing.

Code: legacy shim `Structured_BCD_CPD` →
`JPTSolver(fit=hybrid, coupling=stacked_nnls)`; block itself is
`hmm_lib/solvers/coupled/fit/hybrid.py`.
Math: [fit 2](fit_blocks.md#2--hybrid-short-struct--competitive),
[coupling b](coupling_blocks.md).

---

## What the fit block does

Per channel, one outer step, with the shared $(T,\pi)$ fixed:

1. $A\leftarrow\psi(\alpha A_{\mathrm{ALS}}+(1-\alpha)\mathrm{Form2}(O,T,\pi))$
   with $A_{\mathrm{ALS}}=\mathrm{ALS}_1(P_{(1)};O,OT)$,
2. $C\leftarrow\psi(\alpha C_{\mathrm{ALS}}+(1-\alpha)OT)$
   with $C_{\mathrm{ALS}}=\mathrm{ALS}_3(P_{(3)};A,O)$,
3. $O\leftarrow$ mode-2 ALS against those $A,C$, then projection and
   dead-column revival.

So the $O$ block is CP-ALS-flavoured (it uses the just-computed
$\alpha$-blended $A,C$), unlike the experimental [`bcd`](hard_bcd.md)
block, which plugs in pure Form-2 quantities.

## State: $A$, $O$, $C$ are persisted

`HybridFit` writes all three factors to `SolverState` and they survive to
the next iteration. The older description of `Structured_BCD` — "stores
only $(O,T,\pi)$ and builds **ephemeral** $A,C$" — describes the retired
standalone class, **not** the composable driver. Under `JPTSolver` the
coupling block reads the same persisted $A,O,C$ as for any other fit.

Consequences worth knowing:

- Coupling **f** (`combined_form2`) has a genuine free $A$ to work with
  here, since $A$ is an $\alpha$-blend rather than exactly
  $\mathrm{Form2}$.
- The $(1-\alpha)$ pull of $C$ toward $OT$ makes the stacked residual
  partly circular; at $\alpha=0.95$ that is a $5\,\%$ effect, not the
  tautology $C=OT$ would create.

---

## Structural model

```math
P^{(n)}
\approx
[\![A^{(n)}, B^{(n)}, C^{(n)}]\!],
\qquad
B^{(n)}=O^{(n)},
```

```math
A^{(n)}\approx B^{(n)} G,
\qquad
C^{(n)}\approx B^{(n)} H,
```

with Form-2 maps for $G,H$ under the current $(T,\pi)$ — approached
softly through the $\alpha$-blend rather than imposed exactly. See
[fit blocks — struct](fit_blocks.md#2--hybrid-short-struct--competitive)
for the update equations used in the composable driver.

---

## See also

- [Combo taxonomy](combo_taxonomy.md) — **2a–2h**
- [Overview](overview.md)
- Experimental Form-2 BCD: [hard_bcd](hard_bcd.md)
