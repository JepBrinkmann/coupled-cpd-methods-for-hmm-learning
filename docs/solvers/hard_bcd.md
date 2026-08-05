# Form-2 BCD — experimental (`bcd` × stacked couplings)

**Status:** **experimental** (taxonomy v2). No fit number. Screened on
the mild panel; fragile cold-start and collapse under soft / pinv /
consensus couplings. Kept in code and math docs; not on the promising
overnight panel until a major redesign.

**Do not call this "fit 3".** Under v1 it was numbered **3**; in v2 fit
**3** is `extrap` (`cpd_als_extrap`) and the competitive ID **`3c`** is
extrap/pinv, **not** PINV_BCD. Refer to these solvers by registry key
only.

## Construction

```python
from hmm_lib.solvers.coupled.registry import make_named_solver, make_solver

make_solver("bcd", "stacked_pinv", K=4, max_iter=500)
make_named_solver("bcd+stacked_pinv", K=4, max_iter=500)   # registry key
make_named_solver("pinv_bcd", K=4, max_iter=500)           # legacy name
```

| Legacy class | Registry key | Legacy combo name | Coupling |
|--------------|--------------|-------------------|----------|
| `NNLS_BCD_CPD` | `bcd+stacked_nnls` | `nnls_bcd` | **b** `stacked_nnls` |
| `PINV_BCD_CPD` | `bcd+stacked_pinv` | `pinv_bcd` | **c** `stacked_pinv` |
| `Mirror_BCD_CPD` | `bcd+stacked_mirror` | `mirror_bcd` | **d** `stacked_mirror` |

`mirror_bcd` additionally defaults to `init="identity_perturbed"` on the
named path. Nothing stops you pairing `bcd` with any other coupling —
`bcd+perm_joint` is in fact its best mild cell.

For hybrid CP-ALS-style $O$ updates with a hard shared $T$, see
[Structured_BCD_CPD](structured.md) (**2b** / **2c**).
Full grid: [overview](overview.md). Math:
[fit blocks — `bcd`](fit_blocks.md#bcd-short-bcd--experimental),
[coupling blocks](coupling_blocks.md).

Legacy shims live under [`hmm_lib/solvers/cpd/`](../../hmm_lib/solvers/cpd/);
the block itself is `hmm_lib/solvers/coupled/fit/bcd.py`.

---

## What "BCD" means here

The fit block works in HMM parameters $(O^{(n)},T,\pi)$: during the $O$
update it does **not** treat $A,C$ as free CP factors, but plugs in the
Form-2 quantities

```math
A_{\mathrm{tmp}}=\mathrm{Form2}(O^{(n)},T,\pi),
\qquad
C_{\mathrm{tmp}}=O^{(n)}T,
```

and solves mode-2 least squares for $O^{(n)}$ (repeated `o_passes`
times), with $T,\pi$ fixed.

## State: $A$, $O$, $C$ are persisted, not derived

`BCDFit` **writes all three factors to `SolverState`** at the end of each
step:

```math
A^{(n)}\leftarrow\psi\bigl(\mathrm{Form2}(O^{(n)},T,\pi)\bigr),
\qquad
C^{(n)}\leftarrow\psi\bigl(\texttt{mode3\_C\_target}(P^{(n)}_{(3)},O^{(n)},T,\pi)\bigr).
```

Two corrections to earlier descriptions of this page:

1. **$A,C$ are not "ephemeral" or "recomputed each step by the
   coupling".** They live on state exactly like every other fit block's
   output; the composable driver has no separate path for BCD. The
   Form-2 plugs $A_{\mathrm{tmp}},C_{\mathrm{tmp}}$ above are local
   variables inside the $O$ solve and are not what gets stored.
2. **$C \ne OT$.** The stored $C$ is `mode3_C_target`, i.e. a mode-3 ALS
   solve against the data with a Form-2 $A$. Storing $C=OT$ would make
   the stacked couplings solve
   $\min_T\|C_{\mathrm{stack}}-O_{\mathrm{stack}}T\|_F$ against a
   residual they constructed themselves — they would return the $T$ they
   were handed, and the coupling would be a no-op.

$O$ additionally passes through dead-column revival (`min_col_sum`).

---

## Mild results (measured)

Medians over 5 runs, $K{=}4$, $D{=}30$, $N{=}5$, $m{=}10^6$:

| Combo | $C_{\mathrm{total}}$ |
|-------|----------------------|
| `bcd+perm_joint` | $0.116$ |
| `bcd+stacked_nnls` | $0.154$ |
| `bcd+manifold_pg` | $0.243$ |
| `bcd+stacked_pinv` | $0.989$ |
| `bcd+stacked_mirror` | $1.385$ |
| `bcd+probe_consensus` | $1.531$ |
| `bcd+soft_probe` | $1.537$ |
| `bcd+combined_form2` | $1.562$ |

Even the best cell is roughly $8\times$ worse than **1b** ($0.027$), which
is why the family is demoted. The spread also shows the failure is
coupling-dependent: the Form-2 $O$ block only survives when the coupling
imposes nonnegativity or re-solves the labelling.

---

## See also

- [Combo taxonomy](combo_taxonomy.md)
- [Structured (2b)](structured.md)
- [Fit blocks](fit_blocks.md), [coupling blocks](coupling_blocks.md)
