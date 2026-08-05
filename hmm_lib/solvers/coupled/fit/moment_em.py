"""MomentEMFit (experimental): EM on JPT triples under Form-2 structure.

Treat each empirical JPT as a **pseudo-likelihood** multinomial over
overlapping ``(a,b,c)`` triples (windows share observations).  With current
``(O, T, π)`` Form-2 factors, the E-step assigns soft state responsibilities;
the M-step updates emissions from middle-slice soft counts, then rebuilds
``A = Form2`` and a **data-driven** mode-3 ``C`` (``mode3_C_target``), not
``C = OT`` — so stacked couplings retain a residual.

This is EM for the local triple / CPD mixture — **not** full-path
Baum–Welch.  Uses only ``ctx.jpts`` (no sequences).
"""


from __future__ import annotations

import numpy as np

from hmm_lib.solvers.coupled.coupling.protocol import project_cols, revive_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import form2_A, mode3_C_target


def _em_update_O(
    P: np.ndarray,
    O: np.ndarray,
    T: np.ndarray,
    pi: np.ndarray,
) -> np.ndarray:
    """One E–M step for ``O`` from a single JPT under Form-2 factors."""
    A = form2_A(O, T, pi)
    C = O @ T
    # Z[a,b,c] = Σ_k π_k A[a,k] O[b,k] C[c,k]
    Z = np.einsum("k,ak,bk,ck->abc", pi, A, O, C)
    W = P / np.maximum(Z, 1e-300)
    # soft_count[b,k] = Σ_{a,c} P[a,b,c] r[k|abc]
    soft = np.einsum("abc,k,ak,bk,ck->bk", W, pi, A, O, C)
    return soft


class MomentEMFit:
    """Form-2 constrained EM on empirical JPTs; writes A, O, C."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        T, pi = state.T, state.pi
        n_inner = max(1, int(ctx.params.md_inner))

        for n in range(ctx.N):
            O_n = state.O[n]
            P = ctx.jpts[n]

            for _ in range(n_inner):
                soft = _em_update_O(P, O_n, T, pi)
                O_n = project_cols(soft, ctx)
                O_n = revive_cols(O_n, ctx.D, ctx.params.min_col_sum)

            state.O[n] = O_n
            state.A[n] = project_cols(form2_A(O_n, T, pi), ctx)
            # Data-driven C (not OT) so stacked coupling has a residual.
            state.C[n] = project_cols(mode3_C_target(ctx.P3[n], O_n, T, pi), ctx)

        return state
