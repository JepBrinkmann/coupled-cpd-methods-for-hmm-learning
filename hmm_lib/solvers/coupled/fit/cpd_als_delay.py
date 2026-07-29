"""Fit 2 — CPDAlsDelayFit: pure ALS pass, then a single delayed structure blend.

Same unfoldings as ``CPDAlsFit`` but the Form-2 / ``O @ T`` structural blend is
applied once *after* all three factors have been updated by plain ALS, rather
than being interleaved per-factor.
"""

from __future__ import annotations

from hmm_lib.solvers.coupled.coupling.protocol import project_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import als_update, form2_A


class CPDAlsDelayFit:
    """Pure ALS on A, O, C; then one delayed Form-2 structure projection."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        alpha = ctx.params.alpha
        T, pi = state.T, state.pi

        for n in range(ctx.N):
            A_n, O_n, C_n = state.A[n], state.O[n], state.C[n]

            # --- pass 1: pure ALS, no structure blend ---
            A_n = project_cols(als_update(ctx.P1[n], O_n, C_n), ctx)
            O_n = project_cols(als_update(ctx.P2[n], A_n, C_n), ctx)
            C_n = project_cols(als_update(ctx.P3[n], A_n, O_n), ctx)

            # --- pass 2: one delayed structure projection ---
            A_n = project_cols(alpha * A_n + (1.0 - alpha) * form2_A(O_n, T, pi), ctx)
            C_n = project_cols(alpha * C_n + (1.0 - alpha) * (O_n @ T), ctx)

            state.A[n], state.O[n], state.C[n] = A_n, O_n, C_n

        return state
