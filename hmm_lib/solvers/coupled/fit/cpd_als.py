"""Fit 1 — CPDAlsFit: per-channel ALS blended with Form-2 HMM structure.

Ported from ``hmm_lib.solvers.cpd.coupled.CoupledCPD`` (A/B/C block).
"""

from __future__ import annotations

from hmm_lib.solvers.coupled.coupling.protocol import project_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import als_update, form2_A


class CPDAlsFit:
    """Per-channel ALS on A, O, C, soft-blended with Form-2 structure."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        alpha = ctx.params.alpha
        T, pi = state.T, state.pi

        for n in range(ctx.N):
            A_n, O_n, C_n = state.A[n], state.O[n], state.C[n]

            A_als = als_update(ctx.P1[n], O_n, C_n)
            A_n = project_cols(alpha * A_als + (1.0 - alpha) * form2_A(O_n, T, pi), ctx)

            O_als = als_update(ctx.P2[n], A_n, C_n)
            O_n = project_cols(O_als, ctx)

            C_als = als_update(ctx.P3[n], A_n, O_n)
            C_n = project_cols(alpha * C_als + (1.0 - alpha) * (O_n @ T), ctx)

            state.A[n], state.O[n], state.C[n] = A_n, O_n, C_n

        return state
