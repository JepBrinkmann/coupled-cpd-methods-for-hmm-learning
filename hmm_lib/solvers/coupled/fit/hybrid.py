"""Fit 2 (hybrid / struct) — structured A/C blend with ALS O update.

Taxonomy v2 fit **2** (registry ``hybrid``).  Persists free CP factors
``A, O, C`` (not ephemeral).
"""

from __future__ import annotations

from hmm_lib.solvers.coupled.coupling.protocol import project_cols, revive_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import als_update, form2_A


class HybridFit:
    """Per-channel A/C structure blend + mode-2 ALS on O; persists A, O, C."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        alpha = ctx.params.alpha
        T, pi = state.T, state.pi

        for n in range(ctx.N):
            B_n = state.O[n]
            C_n = B_n @ T

            # --- A: ALS blended with Form2(B, T, π) ---
            A_als = als_update(ctx.P1[n], B_n, C_n)
            A_n = project_cols(alpha * A_als + (1.0 - alpha) * form2_A(B_n, T, pi), ctx)

            # --- C: ALS blended with B @ T ---
            C_als = als_update(ctx.P3[n], A_n, B_n)
            C_n = project_cols(alpha * C_als + (1.0 - alpha) * (B_n @ T), ctx)

            # --- O: mode-2 ALS (A ⊙ C) ---
            O_n = als_update(ctx.P2[n], A_n, C_n)
            O_n = revive_cols(project_cols(O_n, ctx), ctx.D, ctx.params.min_col_sum)

            state.A[n], state.O[n], state.C[n] = A_n, O_n, C_n

        return state
