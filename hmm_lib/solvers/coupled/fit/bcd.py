"""BCDFit (experimental): block-coordinate O update with T, pi fixed.

Persists ``A, O, C``.  After mode-2 ALS on ``O``, rebuilds ``A = Form2`` and
a **data-driven** mode-3 ``C`` (``mode3_C_target``), not ``C = OT`` — so
stacked couplings retain a residual.
"""

from __future__ import annotations

from hmm_lib.solvers.coupled.coupling.protocol import project_cols, revive_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import als_update, form2_A, mode3_C_target


class BCDFit:
    """Mode-2 ALS on O (``o_passes`` sweeps); then data-driven A, C targets."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        T, pi = state.T, state.pi

        for _ in range(ctx.params.o_passes):
            for n in range(ctx.N):
                O_n = state.O[n]
                A_tmp = form2_A(O_n, T, pi)
                C_tmp = O_n @ T
                O_n = als_update(ctx.P2[n], A_tmp, C_tmp)
                O_n = revive_cols(project_cols(O_n, ctx), ctx.D, ctx.params.min_col_sum)
                state.O[n] = O_n

        for n in range(ctx.N):
            O_n = state.O[n]
            state.A[n] = project_cols(form2_A(O_n, T, pi), ctx)
            state.C[n] = project_cols(mode3_C_target(ctx.P3[n], O_n, T, pi), ctx)

        return state
