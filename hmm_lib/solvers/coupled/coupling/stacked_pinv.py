"""Stacked pseudo-inverse coupling — closed-form LS solve of the stacked system."""

from __future__ import annotations

import numpy as np

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    align_AOC_by_T_probes_ctx,
    apply_lambda_T,
    project_cols,
    resolve_channel_weights,
    revive_cols,
    stack_OC,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverState


class StackedPinvCoupling:
    """T = pinv(O_stack) @ C_stack, then project / revive dead columns."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        K = ctx.K

        T_probes = [
            project_cols(np.linalg.pinv(state.O[n]) @ state.C[n], ctx)
            for n in range(ctx.N)
        ]
        _, state = align_AOC_by_T_probes_ctx(state, T_probes, ctx)

        w = resolve_channel_weights(state, ctx)
        O_stack, C_stack = stack_OC(state.O, state.C, w)

        T = np.linalg.pinv(O_stack) @ C_stack
        T = apply_lambda_T(T, ctx.params.lambda_T, K)
        T = project_cols(T, ctx)
        T = revive_cols(T, K, ctx.params.min_col_sum)

        state.T = T
        state.pi = _stationary(T)
        return state
