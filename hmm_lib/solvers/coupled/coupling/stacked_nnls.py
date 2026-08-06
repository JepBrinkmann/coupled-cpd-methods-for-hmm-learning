"""Stacked NNLS coupling — solve min ||C_stack - O_stack T|| column-wise via NNLS."""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    align_AOC_by_T_probes_ctx,
    apply_lambda_T,
    project_cols,
    resolve_channel_weights,
    stack_OC,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverState


class StackedNNLSCoupling:
    """Column-wise non-negative least squares on the stacked (O, C) system."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        K = ctx.K

        T_probes = [
            project_cols(np.linalg.pinv(state.O[n]) @ state.C[n], ctx)
            for n in range(ctx.N)
        ]
        _, state = align_AOC_by_T_probes_ctx(state, T_probes, ctx)

        w = resolve_channel_weights(state, ctx)
        O_stack, C_stack = stack_OC(state.O, state.C, w)

        T = np.zeros((K, K))
        for j in range(K):
            sol, _ = nnls(O_stack, C_stack[:, j])
            T[:, j] = sol

        T = apply_lambda_T(T, ctx.params.lambda_T, K)
        T = project_cols(T, ctx)

        beta = ctx.params.momentum_beta
        if beta > 0.0 and state.T_prev is not None:
            T = project_cols(T + beta * (T - state.T_prev), ctx)

        state.T = T
        state.pi = _stationary(T)
        return state
