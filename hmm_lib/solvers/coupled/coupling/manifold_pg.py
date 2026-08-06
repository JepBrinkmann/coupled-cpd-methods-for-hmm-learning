"""Manifold projected-gradient coupling — a few inner gradient steps on the
stacked LS objective, each followed by a simplex-column projection.
"""

from __future__ import annotations

import numpy as np

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    align_AOC_by_T_probes_ctx,
    apply_lambda_T,
    project_cols,
    resolve_channel_weights,
    stack_OC,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverState

_DEFAULT_ETA = 0.1


class ManifoldPGCoupling:
    """Projected gradient descent for T on the probability-simplex manifold."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        K = ctx.K
        params = ctx.params

        T_probes = [
            project_cols(np.linalg.pinv(state.O[n]) @ state.C[n], ctx)
            for n in range(ctx.N)
        ]
        _, state = align_AOC_by_T_probes_ctx(state, T_probes, ctx)

        w = resolve_channel_weights(state, ctx)
        O_stack, C_stack = stack_OC(state.O, state.C, w)
        eta = params.md_step_T if params.md_step_T > 0.0 else _DEFAULT_ETA

        T = state.T.copy()
        for _ in range(params.md_inner):
            grad = -O_stack.T @ (C_stack - O_stack @ T)
            T = T - eta * grad
            T = project_cols(T, ctx)

        T = apply_lambda_T(T, params.lambda_T, K)

        state.T = T
        state.pi = _stationary(T)
        return state
