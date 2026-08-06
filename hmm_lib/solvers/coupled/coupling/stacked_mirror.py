"""Stacked mirror-descent coupling — blend a stacked LS proposal with an
exponentiated-gradient (mirror descent) step on the simplex.

Mirrors the T block of :class:`hmm_lib.solvers.cpd.mirror_bcd.Mirror_BCD_CPD`.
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
from hmm_lib.utils.math.mirror_descent import mirror_descent_simplex_columns


class StackedMirrorCoupling:
    """Mix a pinv least-squares proposal with a mirror-descent proposal."""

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

        # Least-squares proposal.
        T_ls = np.linalg.pinv(O_stack) @ C_stack
        T_ls = project_cols(T_ls, ctx)

        # Mirror-descent proposal, taken w.r.t. the current T.
        T_base = state.T
        residual = C_stack - O_stack @ T_base
        grad = -O_stack.T @ residual
        T_md = mirror_descent_simplex_columns(
            T_base, grad, step_size=params.md_step_T, n_inner=params.md_inner
        )

        ls_weight = params.ls_weight
        T = project_cols(ls_weight * T_ls + (1.0 - ls_weight) * T_md, ctx)
        T = apply_lambda_T(T, params.lambda_T, K)

        state.T = T
        state.pi = _stationary(T)
        return state
