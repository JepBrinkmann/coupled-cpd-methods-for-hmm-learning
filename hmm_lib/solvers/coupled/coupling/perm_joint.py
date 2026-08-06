"""Permutation-joint coupling — alternate hard ``{P_n}`` and stacked ``T``.

Taxonomy **h** (competitive).  Alternating minimisation of

    Σ_n ‖C^{(n)} − O^{(n)} P_n T P_nᵀ‖_F²

approximated by: (1) hard-align each probe onto the current shared ``T``,
(2) stacked NNLS for ``T``, repeat ``md_inner`` times.

Purely JPT / factor based — no sequence data.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    align_AOC_to_shared_T,
    apply_lambda_T,
    project_cols,
    resolve_channel_weights,
    revive_cols,
    stack_OC,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverState


class PermJointCoupling:
    """Alternate per-channel hard ``T``-alignment and stacked NNLS."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        K = ctx.K
        params = ctx.params
        n_inner = max(2, int(params.md_inner) + 1)
        method = params.perm_method

        T = state.T_prev if state.T_prev is not None else state.T

        for _ in range(n_inner):
            T_probes = [
                project_cols(np.linalg.pinv(state.O[n]) @ state.C[n], ctx)
                for n in range(ctx.N)
            ]
            _, state = align_AOC_to_shared_T(
                state, T_probes, T, method=method,
            )

            w = resolve_channel_weights(state, ctx)
            O_stack, C_stack = stack_OC(state.O, state.C, w)
            T_new = np.zeros((K, K))
            for j in range(K):
                sol, _ = nnls(O_stack, C_stack[:, j])
                T_new[:, j] = sol
            T = project_cols(T_new, ctx)

        T = apply_lambda_T(T, params.lambda_T, K)
        T = project_cols(T, ctx)
        T = revive_cols(T, K, params.min_col_sum)

        state.T = T
        state.pi = _stationary(T)
        return state
