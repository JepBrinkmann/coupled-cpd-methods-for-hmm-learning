"""Structured-T coupling — stacked LS with stationarity + stickiness in-loss.

Experimental coupling (no primary taxonomy letter).  After hard probe alignment, refine ``T`` by projected
gradient on

    ½‖C_stack − O_stack T‖_F²
    + (λ_stat/2)‖T π − π‖²
    + (λ_stick/2)‖T − I‖_F²

with ``π`` frozen from the current / previous ``T`` within each outer step.
Uses ``lambda_A`` as ``λ_stat`` and ``lambda_T`` as ``λ_stick``.

Purely JPT / factor based — no sequence data.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    align_AOC_by_T_probes_ctx,
    project_cols,
    resolve_channel_weights,
    revive_cols,
    stack_OC,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverState

_DEFAULT_ETA = 0.2
_DEFAULT_STAT = 0.1


class StructTCoupling:
    """Stacked NNLS warm start + PG with stationarity and stickiness."""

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

        T = np.zeros((K, K))
        for j in range(K):
            sol, _ = nnls(O_stack, C_stack[:, j])
            T[:, j] = sol
        T = project_cols(T, ctx)

        lam_stick = float(params.lambda_T) if params.lambda_T > 0.0 else 0.05
        lam_stat = float(params.lambda_A) if params.lambda_A > 0.0 else _DEFAULT_STAT
        eta = params.md_step_T if params.md_step_T > 0.0 else _DEFAULT_ETA
        n_inner = max(3, int(params.md_inner) + 2)

        # Freeze pi from warm-start / previous shared T for the inner loop.
        pi = _stationary(T)
        I = np.eye(K)

        OtO = O_stack.T @ O_stack
        OtC = O_stack.T @ C_stack

        for _ in range(n_inner):
            # ∇ ½‖C − O T‖² = Oᵀ(O T − C)
            grad = OtO @ T - OtC
            # ∇ ½‖Tπ − π‖² = (Tπ − π) πᵀ
            resid_stat = T @ pi - pi
            grad = grad + lam_stat * np.outer(resid_stat, pi)
            # ∇ ½‖T − I‖² = T − I
            grad = grad + lam_stick * (T - I)
            T = project_cols(T - eta * grad, ctx)

        T = revive_cols(T, K, params.min_col_sum)
        state.T = T
        state.pi = _stationary(T)
        return state
