"""Combined Form-2 coupling — stacked-NNLS init refined by a few gradient
steps that also penalise the Form-2 A residual.

Loss:  sum_n ||C[n] - O[n] T||^2 + lambda_A * sum_n ||A[n] - form2_A(O[n], T, pi)||^2
"""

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
from hmm_lib.solvers.cpd.cpd import form2_A

_DEFAULT_ETA = 0.1
_MIN_REFINE = 3
_MAX_REFINE = 5


class CombinedForm2Coupling:
    """Stacked-NNLS T warm start, refined against the Form-2 A residual too."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        K, N = ctx.K, ctx.N
        params = ctx.params

        T_probes = [
            project_cols(np.linalg.pinv(state.O[n]) @ state.C[n], ctx)
            for n in range(N)
        ]
        _, state = align_AOC_by_T_probes_ctx(state, T_probes, ctx)

        w = resolve_channel_weights(state, ctx)
        O_stack, C_stack = stack_OC(state.O, state.C, w)

        # (1) Warm start: stacked NNLS on (O, C).
        T = np.zeros((K, K))
        for j in range(K):
            sol, _ = nnls(O_stack, C_stack[:, j])
            T[:, j] = sol
        T = project_cols(T, ctx)

        # (2) A handful of gradient-refinement steps that also fold in the
        # Form-2 A residual, freezing pi / D_inv within each step (a cheap
        # Gauss-Newton-style approximation — kept deliberately simple).
        lambda_A = params.lambda_A
        eta = params.md_step_T if params.md_step_T > 0.0 else _DEFAULT_ETA
        n_refine = max(_MIN_REFINE, min(_MAX_REFINE, params.md_inner + 2))

        for _ in range(n_refine):
            pi = _stationary(T)
            grad = -O_stack.T @ (C_stack - O_stack @ T)

            if lambda_A > 0.0:
                Tpi = T @ pi
                inv_Tpi = 1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15)
                D_inv = np.diag(inv_Tpi)

                grad_A = np.zeros((K, K))
                for n in range(N):
                    O_n = state.O[n]
                    M_n = O_n @ np.diag(pi)
                    A_hat_n = form2_A(O_n, T, pi)
                    residual_n = state.A[n] - A_hat_n
                    grad_A += -(D_inv @ residual_n.T @ M_n)
                grad = grad + lambda_A * grad_A

            T = project_cols(T - eta * grad, ctx)

        T = apply_lambda_T(T, params.lambda_T, K)

        state.T = T
        state.pi = _stationary(T)
        return state
