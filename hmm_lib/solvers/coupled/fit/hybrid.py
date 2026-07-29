"""Fit 4 — HybridFit: structured A/C blend with an ALS or NNLS O update.

Ported from ``hmm_lib.solvers.cpd.structured_bcd.Structured_BCD_CPD``
(A/B/C block).
"""

from __future__ import annotations

import numpy as np

from hmm_lib.solvers.coupled.coupling.protocol import project_cols, revive_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import als_update, form2_A
from hmm_lib.utils.math import khatri_rao, proj_simplex


class HybridFit:
    """Per-channel A/C structure blend, ALS-or-NNLS O update; persists ALS A,C."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        alpha = ctx.params.alpha
        T, pi = state.T, state.pi
        K = ctx.K

        for n in range(ctx.N):
            B_n = state.O[n]
            C_n = B_n @ T

            # --- A: ALS blended with Form2(B, T, π) ---
            A_als = als_update(ctx.P1[n], B_n, C_n)
            A_n = project_cols(alpha * A_als + (1.0 - alpha) * form2_A(B_n, T, pi), ctx)

            # --- C: ALS blended with B @ T ---
            C_als = als_update(ctx.P3[n], A_n, B_n)
            C_n = project_cols(alpha * C_als + (1.0 - alpha) * (B_n @ T), ctx)

            # --- O (was B): mode-2 block, ALS or column NNLS ---
            if ctx.params.use_nnls_O:
                KR = khatri_rao(C_n, A_n)
                B_new = B_n.copy()
                for j in range(K):
                    residual = ctx.P2[n].copy()
                    for k in range(K):
                        if k != j:
                            residual -= np.outer(B_new[:, k], KR[:, k])
                    col = KR[:, j]
                    norm_k2 = max(float(col @ col), 1e-15)
                    b_ls = (residual @ col) / norm_k2
                    B_new[:, j] = proj_simplex(np.maximum(b_ls, 0.0))
                O_n = B_new
            else:
                O_n = als_update(ctx.P2[n], A_n, C_n)  # mode-2: A ⊙ C

            O_n = revive_cols(project_cols(O_n, ctx), ctx.D, ctx.params.min_col_sum)

            state.A[n], state.O[n], state.C[n] = A_n, O_n, C_n

        return state
