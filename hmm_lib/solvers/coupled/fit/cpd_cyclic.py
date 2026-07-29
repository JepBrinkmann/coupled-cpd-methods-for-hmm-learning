"""Fit — CPDCyclicFit: multi-sweep column-cyclic CP-ALS + Form-2 blend.

Updates rank-1 columns with residual ALS, then soft-blends toward Form-2.
Uses ``project_cols`` (same stochastic projection as ``cpd_als``) and
``o_passes`` full K-cycles per outer step so factors actually move
(single-pass cyclic was falsely converging in ~0.05 s).
"""

from __future__ import annotations

import numpy as np

from hmm_lib.core.jpt import unfold
from hmm_lib.solvers.coupled.coupling.protocol import project_cols, revive_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import form2_A
from hmm_lib.utils.math import khatri_rao


def _reconstruct(A: np.ndarray, O: np.ndarray, C: np.ndarray) -> np.ndarray:
    D, K = A.shape
    P = np.zeros((D, D, D))
    for k in range(K):
        P += np.einsum("i,j,l->ijl", A[:, k], O[:, k], C[:, k])
    return P


def _rank1_ls(R_mode: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = khatri_rao(v.reshape(-1, 1), w.reshape(-1, 1))[:, 0]
    denom = float(z @ z) + 1e-15
    return (R_mode @ z) / denom


class CPDCyclicFit:
    """Multi-sweep column-cyclic ALS with soft Form-2 blend."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        alpha = ctx.params.alpha
        T, pi = state.T, state.pi
        K = ctx.K
        n_sweeps = max(1, ctx.params.o_passes)

        for n in range(ctx.N):
            A_n = state.A[n].copy()
            O_n = state.O[n].copy()
            C_n = state.C[n].copy()
            P = ctx.jpts[n]

            for _ in range(n_sweeps):
                for k in range(K):
                    P_hat = _reconstruct(A_n, O_n, C_n)
                    R = P - P_hat + np.einsum(
                        "i,j,l->ijl", A_n[:, k], O_n[:, k], C_n[:, k],
                    )
                    R1, R2, R3 = unfold(R, 0), unfold(R, 1), unfold(R, 2)
                    A_struct = form2_A(O_n, T, pi)
                    C_struct = O_n @ T

                    a_ls = _rank1_ls(R1, O_n[:, k], C_n[:, k])
                    A_n[:, k] = project_cols(
                        (
                            alpha * a_ls + (1.0 - alpha) * A_struct[:, k]
                        ).reshape(-1, 1),
                        ctx,
                    )[:, 0]

                    o_ls = _rank1_ls(R2, A_n[:, k], C_n[:, k])
                    O_n[:, k] = project_cols(o_ls.reshape(-1, 1), ctx)[:, 0]

                    c_ls = _rank1_ls(R3, A_n[:, k], O_n[:, k])
                    C_n[:, k] = project_cols(
                        (
                            alpha * c_ls + (1.0 - alpha) * C_struct[:, k]
                        ).reshape(-1, 1),
                        ctx,
                    )[:, 0]

            A_n = project_cols(
                alpha * A_n + (1.0 - alpha) * form2_A(O_n, T, pi), ctx,
            )
            O_n = revive_cols(project_cols(O_n, ctx), ctx.D, ctx.params.min_col_sum)
            C_n = project_cols(alpha * C_n + (1.0 - alpha) * (O_n @ T), ctx)

            state.A[n], state.O[n], state.C[n] = A_n, O_n, C_n

        return state
