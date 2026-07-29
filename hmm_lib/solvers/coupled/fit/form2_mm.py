"""Fit — Form2MMFit: direct Form-2 moment matching on the full JPT.

Projected gradient on

    L(O) = ½ || P − JPT(O, T, π) ||_F²

with **normalized** steps (raw grads are huge and the untuned ``η=0.3``
walked off the simplex / stalled).  Optional BCD-style ALS warm-start on
``O`` each outer step stabilizes the PG.

Writes column-stochastic ``A=Form2`` and data-driven mode-3 ``C``.
"""

from __future__ import annotations

import numpy as np

from hmm_lib.solvers.coupled.coupling.protocol import project_cols, revive_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import als_update, form2_A, mode3_C_target
from hmm_lib.utils.cpd.ops import cpd_reconstruct_lambda
from hmm_lib.utils.jpt.hmm_jpt import hmm_to_cpd_factors


def _form2_M(T: np.ndarray, pi: np.ndarray) -> np.ndarray:
    Tpi = T @ pi
    inv = 1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15)
    return np.diag(pi) @ T.T @ np.diag(inv)


def grad_O_moment_loss(
    P: np.ndarray,
    O: np.ndarray,
    T: np.ndarray,
    pi: np.ndarray,
) -> np.ndarray:
    A, _, C = hmm_to_cpd_factors(O, T, pi)
    P_hat = cpd_reconstruct_lambda(A, O, C, pi)
    R = P - P_hat
    M = _form2_M(T, pi)
    K = O.shape[1]
    g = np.zeros_like(O)

    for k in range(K):
        pk = float(pi[k])
        w_A = np.einsum("ubc,b,c->u", R, O[:, k], C[:, k])
        g -= pk * np.outer(w_A, M[:, k])
        w_C = np.einsum("abu,a,b->u", R, A[:, k], O[:, k])
        g -= pk * np.outer(w_C, T[:, k])
        w_B = np.einsum("auc,a,c->u", R, A[:, k], C[:, k])
        g[:, k] -= pk * w_B

    return g


class Form2MMFit:
    """Normalized PG on full Form-2 JPT residual; stochastic A, O, C."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        eta = ctx.params.md_step_O if ctx.params.md_step_O > 0.0 else 0.1
        n_inner = max(1, ctx.params.md_inner)
        T, pi = state.T, state.pi

        for n in range(ctx.N):
            O_n = state.O[n]
            P = ctx.jpts[n]

            # Warm-start: one mode-2 ALS step with Form-2 plugs (BCD-like)
            A_tmp = form2_A(O_n, T, pi)
            C_tmp = O_n @ T
            O_n = project_cols(als_update(ctx.P2[n], A_tmp, C_tmp), ctx)

            for _ in range(n_inner):
                g = grad_O_moment_loss(P, O_n, T, pi)
                g_norm = float(np.linalg.norm(g, "fro"))
                if g_norm < 1e-15:
                    break
                # Relative step: η scales a unit Frobenius direction
                O_n = project_cols(O_n - (eta / g_norm) * g, ctx)
                O_n = revive_cols(O_n, ctx.D, ctx.params.min_col_sum)

            state.O[n] = O_n
            state.A[n] = project_cols(form2_A(O_n, T, pi), ctx)
            state.C[n] = project_cols(
                mode3_C_target(ctx.P3[n], O_n, T, pi), ctx,
            )

        return state
