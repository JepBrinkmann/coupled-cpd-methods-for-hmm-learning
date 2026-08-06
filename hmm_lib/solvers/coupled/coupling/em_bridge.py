"""EM-bridge coupling — JPT triple soft counts → M-step for shared ``T``.

Experimental coupling (no primary taxonomy letter).  From current ``(O, T, π)`` build Form-2 factors and treat
each empirical JPT as a multinomial over triples.  Soft joint posteriors

    P(X_t = j, X_{t+1} = i | Y_{t-1:t+1})

are aggregated across channels into expected transition counts; the M-step
renormalises columns to a shared ``T``.

This is EM for the *local triple* complete-data model — **not** full-path
Baum–Welch.  Uses only ``ctx.jpts`` (no sequences).
"""

from __future__ import annotations

import numpy as np

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    align_AOC_by_T_probes_ctx,
    apply_lambda_T,
    project_cols,
    resolve_channel_weights,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import form2_A


def _xi_from_jpt(
    P: np.ndarray,
    O: np.ndarray,
    T: np.ndarray,
    pi: np.ndarray,
) -> np.ndarray:
    """
    Expected transition counts ξ[to, from] from one channel JPT.

    Uses Form-2 factors ``A, O, C=OT`` and posterior-normalised triple
    responsibilities (Z = CP reconstruction mass).
    """
    A = form2_A(O, T, pi)
    C = O @ T
    # Z[a,b,c] = Σ_k π_k A[a,k] O[b,k] C[c,k]
    Z = np.einsum("k,ak,bk,ck->abc", pi, A, O, C)
    W = P / np.maximum(Z, 1e-300)
    # S[i,j] = Σ_{abc} W[a,b,c] A[a,j] O[b,j] O[c,i]
    S = np.einsum("abc,aj,bj,ci->ij", W, A, O, O)
    # ξ[i,j] ∝ T[i,j] π_j S[i,j]
    return T * pi[np.newaxis, :] * S


class EMBridgeCoupling:
    """JPT soft-count M-step for shared ``T`` (local-triple EM)."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        K = ctx.K
        params = ctx.params
        T_cur = state.T
        pi = state.pi if state.pi is not None else _stationary(T_cur)

        T_probes = [
            project_cols(np.linalg.pinv(state.O[n]) @ state.C[n], ctx)
            for n in range(ctx.N)
        ]
        _, state = align_AOC_by_T_probes_ctx(state, T_probes, ctx)

        w = resolve_channel_weights(state, ctx)
        if w is None:
            w = np.ones(ctx.N, dtype=float)

        xi = np.zeros((K, K), dtype=float)
        for n in range(ctx.N):
            xi += w[n] * _xi_from_jpt(ctx.jpts[n], state.O[n], T_cur, pi)

        T = project_cols(xi, ctx)
        T = apply_lambda_T(T, params.lambda_T, K)
        T = project_cols(T, ctx)

        beta = params.momentum_beta
        if beta > 0.0 and state.T_prev is not None:
            T = project_cols(
                (1.0 - beta) * T + beta * state.T_prev, ctx,
            )

        state.T = T
        state.pi = _stationary(T)
        return state
