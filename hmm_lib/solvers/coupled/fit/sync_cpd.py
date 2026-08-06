"""Fit — SyncCPDFit: CPD-ALS (Form-2 blend) with pairwise sync update on O.

Experimental.  Same A/C path as :class:`CPDAlsFit`, but O is a convex
blend of the mode-2 ALS proposal and a product-emission proposal from
same-time cross-channel pair matrices
``M^(n,n') = O^(n) diag(π) (O^(n'))ᵀ``.

Requires ``ctx.cross_pairs`` (pass ``cross_pairs=…`` to ``JPTSolver.fit``).

Partner emissions are read from ``state.O`` as-is; the coupling block aligns
labelling after each fit step (same contract as stacked ``C ≈ OT``).
Sync runs **only when the previous coupling step permuted zero channels**
(``state.last_n_perm == 0``).  Default ``sync_alpha=0.95``.
"""

from __future__ import annotations

import numpy as np

from hmm_lib.solvers.coupled.coupling.protocol import project_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import als_update, form2_A


def _O_from_pair(
    M: np.ndarray,
    O_partner: np.ndarray,
    pi: np.ndarray,
) -> np.ndarray:
    """
    Solve ``M ≈ O diag(π) O_partnerᵀ`` for ``O`` (least squares).

        O = M (diag(π) O_partnerᵀ)⁺

    Assumes ``O_partner`` columns use the same state labelling as ``O``
    (maintained by the coupling block between outer iterations).
    """
    rhs = pi[:, np.newaxis] * O_partner.T  # (K, D)
    return M @ np.linalg.pinv(rhs)


def _effective_sync_alpha(state: SolverState, ctx: SolverContext) -> float:
    """Sync only after a coupling step with zero channel permutations."""
    sa = float(np.clip(ctx.params.sync_alpha, 0.0, 1.0))
    if state.last_n_perm is None or state.last_n_perm != 0:
        return 0.0
    return sa


class SyncCPDFit:
    """
    Per-channel ALS with Form-2 blend on A/C, sync blend on O.

    ``cross_pairs`` on ``SolverContext`` is **required** (not optional).
    """

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        pairs = ctx.cross_pairs
        if pairs is None:
            raise ValueError(
                "sync_cpd requires cross_pairs on SolverContext; pass "
                "cross_pairs=… to JPTSolver.fit(...)"
            )
        if ctx.N < 2:
            raise ValueError("sync_cpd requires at least 2 channels")

        alpha = ctx.params.alpha
        sync_alpha = _effective_sync_alpha(state, ctx)
        state.last_sync_applied = sync_alpha > 0.0
        T, pi = state.T, state.pi

        for n in range(ctx.N):
            A_n, O_n, C_n = state.A[n], state.O[n], state.C[n]

            A_als = als_update(ctx.P1[n], O_n, C_n)
            A_n = project_cols(alpha * A_als + (1.0 - alpha) * form2_A(O_n, T, pi), ctx)

            O_als = als_update(ctx.P2[n], A_n, C_n)
            O_als = project_cols(O_als, ctx)

            if sync_alpha > 0.0:
                acc = np.zeros_like(O_als)
                for n_prime in range(ctx.N):
                    if n_prime == n:
                        continue
                    acc += _O_from_pair(pairs[n, n_prime], state.O[n_prime], pi)
                O_sync = project_cols(acc / (ctx.N - 1), ctx)
                O_n = project_cols(sync_alpha * O_als + (1.0 - sync_alpha) * O_sync, ctx)
            else:
                O_n = O_als

            C_als = als_update(ctx.P3[n], A_n, O_n)
            C_n = project_cols(alpha * C_als + (1.0 - alpha) * (O_n @ T), ctx)

            state.A[n], state.O[n], state.C[n] = A_n, O_n, C_n

        return state
