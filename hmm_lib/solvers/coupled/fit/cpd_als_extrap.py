"""Fit 3 — CPDAlsExtrapFit: mild Bro-style extrapolated CP-ALS + Form-2 blend.

Caches the **previous projected ALS proposals** (not the blended state) and
applies a small extrapolation before the ``α``-blend::

    X_als ← project(ALS(...))
    X_ex  ← project(X_als + γ (X_als − X_als_prev))
    X ← α X_ex + (1-α) X_struct

Default ``γ = params.momentum_beta``.  Use ``γ ∈ [0.05, 0.2]``; large ``γ``
(e.g. 0.4) overshoots and collapses accuracy.

``make_named_solver("3*")`` defaults ``momentum_beta=0.1``; bare
``make_solver("cpd_als_extrap", …)`` leaves ``γ=0`` (extrap off).

Labelling caveat
----------------
Coupling may column-permute ``state.A/O/C`` and record ``state.channel_Pi``.
Tried fixes (permute the ALS cache, or zero γ after a non-identity perm)
both **regressed** mild ``C_total`` versus leaving the cache unmoved.
This block therefore clears ``channel_Pi`` and does not sync the cache.
Prefer small γ; cross-label Bro steps remain a known limitation.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from hmm_lib.solvers.coupled.coupling.protocol import project_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import als_update, form2_A


class CPDAlsExtrapFit:
    """Mild extrapolated ALS on A, O, C with soft Form-2 blend."""

    def __init__(self) -> None:
        self._A_als_prev: Optional[List[np.ndarray]] = None
        self._O_als_prev: Optional[List[np.ndarray]] = None
        self._C_als_prev: Optional[List[np.ndarray]] = None

    def _ensure_cache(self, state: SolverState) -> None:
        N = len(state.A)
        need = (
            self._A_als_prev is None
            or len(self._A_als_prev) != N
            or self._A_als_prev[0].shape != state.A[0].shape
        )
        if need:
            self._A_als_prev = [state.A[n].copy() for n in range(N)]
            self._O_als_prev = [state.O[n].copy() for n in range(N)]
            self._C_als_prev = [state.C[n].copy() for n in range(N)]

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        self._ensure_cache(state)
        # Drop coupling perm records; see module docstring (labelling caveat).
        state.channel_Pi = None
        assert (
            self._A_als_prev is not None
            and self._O_als_prev is not None
            and self._C_als_prev is not None
        )
        alpha = ctx.params.alpha
        # Clamp: overnight default momentum_beta=0 means “off”; smoke sets 0.1
        gamma = float(np.clip(ctx.params.momentum_beta, 0.0, 0.25))
        T, pi = state.T, state.pi

        for n in range(ctx.N):
            A_n, O_n, C_n = state.A[n], state.O[n], state.C[n]

            A_als = project_cols(als_update(ctx.P1[n], O_n, C_n), ctx)
            A_ex = project_cols(A_als + gamma * (A_als - self._A_als_prev[n]), ctx)
            A_n = project_cols(alpha * A_ex + (1.0 - alpha) * form2_A(O_n, T, pi), ctx)

            O_als = project_cols(als_update(ctx.P2[n], A_n, C_n), ctx)
            O_ex = project_cols(O_als + gamma * (O_als - self._O_als_prev[n]), ctx)
            O_n = O_ex

            C_als = project_cols(als_update(ctx.P3[n], A_n, O_n), ctx)
            C_ex = project_cols(C_als + gamma * (C_als - self._C_als_prev[n]), ctx)
            C_n = project_cols(alpha * C_ex + (1.0 - alpha) * (O_n @ T), ctx)

            self._A_als_prev[n] = A_als
            self._O_als_prev[n] = O_als
            self._C_als_prev[n] = C_als
            state.A[n], state.O[n], state.C[n] = A_n, O_n, C_n

        return state
