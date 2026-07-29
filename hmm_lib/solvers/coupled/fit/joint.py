"""Fit 5 — JointFit: soft CP-ALS with dualized Form-2 / OT memory.

Empirical lesson: pure ADMM / proximal ALS without an ``α``-blend stalls.
This block keeps the **interleaved soft blend** that makes ``cpd_als``
converge, but the structural target is dual-shifted::

    A ← α·ALS + (1-α)·(Form2 − U_A)
    C ← α·ALS + (1-α)·(OT − U_C)
    U_A ← U_A + β (A − Form2)
    U_C ← U_C + β (C − OT)

``β = params.lambda_A`` (dual step; default ``0.05``).  Duals are the
joint / memory part; factors stay column-stochastic via ``project_cols``.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from hmm_lib.solvers.coupled.coupling.protocol import project_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import als_update, form2_A


class JointFit:
    """Soft ALS + dualized Form-2 targets (ADMM-lite with α-blend)."""

    def __init__(self) -> None:
        self._U_A: Optional[List[np.ndarray]] = None
        self._U_C: Optional[List[np.ndarray]] = None

    def _ensure_duals(self, state: SolverState) -> None:
        N = len(state.A)
        need = (
            self._U_A is None
            or len(self._U_A) != N
            or self._U_A[0].shape != state.A[0].shape
        )
        if need:
            self._U_A = [np.zeros_like(state.A[n]) for n in range(N)]
            self._U_C = [np.zeros_like(state.C[n]) for n in range(N)]

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        self._ensure_duals(state)
        assert self._U_A is not None and self._U_C is not None
        alpha = ctx.params.alpha
        beta = max(float(ctx.params.lambda_A), 0.0)
        T, pi = state.T, state.pi

        for n in range(ctx.N):
            A_n, O_n, C_n = state.A[n], state.O[n], state.C[n]
            U_A, U_C = self._U_A[n], self._U_C[n]

            A_struct = form2_A(O_n, T, pi)
            A_als = als_update(ctx.P1[n], O_n, C_n)
            A_n = project_cols(
                alpha * A_als + (1.0 - alpha) * (A_struct - U_A), ctx,
            )

            O_n = project_cols(als_update(ctx.P2[n], A_n, C_n), ctx)

            C_struct = O_n @ T
            C_als = als_update(ctx.P3[n], A_n, O_n)
            C_n = project_cols(
                alpha * C_als + (1.0 - alpha) * (C_struct - U_C), ctx,
            )

            # Dual ascent (projected residual keeps duals from exploding)
            A_struct = form2_A(O_n, T, pi)
            C_struct = O_n @ T
            if beta > 0.0:
                U_A = U_A + beta * (A_n - A_struct)
                U_C = U_C + beta * (C_n - C_struct)
                # Keep dual columns mean-zero-ish / bounded
                U_A = U_A - U_A.mean(axis=0, keepdims=True)
                U_C = U_C - U_C.mean(axis=0, keepdims=True)
                U_A = np.clip(U_A, -1.0, 1.0)
                U_C = np.clip(U_C, -1.0, 1.0)

            state.A[n], state.O[n], state.C[n] = A_n, O_n, C_n
            self._U_A[n], self._U_C[n] = U_A, U_C

        return state
