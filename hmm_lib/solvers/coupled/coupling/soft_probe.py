"""Soft-probe coupling — per-channel T probes averaged with ρ-momentum.

Mirrors the T block of :class:`hmm_lib.solvers.cpd.coupled.CoupledCPD`.
"""

from __future__ import annotations

import numpy as np

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    align_AOC_by_T_probes,
    project_cols,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverState


class SoftProbeCoupling:
    """Average per-channel T probes with ρ-momentum toward the previous T."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        T_probes = [
            project_cols(np.linalg.pinv(state.O[n]) @ state.C[n], ctx)
            for n in range(ctx.N)
        ]
        T_probes, state = align_AOC_by_T_probes(
            state, T_probes, method=ctx.params.perm_method
        )

        T_prev = state.T_prev if state.T_prev is not None else state.T
        T_avg = np.mean(T_probes, axis=0)
        rho = ctx.params.rho
        T = project_cols(rho * T_prev + (1.0 - rho) * T_avg, ctx)

        state.T = T
        state.pi = _stationary(T)
        return state
