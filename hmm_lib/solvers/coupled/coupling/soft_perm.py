"""Soft-permutation coupling (experimental) — Boltzmann soft orbit of T-probes.

Soft assignments over the joint row/column permutation orbit ``P T Pᵀ``
(Boltzmann weights on Frobenius cost to ``T_prev``).  Temperature anneals
to ``τ_min`` and the shared ``T`` settles at a **fixed** soft/NNLS blend
(``w_soft ≥ 0.1``), not a fully hard permutation.  Factors always take
the MAP permutation.

For ``K ≤ 7`` enumerates ``K!``; larger ``K`` falls back to hard
``transition_alignment_Pi`` (same as stacked) plus NNLS.

Purely JPT / factor based — no sequence data.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
from scipy.optimize import nnls

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    apply_lambda_T,
    project_cols,
    record_channel_Pi,
    resolve_channel_weights,
    stack_OC,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.utils.matching.permutation import (
    apply_permutation,
    perm_to_matrix,
    transition_alignment_Pi,
)

_TAU0 = 0.15
_TAU_MIN = 0.01
_ENUM_K_MAX = 7


def _annealed_tau(it: int) -> float:
    return float(max(_TAU_MIN, _TAU0 * (0.94 ** max(it, 0))))


class SoftPermCoupling:
    """Boltzmann soft ``P T Pᵀ`` probe average + MAP factor perm + NNLS blend."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        K = ctx.K
        params = ctx.params
        T_ref = state.T_prev if state.T_prev is not None else state.T
        tau = _annealed_tau(state.iter)

        T_probes = [
            project_cols(np.linalg.pinv(state.O[n]) @ state.C[n], ctx)
            for n in range(ctx.N)
        ]

        soft_aligned = []
        if K <= _ENUM_K_MAX:
            for n, probe in enumerate(T_probes):
                costs = []
                aligned = []
                perms = []
                for perm in permutations(range(K)):
                    p = np.asarray(perm, dtype=int)
                    Ta = probe[np.ix_(p, p)]
                    costs.append(float(np.linalg.norm(T_ref - Ta, "fro")))
                    aligned.append(Ta)
                    perms.append(p)
                costs_a = np.asarray(costs, dtype=float)
                c = (costs_a - costs_a.min()) / max(tau, 1e-8)
                w = np.exp(-c)
                w /= max(float(w.sum()), 1e-300)
                T_soft_n = np.tensordot(w, np.stack(aligned, axis=0), axes=(0, 0))
                soft_aligned.append(project_cols(T_soft_n, ctx))
                Pi = perm_to_matrix(perms[int(np.argmax(w))])
                _, factors = apply_permutation(
                    Pi, probe, [state.A[n], state.O[n], state.C[n]],
                )
                state.A[n], state.O[n], state.C[n] = factors
                record_channel_Pi(state, n, Pi)
        else:
            for n, probe in enumerate(T_probes):
                Pi = transition_alignment_Pi(
                    T_ref, probe, method=params.perm_method,
                )
                T_n, factors = apply_permutation(
                    Pi, probe, [state.A[n], state.O[n], state.C[n]],
                )
                soft_aligned.append(T_n)
                state.A[n], state.O[n], state.C[n] = factors
                record_channel_Pi(state, n, Pi)

        T_avg = np.mean(soft_aligned, axis=0)
        rho = float(params.rho)
        if rho > 0.0:
            T_soft = project_cols(rho * T_ref + (1.0 - rho) * T_avg, ctx)
        else:
            T_soft = project_cols(T_avg, ctx)

        w = resolve_channel_weights(state, ctx)
        O_stack, C_stack = stack_OC(state.O, state.C, w)
        T_nnls = np.zeros((K, K))
        for j in range(K):
            sol, _ = nnls(O_stack, C_stack[:, j])
            T_nnls[:, j] = sol
        T_nnls = project_cols(T_nnls, ctx)

        w_soft = float(np.clip(tau / _TAU0, 0.1, 0.75))
        T = project_cols(w_soft * T_soft + (1.0 - w_soft) * T_nnls, ctx)
        T = apply_lambda_T(T, params.lambda_T, K)
        T = project_cols(T, ctx)

        state.T = T
        state.pi = _stationary(T)
        return state
