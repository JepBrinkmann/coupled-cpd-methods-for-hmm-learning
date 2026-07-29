"""Initial SolverState for coupled JPT solvers."""

from __future__ import annotations

from typing import Optional

import numpy as np

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.cpd.cpd import form2_A
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.utils.math import proj_col_stochastic


def build_initial_state(
    ctx: SolverContext,
    *,
    warm_start=None,
    init: str = "random",
    init_epsilon: float = 0.1,
) -> SolverState:
    """
    Cold / warm / identity-perturbed start.

    Always populates A, O, C (Form-2 consistent when possible).
    """
    K, N, D = ctx.K, ctx.N, ctx.D
    rng = ctx.rng

    if warm_start is not None:
        T = proj_col_stochastic(warm_start.T.copy())
        O = [proj_col_stochastic(warm_start.O[n].copy()) for n in range(N)]
        pi = _stationary(T)
        A = [proj_col_stochastic(form2_A(O[n], T, pi)) for n in range(N)]
        C = [proj_col_stochastic(O[n] @ T) for n in range(N)]
    elif init == "identity_perturbed":
        T = proj_col_stochastic(
            np.eye(K) + init_epsilon * rng.uniform(0, 1, (K, K))
        )
        O = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
        pi = _stationary(T)
        A = [proj_col_stochastic(form2_A(O[n], T, pi)) for n in range(N)]
        C = [proj_col_stochastic(O[n] @ T) for n in range(N)]
    else:
        A = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
        O = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
        C = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
        T = proj_col_stochastic(rng.uniform(0, 1, (K, K)))
        pi = _stationary(T)

    return SolverState(A=A, O=O, C=C, T=T, pi=pi, iter=0, T_prev=T.copy())
