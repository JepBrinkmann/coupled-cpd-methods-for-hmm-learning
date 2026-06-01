"""
hmm_lib.solvers.hard_coupled_nnls
---------------------------------
Hard-coupled BCD with column-wise NNLS for the T update.

Bug fix vs original:
  - Removed erroneous per-column pi-unscaling of C_stack.
    C_stack from compute_C_stack already ≈ O T; dividing by pi
    was based on the wrong assumption that Form-1 A was used.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.optimize import nnls

from hmm_lib.solvers.hard_coupled_base import (
    HardCoupledBCDBase,
    compute_C_stack,
    project_col_stochastic,
)


class HardCoupledNNLS(HardCoupledBCDBase):
    """
    Hard-coupled BCD with NNLS T update.

    Each column of T is solved as:
        min_{t >= 0}  || O_stack t - c_j ||_2

    Non-negativity is enforced inside the solver, avoiding the clipping
    artifacts that can occur with pinv when O_stack is ill-conditioned.
    """

    def __init__(
        self,
        K: int,
        max_iter: int = 500,
        tol: float = 1e-15,
        simplex_proj: str = "abs",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        warm_start=None,
        init: str = "identity_perturbed",
        init_epsilon: float = 0.1,
        lambda_T: float = 0.0,
        min_col_sum: float = 1e-8,
        momentum_beta: float = 0.0,
        o_passes: int = 2,
    ):
        super().__init__(
            K=K, max_iter=max_iter, tol=tol, simplex_proj=simplex_proj,
            rng=rng, verbose=verbose, warm_start=warm_start,
            init=init, init_epsilon=init_epsilon,
            lambda_T=lambda_T, min_col_sum=min_col_sum,
            momentum_beta=momentum_beta, o_passes=o_passes,
        )

    def _update_T_coupled(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T_cur: np.ndarray,
        pi: np.ndarray,
        K: int,
        N: int,
    ) -> np.ndarray:
        # C_stack ≈ O T  (no unscaling needed)
        O_stack, C_stack = compute_C_stack(O, P3, T_cur, pi, N)

        T_nnls = np.zeros((K, K))
        for j in range(K):
            T_nnls[:, j], _ = nnls(O_stack, C_stack[:, j])

        if self.lambda_T > 0.0:
            w = self.lambda_T / (1.0 + self.lambda_T)
            T_nnls = (1.0 - w) * T_nnls + w * np.eye(K)

        return project_col_stochastic(T_nnls, simplex_proj=self.simplex_proj)