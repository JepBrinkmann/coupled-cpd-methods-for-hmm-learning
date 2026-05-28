"""
hmm_lib.solvers.hard_coupled_nnls
---------------------------------
Hard-coupled BCD with column-wise NNLS for the shared T update.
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
    Same BCD structure as ``HardCoupledCPD``, but each column of T is updated
    by non-negative least squares:

        min_{T[:,j] >= 0}  || O_stack @ T[:,j] - C_stack[:,j] ||_2

    followed by column normalisation to the simplex.  Non-negativity is enforced
    inside the solve rather than by clipping after a pinv step, which avoids
    dead-state collapse when ``O_stack`` is ill-conditioned.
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
    ):
        super().__init__(
            K=K, max_iter=max_iter, tol=tol, simplex_proj=simplex_proj,
            rng=rng, verbose=verbose, warm_start=warm_start,
            init=init, init_epsilon=init_epsilon,
            lambda_T=lambda_T, min_col_sum=min_col_sum,
        )

    def _update_T_coupled(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T_prev: np.ndarray,
        pi: np.ndarray,
        K: int,
        N: int,
    ) -> np.ndarray:
        O_stack, C_stack = compute_C_stack(O, P3, T_prev, pi, N)
        C_unscaled = C_stack / np.where(pi > 1e-15, pi, 1.0)[None, :]

        T_nnls = np.zeros((K, K))
        for j in range(K):
            T_nnls[:, j], _ = nnls(O_stack, C_unscaled[:, j])

        if self.lambda_T > 0.0:
            w = self.lambda_T / (1.0 + self.lambda_T)
            T_nnls = (1.0 - w) * T_nnls + w * np.eye(K)

        return project_col_stochastic(T_nnls, simplex_proj=self.simplex_proj)
