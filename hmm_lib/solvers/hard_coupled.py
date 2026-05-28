"""
hmm_lib.solvers.hard_coupled
-----------------------------
Hard-Constrained Block Coordinate Descent (pinv T update + optional λ_T shrinkage).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from hmm_lib.solvers.hard_coupled_base import (
    HardCoupledBCDBase,
    compute_C_stack,
    unscale_T_from_ls,
    project_col_stochastic,
)


class HardCoupledCPD(HardCoupledBCDBase):
    """
    Standard hard-coupled BCD: closed-form ``pinv(O) @ C`` for T, optional
    Tikhonov shrinkage toward ``I_K`` via ``lambda_T``.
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
        init: str = "random",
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
        T_raw = np.linalg.pinv(O_stack) @ C_stack
        T_unscaled = unscale_T_from_ls(T_raw, pi)

        if self.lambda_T > 0.0:
            w = self.lambda_T / (1.0 + self.lambda_T)
            T_unscaled = (1.0 - w) * T_unscaled + w * np.eye(K)

        return project_col_stochastic(T_unscaled, simplex_proj=self.simplex_proj)
