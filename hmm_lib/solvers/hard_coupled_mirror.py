"""
hmm_lib.solvers.hard_coupled_mirror
------------------------------------
Hard-coupled BCD with exponentiated-gradient (mirror descent) block updates.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from hmm_lib.utils.linalg import als_update, build_A_from_OTpi, khatri_rao
from hmm_lib.utils.mirror_descent import mirror_descent_simplex_columns
from hmm_lib.solvers.hard_coupled_base import (
    HardCoupledBCDBase,
    compute_C_stack,
    unscale_T_from_ls,
    project_col_stochastic,
)


class HardCoupledMirrorCPD(HardCoupledBCDBase):
    """
    Mirror-descent variant: both O and T block updates use exponentiated
    gradient steps on the column-simplex instead of ALS + Euclidean projection.

    Parameters
    ----------
    md_step_O : step size for emission mirror-descent inner loop
    md_step_T : step size for transition mirror-descent inner loop
    md_inner  : number of mirror-descent sub-steps per BCD outer iteration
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
        md_step_O: float = 0.5,
        md_step_T: float = 0.5,
        md_inner: int = 3,
    ):
        super().__init__(
            K=K, max_iter=max_iter, tol=tol, simplex_proj=simplex_proj,
            rng=rng, verbose=verbose, warm_start=warm_start,
            init=init, init_epsilon=init_epsilon,
            lambda_T=lambda_T, min_col_sum=min_col_sum,
        )
        self.md_step_O = float(md_step_O)
        self.md_step_T = float(md_step_T)
        self.md_inner = int(md_inner)

    def _update_O_channel(
        self,
        P2_n: np.ndarray,
        O_n: np.ndarray,
        T: np.ndarray,
        pi: np.ndarray,
        D: int,
    ) -> np.ndarray:
        A_n = build_A_from_OTpi(O_n, T, pi)
        C_n = O_n @ T
        KR = khatri_rao(C_n, A_n)                       # (D^2, K)
        residual = P2_n - O_n @ KR.T                    # (D, D^2)
        grad = -2.0 * (residual @ KR)                   # (D, K)
        O_md = mirror_descent_simplex_columns(
            O_n, grad, step_size=self.md_step_O, n_inner=self.md_inner,
        )
        # One ALS half-step toward the linearised optimum, then mirror polish.
        O_als = als_update(P2_n, C_n, A_n)
        O_mix = 0.5 * O_md + 0.5 * self._project(O_als)
        return self._project(O_mix)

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
        T_ls = unscale_T_from_ls(np.linalg.pinv(O_stack) @ C_stack, pi)

        if self.lambda_T > 0.0:
            w = self.lambda_T / (1.0 + self.lambda_T)
            T_ls = (1.0 - w) * T_ls + w * np.eye(K)

        residual = C_stack - O_stack @ T_prev               # (ND, K)
        grad = -2.0 * (O_stack.T @ residual)                # (K, K)
        T_md = mirror_descent_simplex_columns(
            T_prev, grad, step_size=self.md_step_T, n_inner=self.md_inner,
        )
        T_mix = 0.5 * T_md + 0.5 * project_col_stochastic(
            T_ls, simplex_proj=self.simplex_proj,
        )
        return project_col_stochastic(T_mix, simplex_proj=self.simplex_proj)
