"""
hmm_lib.solvers.hard_coupled_mirror
------------------------------------
Hard-coupled BCD with exponentiated-gradient (mirror descent) block updates.

The key difference from HardCoupledCPD: instead of ALS + Euclidean projection,
both O and T updates use multiplicative exponentiated gradient steps on the
column simplex.  This keeps iterates strictly positive throughout and avoids
the clipping artifacts that cause dead-column collapse.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from hmm_lib.utils.linalg import als_update, build_A_from_OTpi, khatri_rao
from hmm_lib.utils.mirror_descent import mirror_descent_simplex_columns
from hmm_lib.solvers.hard_coupled_base import (
    HardCoupledBCDBase,
    compute_C_stack,
    project_col_stochastic,
)


class HardCoupledMirrorCPD(HardCoupledBCDBase):
    """
    Mirror-descent hard-coupled BCD.

    O update: mix of ALS solution and exponentiated gradient step.
    T update: mix of pinv LS solution and exponentiated gradient step.

    The mixture helps balance fast convergence (LS) with guaranteed
    positivity and resistance to overshooting (mirror descent).

    Parameters
    ----------
    md_step_O : step size for O mirror-descent step
    md_step_T : step size for T mirror-descent step
    md_inner  : number of mirror sub-steps per BCD iteration
    ls_weight : weight given to the LS solution in the O/T mixture (0–1).
                1.0 = pure LS (same as HardCoupledCPD), 0.0 = pure mirror.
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
        md_step_O: float = 0.3,
        md_step_T: float = 0.3,
        md_inner: int = 3,
        ls_weight: float = 0.6,
    ):
        super().__init__(
            K=K, max_iter=max_iter, tol=tol, simplex_proj=simplex_proj,
            rng=rng, verbose=verbose, warm_start=warm_start,
            init=init, init_epsilon=init_epsilon,
            lambda_T=lambda_T, min_col_sum=min_col_sum,
            momentum_beta=momentum_beta, o_passes=o_passes,
        )
        self.md_step_O = float(md_step_O)
        self.md_step_T = float(md_step_T)
        self.md_inner = int(md_inner)
        self.ls_weight = float(np.clip(ls_weight, 0.0, 1.0))

    def _update_O_channel(
        self,
        P1_n: np.ndarray,
        P2_n: np.ndarray,
        P3_n: np.ndarray,
        O_n: np.ndarray,
        T: np.ndarray,
        pi: np.ndarray,
        D: int,
    ) -> np.ndarray:
        A_n = build_A_from_OTpi(O_n, T, pi)
        C_n = O_n @ T
        KR = khatri_rao(C_n, A_n)                         # (D², K)

        # Gradient of ||P2 - O KR^T||_F² w.r.t. O:  -2 (P2 - O KR^T) KR
        residual = P2_n - O_n @ KR.T                      # (D, D²)
        grad_O = -2.0 * (residual @ KR)                   # (D, K)

        # Mirror descent step
        O_md = mirror_descent_simplex_columns(
            O_n, grad_O,
            step_size=self.md_step_O,
            n_inner=self.md_inner,
        )

        # ALS step (LS solution)
        O_ls = self._project(als_update(P2_n, C_n, A_n))

        # Weighted mixture
        O_mix = self.ls_weight * O_ls + (1.0 - self.ls_weight) * O_md
        return self._project(O_mix)

    def _update_T_coupled(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T_cur: np.ndarray,
        pi: np.ndarray,
        K: int,
        N: int,
    ) -> np.ndarray:
        O_stack, C_stack = compute_C_stack(O, P3, T_cur, pi, N)

        # LS solution (no unscaling — C_stack ≈ O T directly)
        T_ls = np.linalg.pinv(O_stack) @ C_stack

        if self.lambda_T > 0.0:
            w = self.lambda_T / (1.0 + self.lambda_T)
            T_ls = (1.0 - w) * T_ls + w * np.eye(K)

        T_ls_proj = project_col_stochastic(T_ls, simplex_proj=self.simplex_proj)

        # Gradient of ||C - O T||_F² w.r.t. T: -2 O^T (C - O T)
        residual_T = C_stack - O_stack @ T_cur             # (N*D, K)
        grad_T = -2.0 * (O_stack.T @ residual_T)           # (K, K)

        T_md = mirror_descent_simplex_columns(
            T_cur, grad_T,
            step_size=self.md_step_T,
            n_inner=self.md_inner,
        )

        T_mix = self.ls_weight * T_ls_proj + (1.0 - self.ls_weight) * T_md
        return project_col_stochastic(T_mix, simplex_proj=self.simplex_proj)
