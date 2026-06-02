"""
hmm_lib.solvers.hard_coupled
-----------------------------
Hard-Constrained BCD: pinv T update + optional Tikhonov + Nesterov momentum.

Bug fixes vs original:
  - Removed erroneous unscale_T_from_ls call (C_stack already ≈ O T,
    no pi-scaling to undo when using Form-2 A).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from hmm_lib.solvers.hard_coupled_base import (
    CrossChannelTAlignmentMixin,
    HardCoupledBCDBase,
    _validate_alignment_options,
    compute_C_stack,
    project_col_stochastic,
)


class HardCoupledCPD(CrossChannelTAlignmentMixin, HardCoupledBCDBase):
    """
    Standard hard-coupled BCD.

    T update: closed-form pinv(O_stack) @ C_stack.
    C_stack already approximates O T under Form-2 ALS, so no pi-unscaling.
    Optional Tikhonov shrinkage toward I_K via lambda_T.
    Optional Nesterov momentum via momentum_beta.

    Cross-channel permutation sync (before each T block) uses per-channel
    transition estimates or their stationary distributions; see
    ``perm_method`` and ``align_signal``.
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
        momentum_beta: float = 0.0,
        o_passes: int = 2,
        perm_method: str = "brute",
        align_signal: str = "T",
    ):
        _validate_alignment_options(perm_method, align_signal)
        super().__init__(
            K=K, max_iter=max_iter, tol=tol, simplex_proj=simplex_proj,
            rng=rng, verbose=verbose, warm_start=warm_start,
            init=init, init_epsilon=init_epsilon,
            lambda_T=lambda_T, min_col_sum=min_col_sum,
            momentum_beta=momentum_beta, o_passes=o_passes,
            align_freq=max_iter + 1,
        )
        self.perm_method = perm_method
        self.align_signal = align_signal

    def _update_T_coupled(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T_cur: np.ndarray,
        pi: np.ndarray,
        K: int,
        N: int,
    ) -> np.ndarray:
        # C_stack ≈ O T  (no pi scaling; Form-2 ALS gives this directly)
        O_stack, C_stack = compute_C_stack(O, P3, T_cur, pi, N)

        # Solve O_stack T ≈ C_stack  =>  T ≈ pinv(O_stack) C_stack
        T_new = np.linalg.pinv(O_stack) @ C_stack   # (K, K)

        if self.lambda_T > 0.0:
            w = self.lambda_T / (1.0 + self.lambda_T)
            T_new = (1.0 - w) * T_new + w * np.eye(K)

        return project_col_stochastic(T_new, simplex_proj=self.simplex_proj)
