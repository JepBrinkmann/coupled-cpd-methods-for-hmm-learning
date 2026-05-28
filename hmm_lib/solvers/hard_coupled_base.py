"""
hmm_lib.solvers.hard_coupled_base
---------------------------------
Shared block-coordinate descent loop for hard-constrained coupled CPD solvers.
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from hmm_lib.core.hmm import _stationary
from hmm_lib.core.jpt import unfold
from hmm_lib.utils.linalg import (
    als_update,
    build_A_from_OTpi,
    cpd_loss,
    proj_col_stochastic,
    proj_col_simplex,
)
from hmm_lib.utils.metrics import FitResult, O_list_delta_fro, param_delta_fro


def compute_C_stack(
    O: List[np.ndarray],
    P3: List[np.ndarray],
    T_prev: np.ndarray,
    pi: np.ndarray,
    N: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Mode-3 ALS targets and stacked emissions for the coupled T step.

    For each channel, ``C_n = als_update(P3[n], A_n, O_n)`` is the standard
    rank-K mode-3 factor (same Hadamard-Gram ALS as ``UncoupledCPD`` /
    ``CoupledCPD``).  Under the hard constraint ``C_n ≈ O_n T``, stacking
    gives ``O_stack T ≈ C_stack`` with ``O_stack = vstack(O_n)``.

    Returns (O_stack, C_stack) with shapes (N*D, K) and (N*D, K).
    """
    Cs = []
    for n in range(N):
        A_n = build_A_from_OTpi(O[n], T_prev, pi)
        Cs.append(als_update(P3[n], A_n, O[n]))
    return np.vstack(O), np.vstack(Cs)


def unscale_T_from_ls(T_raw: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Undo pi-scaling bias: pinv(O) C ≈ T diag(pi)."""
    return T_raw / np.where(pi > 1e-15, pi, 1.0)[None, :]


def project_col_stochastic(
    M: np.ndarray,
    *,
    simplex_proj: str,
) -> np.ndarray:
    if simplex_proj == "exact":
        return proj_col_simplex(M)
    M_pos = np.maximum(M, 0.0)
    col_sums = M_pos.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums > 1e-15, col_sums, 1.0)
    return M_pos / col_sums


class HardCoupledBCDBase:
    """
    Shared BCD outer loop.  Subclasses override ``_update_O_channel`` and/or
    ``_update_T_coupled``.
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
        if init not in {"identity_perturbed", "random"}:
            raise ValueError(
                f"unknown init {init!r}; use 'identity_perturbed' or 'random'"
            )
        if lambda_T < 0:
            raise ValueError("lambda_T must be >= 0")
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.simplex_proj = simplex_proj
        self.rng = rng or np.random.default_rng()
        self.verbose = verbose
        self.warm_start = warm_start
        self.init = init
        self.init_epsilon = float(init_epsilon)
        self.lambda_T = float(lambda_T)
        self.min_col_sum = float(min_col_sum)

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        t0 = time.time()
        N = len(jpts)
        D = jpts[0].shape[0]
        K = self.K

        P2 = [unfold(P, 1) for P in jpts]
        P3 = [unfold(P, 2) for P in jpts]

        if self.warm_start is not None:
            ws = self.warm_start
            T = proj_col_stochastic(ws.T.copy())
            O = [proj_col_stochastic(ws.O[n].copy()) for n in range(N)]
            pi = _stationary(T)
        else:
            rng = self.rng
            if self.init == "identity_perturbed":
                T = proj_col_stochastic(
                    np.eye(K) + self.init_epsilon * rng.uniform(0, 1, (K, K))
                )
            else:
                T = proj_col_stochastic(rng.uniform(0, 1, (K, K)))
            O = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
            pi = _stationary(T)

        loss_history: List[float] = []
        T_delta_history: List[float] = []
        O_delta_history: List[float] = []
        T_prev = T.copy()

        for it in range(self.max_iter):
            O_prev = [O[n].copy() for n in range(N)]

            for n in range(N):
                O[n] = self._revive_dead_columns(
                    self._update_O_channel(P2[n], O[n], T, pi, D),
                    D=D,
                )

            T = self._update_T_coupled(O, P3, T, pi, K, N)
            T = self._revive_dead_columns(T, D=K)
            pi = _stationary(T)

            T_delta = param_delta_fro(T, T_prev)
            O_delta = O_list_delta_fro(O, O_prev)
            T_delta_history.append(T_delta)
            O_delta_history.append(O_delta)

            total_loss = self._total_loss(jpts, O, T, pi, N)
            loss_history.append(total_loss)

            rel_change = T_delta / max(np.linalg.norm(T_prev, "fro"), 1e-15)

            if self.verbose and (it % 50 == 0 or it < 3):
                print(
                    f"  iter {it:4d}: ||dT||={T_delta:.6e}, "
                    f"||dO||={O_delta:.6e}, rel_dT={rel_change:.2e}, "
                    f"loss={total_loss:.6e}"
                )

            if rel_change < self.tol:
                if self.verbose:
                    print(f"  Converged at iter {it}")
                break

            T_prev = T.copy()

        return FitResult(
            T=T,
            O=[self._project(O[n]) for n in range(N)],
            pi=pi,
            loss_history=loss_history,
            T_delta_history=T_delta_history,
            O_delta_history=O_delta_history,
            n_iter=it + 1,
            converged=(it + 1 < self.max_iter),
            elapsed_s=time.time() - t0,
        )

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
        return self._project(als_update(P2_n, C_n, A_n))

    def _update_T_coupled(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T_prev: np.ndarray,
        pi: np.ndarray,
        K: int,
        N: int,
    ) -> np.ndarray:
        raise NotImplementedError

    def _project(self, M: np.ndarray) -> np.ndarray:
        return project_col_stochastic(M, simplex_proj=self.simplex_proj)

    def _revive_dead_columns(self, M: np.ndarray, *, D: int) -> np.ndarray:
        if self.min_col_sum <= 0.0:
            return M
        col_sums = M.sum(axis=0)
        bad = col_sums < self.min_col_sum
        if not bad.any():
            return M
        M = M.copy()
        M[:, bad] = 1.0 / D
        return M

    @staticmethod
    def _total_loss(
        jpts: List[np.ndarray],
        O: List[np.ndarray],
        T: np.ndarray,
        pi: np.ndarray,
        N: int,
    ) -> float:
        total = 0.0
        for n in range(N):
            A_n = build_A_from_OTpi(O[n], T, pi)
            total += cpd_loss(jpts[n], A_n, O[n], O[n] @ T)
        return total
