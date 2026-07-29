"""
Coupled alternating least squares with nonnegative least-squares T —
CoupledCPD factor loop, but joint nonnegative least squares for T.
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
from tqdm import tqdm
from scipy.optimize import nnls

from hmm_lib.core.hmm import _stationary
from hmm_lib.core.jpt import unfold
from hmm_lib.utils.math import (
    proj_col_simplex,
    proj_col_stochastic,
)
from hmm_lib.utils.cpd.ops import (
    DEFAULT_COUPLED_ALPHA,
    als_update,
)
from hmm_lib.utils.jpt.hmm_jpt import (
    reconstruct_jpt_from_OTpi,
)
from hmm_lib.utils.metrics import FitResult
from hmm_lib.utils.matching.permutation import align_channels_by_transition


class Coupled_ALS_NNLS_CPD:
    """
    Soft A/B/C updates as in CoupledCPD, then one joint NNLS solve for T
    across all channels (instead of averaging per-channel pinv(B) C).
    """

    def __init__(
        self,
        K: int,
        alpha: float = DEFAULT_COUPLED_ALPHA,
        rho: float = 0.0,
        max_iter: int = 2500,
        tol: float = 1e-15,
        simplex_proj: str = "abs",
        perm_method: str = "brute",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        warm_start=None,
        lambda_T: float = 0.0,
        store_jpt_recon_history: bool = True,
    ):
        if lambda_T < 0:
            raise ValueError("lambda_T must be >= 0")

        self.K = K
        self.alpha = alpha
        self.rho = rho
        self.max_iter = max_iter
        self.tol = tol
        self.simplex_proj = simplex_proj
        self.perm_method = perm_method
        self.rng = rng or np.random.default_rng()
        self.verbose = verbose
        self.store_jpt_recon_history = bool(store_jpt_recon_history)
        self.warm_start = warm_start
        self.lambda_T = float(lambda_T)

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        t0 = time.time()
        N = len(jpts)
        D = jpts[0].shape[0]
        K = self.K
        alpha = self.alpha
        rho = self.rho
        rng = self.rng

        P1 = [unfold(P, 0) for P in jpts]
        P2 = [unfold(P, 1) for P in jpts]
        P3 = [unfold(P, 2) for P in jpts]

        def proj(M: np.ndarray) -> np.ndarray:
            if self.simplex_proj == "exact":
                return proj_col_simplex(M)
            M_pos = np.maximum(M, 0.0)
            s = M_pos.sum(axis=0, keepdims=True)
            return M_pos / np.where(s > 1e-15, s, 1.0)

        # --- init ---
        if self.warm_start is not None:
            ws = self.warm_start
            T = proj_col_stochastic(ws.T.copy())
            B = [proj_col_stochastic(ws.O[n].copy()) for n in range(N)]
            pi = _stationary(T)
            C = [proj_col_stochastic(B[n] @ T) for n in range(N)]
            Tpi = T @ pi
            inv_tpi = np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
            A = [
                proj_col_stochastic(B[n] @ np.diag(pi) @ T.T @ inv_tpi)
                for n in range(N)
            ]
        else:
            A = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
            B = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
            C = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
            T = proj_col_stochastic(rng.uniform(0, 1, (K, K)))
            pi = _stationary(T)

        loss_history: List[float] = []
        jpt_recon_history: List[List[np.ndarray]] = []
        T_delta_history: List[float] = []
        O_delta_history: List[float] = []
        T_prev = T.copy()

        for it in tqdm(range(self.max_iter), desc='Coupled_ALS_NNLS'):
            B_prev = [B[n].copy() for n in range(N)]
            lams: List[np.ndarray] = []

            # ==============================================================
            # Block A / B / C  — same soft updates as CoupledCPD
            # ==============================================================
            for n in range(N):
                # --- A ---
                A_als = als_update(P1[n], B[n], C[n])
                norm_A = np.linalg.norm(A_als, axis=0)
                Tpi = T @ pi
                A_struct = B[n] @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
                A[n] = proj_col_stochastic(alpha * A_als + (1.0 - alpha) * A_struct)

                # --- B (emission) ---
                B_als = als_update(P2[n], A[n], C[n])
                norm_B = np.linalg.norm(B_als, axis=0)
                B[n] = proj_col_stochastic(B_als)

                # --- C ---
                C_als = als_update(P3[n], A[n], B[n])
                norm_C = np.linalg.norm(C_als, axis=0)
                C[n] = proj_col_stochastic(
                    alpha * C_als + (1.0 - alpha) * (B[n] @ T)
                )

                lam = norm_A * norm_B * norm_C
                s = lam.sum()
                lams.append(lam / s if s > 1e-15 else np.ones_like(lam) / len(lam))

            # ==============================================================
            # Align channel state labellings
            # ==============================================================
            T_per_channel = [
                proj_col_stochastic(np.linalg.pinv(B[n]) @ C[n])
                for n in range(N)
            ]
            factor_groups = [[A[n], B[n], C[n]] for n in range(N)]
            T_per_channel, factor_groups = align_channels_by_transition(
                T_per_channel,
                factor_groups,
                method=self.perm_method,
                reference_channel=0,
                channel_weights=lams,
            )
            for n in range(N):
                A[n], B[n], C[n] = factor_groups[n]

            # ==============================================================
            # Block T  — stacked NNLS on (B, C), optional ρ momentum
            # ==============================================================
            B_stack = np.vstack(B)
            C_stack = np.vstack(C)
            T_block = np.zeros((K, K))
            for j in range(K):
                T_block[:, j], _ = nnls(B_stack, C_stack[:, j])
            if self.lambda_T > 0.0:
                w = self.lambda_T / (1.0 + self.lambda_T)
                T_block = (1.0 - w) * T_block + w * np.eye(K)
            T_block = proj(T_block)

            T = proj_col_stochastic(rho * T_prev + (1.0 - rho) * T_block)
            pi = _stationary(T)

            T_delta = float(np.linalg.norm(T - T_prev, "fro"))
            O_delta = float(sum(
                np.linalg.norm(B[n] - B_prev[n], "fro") for n in range(N)
            ))
            T_delta_history.append(T_delta)
            O_delta_history.append(O_delta)
            rel_change = T_delta / max(np.linalg.norm(T_prev, "fro"), 1e-15)

            total_loss = 0.0
            recon: List[np.ndarray] = []
            for n in range(N):
                O_n = proj_col_stochastic(B[n])
                T_n = proj_col_stochastic(np.linalg.pinv(B[n]) @ C[n])
                pi_n = _stationary(T_n)
                P_hat = reconstruct_jpt_from_OTpi(O_n, T_n, pi_n)
                recon.append(P_hat)
                total_loss += float(np.linalg.norm((jpts[n] - P_hat).ravel()))
            loss_history.append(total_loss)
            if self.store_jpt_recon_history:
                jpt_recon_history.append(recon)

            if self.verbose and (it % 100 == 0 or it < 5):
                print(
                    f"  iter {it:4d}: ||dT||={T_delta:.6e}, "
                    f"||dO||={O_delta:.6e}, rel_dT={rel_change:.2e}"
                )
            if rel_change < self.tol:
                if self.verbose:
                    print(f"  Converged at iter {it}")
                break

            T_prev = T.copy()

        return FitResult(
            T=T,
            O=[proj_col_stochastic(B[n]) for n in range(N)],
            pi=pi,
            loss_history=loss_history,
            jpt_recon_history=jpt_recon_history,
            jpt_recon_history_cpd=jpt_recon_history,
            T_delta_history=T_delta_history,
            O_delta_history=O_delta_history,
            n_iter=it + 1,
            converged=(it + 1 < self.max_iter),
            elapsed_s=time.time() - t0,
        )
