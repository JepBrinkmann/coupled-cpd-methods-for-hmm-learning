"""
Coupled CPD — soft shared-T coupling via α-blended ALS (paper method).

Reference: Brinkmann, Batselier, Hunyadi (2025).
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
from tqdm import tqdm

from hmm_lib.core.hmm import _stationary
from hmm_lib.core.jpt import unfold
from hmm_lib.utils.math import (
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


class CoupledCPD:
    """
    Soft-coupled CPD for multivariate HMM learning.

    Each outer iteration:
      1. Per channel: update A, B, C (ALS + α-blend toward HMM structure)
      2. Align channel permutations via per-channel T estimates
      3. Average those T estimates (with ρ momentum) into one shared T
    """

    def __init__(
        self,
        K: int,
        alpha: float = DEFAULT_COUPLED_ALPHA,
        rho: float = 0.85,
        max_iter: int = 2500,
        tol: float = 1e-15,
        perm_method: str = "brute",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        store_jpt_recon_history: bool = True,
    ):
        self.K = K
        self.alpha = alpha
        self.rho = rho
        self.max_iter = max_iter
        self.tol = tol
        self.perm_method = perm_method
        self.rng = rng or np.random.default_rng()
        self.verbose = verbose
        self.store_jpt_recon_history = bool(store_jpt_recon_history)

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        t0 = time.time()
        N = len(jpts)
        D = jpts[0].shape[0]
        K = self.K
        alpha = self.alpha
        rho = self.rho
        rng = self.rng

        # Mode unfoldings: P1 = mode-1, P2 = mode-2, P3 = mode-3
        P1 = [unfold(P, 0) for P in jpts]
        P2 = [unfold(P, 1) for P in jpts]
        P3 = [unfold(P, 2) for P in jpts]

        # --- init ---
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

        for it in tqdm(range(self.max_iter), desc='CoupledCPD'):
            B_prev = [B[n].copy() for n in range(N)]
            lams: List[np.ndarray] = []

            # ==============================================================
            # Block A / B / C  — per-channel factor updates
            # ==============================================================
            for n in range(N):
                # --- A: ALS blended with Form2(B, T, π) ---
                A_als = als_update(P1[n], B[n], C[n])
                norm_A = np.linalg.norm(A_als, axis=0)
                Tpi = T @ pi
                A_struct = B[n] @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
                A[n] = proj_col_stochastic(alpha * A_als + (1.0 - alpha) * A_struct)

                # --- B: plain ALS (B is the emission O^(n)) ---
                B_als = als_update(P2[n], A[n], C[n])
                norm_B = np.linalg.norm(B_als, axis=0)
                B[n] = proj_col_stochastic(B_als)

                # --- C: ALS blended with B @ T ---
                C_als = als_update(P3[n], A[n], B[n])
                norm_C = np.linalg.norm(C_als, axis=0)
                C[n] = proj_col_stochastic(
                    alpha * C_als + (1.0 - alpha) * (B[n] @ T)
                )

                lam = norm_A * norm_B * norm_C
                s = lam.sum()
                lams.append(lam / s if s > 1e-15 else np.ones_like(lam) / len(lam))

            # ==============================================================
            # Align channel state labellings (via per-channel T ≈ pinv(B) C)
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
            # Block T  — average per-channel estimates + ρ momentum
            # ==============================================================
            T_avg = np.mean(T_per_channel, axis=0)
            T = proj_col_stochastic(rho * T_prev + (1.0 - rho) * T_avg)
            pi = _stationary(T)

            # --- bookkeeping / convergence ---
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
