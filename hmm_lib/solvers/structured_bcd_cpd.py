"""
Structured BCD CPD — hard shared T with A = B G, C = B H structure.

    P^(n) ≈ [[A^(n), B^(n), C^(n)]]
    A^(n) = B^(n) G,   C^(n) = B^(n) H,   B^(n) = O^(n)
    G = diag(π) Tᵀ diag(Tπ)⁻¹,   H = T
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
    khatri_rao,
    proj_col_simplex,
    proj_col_stochastic,
    proj_simplex,
)
from hmm_lib.utils.cpd_ops import (
    DEFAULT_COUPLED_ALPHA,
    als_update,
    cpd_reconstruct_lambda,
)
from hmm_lib.utils.hmm_jpt import (
    reconstruct_jpt_from_OTpi,
)
from hmm_lib.utils.metrics import FitResult
from hmm_lib.utils.permutation import (
    align_T_to_O_consensus,
    align_channels_by_pi,
    align_channels_by_transition,
)


class Structured_BCD_CPD:
    """
    Hard-coupled structured BCD.

    Each outer iteration, per channel (fixed T, π):
      A ← proj(α·ALS + (1-α)·Form2)
      C ← proj(α·ALS + (1-α)·B T)
      B ← mode-2 block on (C ⊙ A)     [= emission O]
    Then joint T via stacked NNLS.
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
        alpha: float = DEFAULT_COUPLED_ALPHA,
        use_nnls_O: bool = False,
        perm_method: str = "brute",
        align_signal: str = "T",
    ):
        if perm_method not in {"brute", "hungarian"}:
            raise ValueError(f"perm_method must be 'brute' or 'hungarian', got {perm_method!r}")
        if align_signal not in {"T", "pi"}:
            raise ValueError(f"align_signal must be 'T' or 'pi', got {align_signal!r}")
        if init not in {"identity_perturbed", "random"}:
            raise ValueError(f"unknown init {init!r}")
        if lambda_T < 0:
            raise ValueError("lambda_T must be >= 0")
        if not 0.0 <= momentum_beta < 1.0:
            raise ValueError("momentum_beta must be in [0, 1)")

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
        self.momentum_beta = float(momentum_beta)
        self.alpha = float(alpha)
        self.use_nnls_O = bool(use_nnls_O)
        self.perm_method = perm_method
        self.align_signal = align_signal

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        t0 = time.time()
        N = len(jpts)
        D = jpts[0].shape[0]
        K = self.K
        alpha = self.alpha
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

        def revive(M: np.ndarray, n_rows: int) -> np.ndarray:
            if self.min_col_sum <= 0.0:
                return M
            bad = M.sum(axis=0) < self.min_col_sum
            if not bad.any():
                return M
            M = M.copy()
            M[:, bad] = 1.0 / n_rows
            return M

        # --- init ---
        if self.warm_start is not None:
            ws = self.warm_start
            T = proj_col_stochastic(ws.T.copy())
            O = [proj_col_stochastic(ws.O[n].copy()) for n in range(N)]
        elif self.init == "identity_perturbed":
            T = proj_col_stochastic(np.eye(K) + self.init_epsilon * rng.uniform(0, 1, (K, K)))
            O = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
        else:
            T = proj_col_stochastic(rng.uniform(0, 1, (K, K)))
            O = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
        pi = _stationary(T)

        T_momentum = T.copy()
        T_prev = T.copy()
        loss_history: List[float] = []
        jpt_recon_history: List[List[np.ndarray]] = []
        T_delta_history: List[float] = []
        O_delta_history: List[float] = []

        for it in tqdm(range(self.max_iter), desc='Structured_BCD'):
            O_prev = [O[n].copy() for n in range(N)]

            # ==============================================================
            # Block A / B / C  — structured per-channel update (B = O)
            # ==============================================================
            for n in range(N):
                B = O[n].copy()
                C = B @ T

                # --- A: ALS blended with Form2(B, T, π) ---
                A_als = als_update(P1[n], B, C)
                Tpi = T @ pi
                A_struct = B @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
                A = proj(alpha * A_als + (1.0 - alpha) * A_struct)

                # --- C: ALS blended with B @ T ---
                C_als = als_update(P3[n], A, B)
                C = proj(alpha * C_als + (1.0 - alpha) * (B @ T))

                # --- B: mode-2 block  min ||P2 - B (C ⊙ A)^T|| ---
                if self.use_nnls_O:
                    KR = khatri_rao(C, A)
                    B_new = B.copy()
                    for j in range(K):
                        residual = P2[n].copy()
                        for k in range(K):
                            if k != j:
                                residual -= np.outer(B_new[:, k], KR[:, k])
                        col = KR[:, j]
                        norm_k2 = max(float(col @ col), 1e-15)
                        b_ls = (residual @ col) / norm_k2
                        B_new[:, j] = proj_simplex(np.maximum(b_ls, 0.0))
                    B = B_new
                else:
                    B = als_update(P2[n], C, A)

                O[n] = revive(proj(B), D)

            # ==============================================================
            # Align O labellings across channels before the joint T update
            # ==============================================================
            T_per_channel = []
            for n in range(N):
                Tpi = T @ pi
                A_n = O[n] @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
                C_hat = als_update(P3[n], A_n, O[n])
                T_per_channel.append(proj_col_stochastic(np.linalg.pinv(O[n]) @ C_hat))

            factor_groups = [[O[n]] for n in range(N)]
            if self.align_signal == "T":
                _, factor_groups = align_channels_by_transition(
                    T_per_channel, factor_groups,
                    method=self.perm_method, reference_channel=0,
                )
            else:
                pis = [_stationary(T_n) for T_n in T_per_channel]
                _, factor_groups = align_channels_by_pi(
                    pis, factor_groups,
                    method=self.perm_method, reference_channel=0,
                )
            O = [factor_groups[n][0] for n in range(N)]

            # ==============================================================
            # Block T  — stacked column-wise NNLS
            # ==============================================================
            T_input = T_momentum if self.momentum_beta > 0 else T
            Cs = []
            for n in range(N):
                Tpi = T_input @ pi
                A_n = O[n] @ np.diag(pi) @ T_input.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
                Cs.append(als_update(P3[n], A_n, O[n]))
            O_stack = np.vstack(O)
            C_stack = np.vstack(Cs)

            T_new = np.zeros((K, K))
            for j in range(K):
                T_new[:, j], _ = nnls(O_stack, C_stack[:, j])
            if self.lambda_T > 0.0:
                w = self.lambda_T / (1.0 + self.lambda_T)
                T_new = (1.0 - w) * T_new + w * np.eye(K)
            T_new = revive(proj(T_new), K)

            if self.momentum_beta > 0:
                T_momentum = proj(T_new + self.momentum_beta * (T_new - T_prev))
            else:
                T_momentum = T_new

            T_delta = float(np.linalg.norm(T_new - T_prev, "fro"))
            O_delta = float(sum(np.linalg.norm(O[n] - O_prev[n], "fro") for n in range(N)))
            T_delta_history.append(T_delta)
            O_delta_history.append(O_delta)

            T = T_new
            pi = _stationary(T)

            total_loss = 0.0
            for n in range(N):
                Tpi = T @ pi
                A_n = O[n] @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
                P_hat = cpd_reconstruct_lambda(A_n, O[n], O[n] @ T, pi)
                total_loss += float(np.linalg.norm((jpts[n] - P_hat).ravel()))
            loss_history.append(total_loss)
            recon = [reconstruct_jpt_from_OTpi(O_n, T, pi) for O_n in O]
            jpt_recon_history.append(recon)

            rel_change = T_delta / max(np.linalg.norm(T_prev, "fro"), 1e-15)
            if self.verbose and (it % 50 == 0 or it < 3):
                print(
                    f"  iter {it:4d}: ||dT||={T_delta:.2e}, "
                    f"||dO||={O_delta:.2e}, loss={total_loss:.6e}"
                )
            if rel_change < self.tol:
                if self.verbose:
                    print(f"  Converged at iter {it}")
                break

            T_prev = T.copy()

        # --- final cross-channel sync ---
        T_per_channel = []
        for n in range(N):
            Tpi = T @ pi
            A_n = O[n] @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
            C_hat = als_update(P3[n], A_n, O[n])
            T_per_channel.append(proj_col_stochastic(np.linalg.pinv(O[n]) @ C_hat))
        factor_groups = [[O[n]] for n in range(N)]
        if self.align_signal == "T":
            _, factor_groups = align_channels_by_transition(
                T_per_channel, factor_groups,
                method=self.perm_method, reference_channel=0,
            )
        else:
            pis = [_stationary(T_n) for T_n in T_per_channel]
            _, factor_groups = align_channels_by_pi(
                pis, factor_groups,
                method=self.perm_method, reference_channel=0,
            )
        O = [factor_groups[n][0] for n in range(N)]
        T, O, pi = align_T_to_O_consensus(T, O, pi)

        return FitResult(
            T=T,
            O=[proj_col_stochastic(O[n]) for n in range(N)],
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
