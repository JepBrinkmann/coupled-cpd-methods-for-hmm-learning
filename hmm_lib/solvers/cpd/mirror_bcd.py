"""
Mirror-descent block coordinate descent CPD — hard shared T;
O and T use mirror descent on the simplex.
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
from tqdm import tqdm

from hmm_lib.core.hmm import _stationary
from hmm_lib.core.jpt import unfold
from hmm_lib.utils.math import (
    khatri_rao,
    proj_col_simplex,
    proj_col_stochastic,
)
from hmm_lib.utils.cpd.ops import (
    als_update,
    cpd_reconstruct_lambda,
)
from hmm_lib.utils.jpt.hmm_jpt import (
    reconstruct_jpt_from_OTpi,
)
from hmm_lib.utils.metrics import FitResult
from hmm_lib.utils.math.mirror_descent import mirror_descent_simplex_columns
from hmm_lib.utils.matching.permutation import align_T_to_O_consensus, align_channels_by_C


class Mirror_BCD_CPD:
    """
    Hard shared-T BCD where each block mixes a least-squares proposal with
    an exponentiated-gradient (mirror descent) step on the simplex.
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
        align_freq: int = 5,
        align_method: str = "T_column",
        md_step_O: float = 0.3,
        md_step_T: float = 0.3,
        md_inner: int = 3,
        ls_weight: float = 0.6,
        store_jpt_recon_history: bool = True,
    ):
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
        self.store_jpt_recon_history = bool(store_jpt_recon_history)
        self.warm_start = warm_start
        self.init = init
        self.init_epsilon = float(init_epsilon)
        self.lambda_T = float(lambda_T)
        self.min_col_sum = float(min_col_sum)
        self.momentum_beta = float(momentum_beta)
        self.o_passes = int(o_passes)
        self.align_freq = max(1, int(align_freq))
        self.align_method = align_method
        self.md_step_O = float(md_step_O)
        self.md_step_T = float(md_step_T)
        self.md_inner = int(md_inner)
        self.ls_weight = float(np.clip(ls_weight, 0.0, 1.0))

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        t0 = time.time()
        N = len(jpts)
        D = jpts[0].shape[0]
        K = self.K
        rng = self.rng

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

        for it in tqdm(range(self.max_iter), desc='Mirror_BCD'):
            O_prev = [O[n].copy() for n in range(N)]

            # ==============================================================
            # Block O  — mix ALS least-squares with mirror descent
            # ==============================================================
            for _ in range(self.o_passes):
                for n in range(N):
                    Tpi = T @ pi
                    A_n = O[n] @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
                    C_n = O[n] @ T
                    KR = khatri_rao(A_n, C_n)

                    # gradient of ||P2 - O KR^T||² w.r.t. O
                    residual = P2[n] - O[n] @ KR.T
                    grad_O = -2.0 * (residual @ KR)

                    O_md = mirror_descent_simplex_columns(
                        O[n], grad_O,
                        step_size=self.md_step_O,
                        n_inner=self.md_inner,
                    )
                    O_ls = proj(als_update(P2[n], A_n, C_n))
                    O[n] = revive(
                        proj(self.ls_weight * O_ls + (1.0 - self.ls_weight) * O_md),
                        D,
                    )

            # ==============================================================
            # Block T  — mix stacked pinv with mirror descent
            # ==============================================================
            T_input = T_momentum if self.momentum_beta > 0 else T
            Cs = []
            for n in range(N):
                Tpi = T_input @ pi
                A_n = O[n] @ np.diag(pi) @ T_input.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
                Cs.append(als_update(P3[n], A_n, O[n]))
            O_stack = np.vstack(O)
            C_stack = np.vstack(Cs)

            # least-squares proposal
            T_ls = np.linalg.pinv(O_stack) @ C_stack
            if self.lambda_T > 0.0:
                w = self.lambda_T / (1.0 + self.lambda_T)
                T_ls = (1.0 - w) * T_ls + w * np.eye(K)
            T_ls = proj(T_ls)

            # mirror-descent proposal
            residual_T = C_stack - O_stack @ T_input
            grad_T = -2.0 * (O_stack.T @ residual_T)
            T_md = mirror_descent_simplex_columns(
                T_input, grad_T,
                step_size=self.md_step_T,
                n_inner=self.md_inner,
            )
            T_new = revive(
                proj(self.ls_weight * T_ls + (1.0 - self.ls_weight) * T_md),
                K,
            )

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

            if (it + 1) % self.align_freq == 0:
                O = align_channels_by_C(
                    O, P3, T, pi, method=self.align_method, reference_channel=0,
                )

            total_loss = 0.0
            for n in range(N):
                Tpi = T @ pi
                A_n = O[n] @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
                P_hat = cpd_reconstruct_lambda(A_n, O[n], O[n] @ T, pi)
                total_loss += float(np.linalg.norm((jpts[n] - P_hat).ravel()))
            loss_history.append(total_loss)
            recon = [reconstruct_jpt_from_OTpi(O_n, T, pi) for O_n in O]
            if self.store_jpt_recon_history:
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

        O = align_channels_by_C(
            O, P3, T, pi, method=self.align_method, reference_channel=0,
        )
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
