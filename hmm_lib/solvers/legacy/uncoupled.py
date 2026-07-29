"""
Uncoupled CPD — independent CP-ALS per channel, then reconcile T / O.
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
    als_update,
    cpd_reconstruct_lambda,
)
from hmm_lib.utils.jpt.hmm_jpt import (
    cpd_factors_to_hmm,
    reconstruct_jpt_from_OTpi,
)
from hmm_lib.utils.metrics import FitResult
from hmm_lib.utils.matching.permutation import reconcile_uncoupled_channels


class UncoupledCPD:
    """
    Fit each channel independently with CP-ALS on P ≈ [[λ; A, B, C]],
    recover (T, O) per channel, then align and average across channels.
    """

    def __init__(
        self,
        K: int,
        max_iter: int = 500,
        tol: float = 1e-15,
        perm_method: str = "brute",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        store_jpt_recon_history: bool = True,
    ):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.perm_method = perm_method
        self.rng = rng or np.random.default_rng()
        self.verbose = verbose
        self.store_jpt_recon_history = bool(store_jpt_recon_history)

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        t0 = time.time()
        N = len(jpts)
        K = self.K

        Ts: List[np.ndarray] = []
        Os: List[np.ndarray] = []
        loss_histories: List[List[float]] = []
        B_delta_histories: List[List[float]] = []
        lam_delta_histories: List[List[float]] = []
        # Per channel: (A_hist, B_hist, C_hist, lam_hist)
        factor_histories = []

        # ------------------------------------------------------------------
        # Per-channel independent CP-ALS
        # ------------------------------------------------------------------
        for n, P in enumerate(jpts):
            ch_rng = np.random.default_rng(int(self.rng.integers(0, 2**63)))
            I, J, L = P.shape

            # --- init factors ---
            A = proj_col_stochastic(ch_rng.uniform(0.0, 1.0, (I, K)))
            B = proj_col_stochastic(ch_rng.uniform(0.0, 1.0, (J, K)))
            C = proj_col_stochastic(ch_rng.uniform(0.0, 1.0, (L, K)))
            lam = np.ones(K) / K

            P1 = unfold(P, 0)
            P2 = unfold(P, 1)
            P3 = unfold(P, 2)
            norm_P = np.linalg.norm(P)
            prev_fit: Optional[float] = None

            losses: List[float] = []
            A_hist: List[np.ndarray] = []
            B_hist: List[np.ndarray] = []
            C_hist: List[np.ndarray] = []
            lam_hist: List[np.ndarray] = []
            B_deltas: List[float] = []
            lam_deltas: List[float] = []
            B_prev = B.copy()
            lam_prev = lam.copy()

            for it in tqdm(range(self.max_iter), desc=f"UncoupledCPD ch{n}"):
                # --- Block A: mode-1 ALS ---
                A = als_update(P1, B, C)
                norm_A = np.linalg.norm(A, axis=0)
                A = proj_col_stochastic(A)

                # --- Block B: mode-2 ALS (emission O) ---
                B = als_update(P2, A, C)
                norm_B = np.linalg.norm(B, axis=0)
                B = proj_col_stochastic(B)

                # --- Block C: mode-3 ALS ---
                C = als_update(P3, A, B)
                norm_C = np.linalg.norm(C, axis=0)
                C = proj_col_stochastic(C)

                # --- λ scaling (product of column norms) ---
                lam = norm_A * norm_B * norm_C
                s = lam.sum()
                lam = lam / s if s > 1e-15 else np.ones_like(lam) / len(lam)

                residual = np.linalg.norm(P - cpd_reconstruct_lambda(A, B, C, lam))
                losses.append(float(residual))
                A_hist.append(A.copy())
                B_hist.append(B.copy())
                C_hist.append(C.copy())
                lam_hist.append(lam.copy())
                B_deltas.append(float(np.linalg.norm(B - B_prev, "fro")))
                lam_deltas.append(float(np.linalg.norm(lam - lam_prev)))

                if norm_P > 1e-15:
                    fit = 1.0 - residual / norm_P
                    if prev_fit is not None and abs(fit - prev_fit) < self.tol:
                        if self.verbose:
                            print(f"    ch {n}: converged at iter {it + 1}, fit={fit:.6f}")
                        break
                    prev_fit = fit

                B_prev = B.copy()
                lam_prev = lam.copy()

            # Recover HMM params from this channel's factors
            T_n, O_n, _ = cpd_factors_to_hmm(lam, B, C)
            Ts.append(T_n)
            Os.append(O_n)
            loss_histories.append(losses)
            B_delta_histories.append(B_deltas)
            lam_delta_histories.append(lam_deltas)
            factor_histories.append((A_hist, B_hist, C_hist, lam_hist))

            if self.verbose:
                print(
                    f"  Channel {n}: {len(losses)} iters, "
                    f"final ||P-[[λ;A,B,C]]||={losses[-1]:.6e}"
                )

        # ------------------------------------------------------------------
        # Align permutations across channels and form a single (T, O, π)
        # ------------------------------------------------------------------
        T_final, O_final, pi_final = reconcile_uncoupled_channels(
            Ts, Os, method=self.perm_method, reference_channel=0,
        )

        # ------------------------------------------------------------------
        # Pad per-channel histories to a common length for FitResult
        # ------------------------------------------------------------------
        max_len = max(len(h) for h in loss_histories)
        padded_B = np.full((N, max_len), np.nan)
        padded_lam = np.full((N, max_len), np.nan)
        padded_loss = np.empty((N, max_len))
        padded_factors = []

        for ch in range(N):
            padded_B[ch, :len(B_delta_histories[ch])] = B_delta_histories[ch]
            padded_lam[ch, :len(lam_delta_histories[ch])] = lam_delta_histories[ch]
            L = loss_histories[ch]
            padded_loss[ch, :len(L)] = L
            padded_loss[ch, len(L):] = L[-1] if L else 0.0

            A_hist, B_hist, C_hist, lam_hist = factor_histories[ch]
            if not A_hist:
                padded_factors.append(([], [], [], []))
                continue
            last = (A_hist[-1], B_hist[-1], C_hist[-1], lam_hist[-1])
            pad = max_len - len(A_hist)
            padded_factors.append((
                A_hist + [last[0]] * pad,
                B_hist + [last[1]] * pad,
                C_hist + [last[2]] * pad,
                lam_hist + [last[3]] * pad,
            ))

        jpt_recon_history = []
        for t in range(max_len):
            recon_t = []
            for ch in range(N):
                B_t = padded_factors[ch][1][t]
                C_t = padded_factors[ch][2][t]
                O_n = proj_col_stochastic(B_t)
                T_n = proj_col_stochastic(np.linalg.pinv(B_t) @ C_t)
                pi_n = _stationary(T_n)
                recon_t.append(reconstruct_jpt_from_OTpi(O_n, T_n, pi_n))
            if self.store_jpt_recon_history:
                jpt_recon_history.append(recon_t)

        return FitResult(
            T=T_final,
            O=O_final,
            pi=pi_final,
            loss_history=padded_loss.sum(axis=0).tolist(),
            jpt_recon_history=jpt_recon_history,
            jpt_recon_history_cpd=jpt_recon_history,
            T_delta_history=np.nanmean(padded_lam, axis=0).tolist(),
            O_delta_history=np.nanmean(padded_B, axis=0).tolist(),
            n_iter=max_len,
            converged=True,
            elapsed_s=time.time() - t0,
        )
