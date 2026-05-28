"""
hmm_lib.solvers.cpd
-------------------
Uncoupled CPD for HMM learning.

Each data channel is treated independently.  A separate CPD is run per
channel, producing per-channel estimates of T and O.  The final T is the
average of per-channel estimates after permutation alignment.

This corresponds to the baseline described in the paper.
"""

from __future__ import annotations

import time
import numpy as np
from typing import List, Optional

from hmm_lib.core.jpt import unfold
from hmm_lib.utils.linalg import (
    als_update,
    proj_col_stochastic,
    recover_T_from_BC,
    cpd_loss,
)
from hmm_lib.utils.permutation import reconcile_uncoupled_channels
from hmm_lib.utils.metrics import FitResult, param_delta_fro, O_list_delta_fro


class UncoupledCPD:
    """
    Uncoupled CPD for multivariate HMM learning.

    Each of the N JPTs is decomposed independently using ALS-CPD.
    No permutation matching is performed during fitting.  After all channels
    are fit, per-channel T estimates are reconciled via transition matching
    (see reconcile_uncoupled_channels).

    Parameters
    ----------
    K         : number of hidden states (CPD rank)
    max_iter  : maximum ALS iterations per channel
    tol       : convergence tolerance on relative ||T - T_prev||_F / ||T_prev||_F
                (default 1e-15)
    perm_method : 'brute' (default) or 'hungarian' for post-fit T reconciliation
    rng       : random number generator
    verbose   : print iteration info
    """

    def __init__(
        self,
        K: int,
        max_iter: int = 2500,
        tol: float = 1e-15,
        perm_method: str = "brute",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
    ):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.perm_method = perm_method
        self.rng = rng or np.random.default_rng()
        self.verbose = verbose

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        """
        Fit the model to a list of JPTs.

        Parameters
        ----------
        jpts : list of N (D, D, D) arrays

        Returns
        -------
        FitResult
        """
        t0 = time.time()
        N = len(jpts)
        D = jpts[0].shape[0]
        K = self.K

        Ts = []
        Os = []
        T_delta_histories = []
        O_delta_histories = []
        loss_histories = []

        for n, P in enumerate(jpts):
            A, B, C, t_deltas, o_deltas, losses = self._fit_single(P, D, K)
            T_n = recover_T_from_BC(B, C)
            O_n = proj_col_stochastic(B)
            Ts.append(T_n)
            Os.append(O_n)
            T_delta_histories.append(t_deltas)
            O_delta_histories.append(o_deltas)
            loss_histories.append(losses)
            if self.verbose:
                print(f"  Channel {n}: {len(t_deltas)} iters, "
                      f"final ||dT||={t_deltas[-1]:.6e}, "
                      f"final ||P-P_est||={losses[-1]:.6e}")

        # Post-fit: align per-channel T estimates (not during ALS)
        T_final, O_final, pi_final = reconcile_uncoupled_channels(
            Ts, Os, method=self.perm_method, reference_channel=0,
        )

        # Per-iteration mean of ||T - T_prev||_F / ||O - O_prev||_F across
        # channels (NaN-pad past each channel's individual convergence point).
        max_len = max(len(h) for h in T_delta_histories)
        padded_T = np.full((N, max_len), np.nan)
        padded_O = np.full((N, max_len), np.nan)
        for n in range(N):
            padded_T[n, :len(T_delta_histories[n])] = T_delta_histories[n]
            padded_O[n, :len(O_delta_histories[n])] = O_delta_histories[n]
        T_delta_mean = np.nanmean(padded_T, axis=0).tolist()
        O_delta_mean = np.nanmean(padded_O, axis=0).tolist()

        # Per-iteration sum of ||P - P_est||_F across channels (mirrors how
        # CoupledCPD and HardCoupledCPD report their JPT residual).  Pad each
        # channel with its final loss so the sum remains meaningful past its
        # individual convergence.
        padded_loss = np.empty((N, max_len))
        for n in range(N):
            L = loss_histories[n]
            padded_loss[n, :len(L)] = L
            padded_loss[n, len(L):] = L[-1] if L else 0.0
        loss_sum = padded_loss.sum(axis=0).tolist()

        return FitResult(
            T=T_final,
            O=O_final,
            pi=pi_final,
            loss_history=loss_sum,
            T_delta_history=T_delta_mean,
            O_delta_history=O_delta_mean,
            n_iter=max_len,
            converged=True,
            elapsed_s=time.time() - t0,
        )

    def _fit_single(
        self,
        P: np.ndarray,
        D: int,
        K: int,
    ):
        """ALS-CPD for a single JPT."""
        rng = self.rng

        # Random initialisation
        A = proj_col_stochastic(rng.uniform(0, 1, (D, K)))
        B = proj_col_stochastic(rng.uniform(0, 1, (D, K)))
        C = proj_col_stochastic(rng.uniform(0, 1, (D, K)))

        P1 = unfold(P, 0)   # (D, D²)
        P2 = unfold(P, 1)
        P3 = unfold(P, 2)

        loss_history = []
        T_delta_history = []
        O_delta_history = []
        T_prev = recover_T_from_BC(B, C)
        B_prev = B.copy()

        for _ in range(self.max_iter):
            A = proj_col_stochastic(als_update(P1, B, C))
            B = proj_col_stochastic(als_update(P2, C, A))
            C = proj_col_stochastic(als_update(P3, A, B))

            T_curr = recover_T_from_BC(B, C)
            T_delta = param_delta_fro(T_curr, T_prev)
            T_delta_history.append(T_delta)
            O_delta_history.append(param_delta_fro(B, B_prev))
            loss_history.append(cpd_loss(P, A, B, C))

            rel_change = T_delta / max(np.linalg.norm(T_prev, "fro"), 1e-15)
            if rel_change < self.tol:
                break
            T_prev = T_curr
            B_prev = B.copy()

        return A, B, C, T_delta_history, O_delta_history, loss_history


