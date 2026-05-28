"""
hmm_lib.solvers.coupled_cpd
---------------------------
Coupled CPD for multivariate HMM learning (soft-constraint formulation).

This is the method described in the paper.  All N channels are coupled
through a shared transition matrix T and initial distribution pi, enforced
via an additive correction term weighted by alpha.

Reference: Brinkmann, Batselier, Hunyadi (2025).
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
    build_A_from_OTpi,
    cpd_loss,
)
from hmm_lib.utils.permutation import align_channels_by_transition
from hmm_lib.utils.metrics import FitResult, param_delta_fro, O_list_delta_fro
from hmm_lib.core.hmm import _stationary


class CoupledCPD:
    """
    Coupled CPD for multivariate HMM learning (soft constraint).

    Algorithm 1 from the paper: ALS extended with constraint-correction
    steps weighted by alpha, and momentum-averaged T update weighted by rho.

    Parameters
    ----------
    K           : number of hidden states (CPD rank)
    alpha       : constraint relaxation weight (paper default: 0.05)
    rho         : T momentum parameter (paper default: 0.85)
    max_iter    : maximum ALS iterations
    tol         : absolute convergence tolerance on ||T - T_prev||_F (default 1e-15)
    perm_method : 'brute' (default, T-based K!) or 'hungarian' for internal alignment
    rng         : random number generator
    verbose     : print iteration info
    """

    def __init__(
        self,
        K: int,
        alpha: float = 0.05,
        rho: float = 0.85,
        max_iter: int = 2500,
        tol: float = 1e-15,
        perm_method: str = "brute",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
    ):
        self.K = K
        self.alpha = alpha
        self.rho = rho
        self.max_iter = max_iter
        self.tol = tol
        self.perm_method = perm_method
        self.rng = rng or np.random.default_rng()
        self.verbose = verbose

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        """
        Fit coupled CPD to a list of JPTs.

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
        alpha = self.alpha
        rho = self.rho
        rng = self.rng

        # Pre-compute unfoldings
        P1 = [unfold(P, 0) for P in jpts]
        P2 = [unfold(P, 1) for P in jpts]
        P3 = [unfold(P, 2) for P in jpts]

        # Random initialisation of factor matrices
        A = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
        B = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
        C = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]

        # Initial T and pi
        T = proj_col_stochastic(rng.uniform(0, 1, (K, K)))
        pi = _stationary(T)

        loss_history = []
        T_delta_history = []
        O_delta_history = []
        T_prev = T.copy()

        for it in range(self.max_iter):
            B_prev = [B[n].copy() for n in range(N)]

            # --- Inner loop: update factor matrices per channel ---
            for n in range(N):
                # ALS update for A
                A_als = als_update(P1[n], B[n], C[n])
                # Constraint correction: nudge toward B^(n) diag(pi) T^T diag(Tpi)^{-1}
                A_constraint = build_A_from_OTpi(B[n], T, pi)
                A[n] = proj_col_stochastic(A_als + alpha * A_constraint)

                # ALS update for B (no constraint, B = O^(n) directly)
                B[n] = proj_col_stochastic(als_update(P2[n], C[n], A[n]))

                # ALS update for C
                C_als = als_update(P3[n], A[n], B[n])
                # Constraint correction: nudge toward B^(n) T
                C_constraint = B[n] @ T
                C[n] = proj_col_stochastic(C_als + alpha * C_constraint)

            # --- Compute per-channel T estimates ---
            T_per_channel = [recover_T_from_BC(B[n], C[n]) for n in range(N)]

            # --- Align permutations to channel 0 (T-based, per channel) ---
            factor_groups = [[A[n], B[n], C[n]] for n in range(N)]
            T_per_channel, factor_groups = align_channels_by_transition(
                T_per_channel,
                factor_groups,
                method=self.perm_method,
                reference_channel=0,
            )
            for n in range(N):
                A[n], B[n], C[n] = factor_groups[n]

            # --- Update shared T with momentum ---
            T_avg = np.mean(T_per_channel, axis=0)
            T = proj_col_stochastic(rho * T_prev + (1 - rho) * T_avg)
            pi = _stationary(T)

            # --- Convergence check ---
            T_delta = param_delta_fro(T, T_prev)
            O_delta = O_list_delta_fro(B, B_prev)
            T_delta_history.append(T_delta)
            O_delta_history.append(O_delta)

            rel_change = T_delta / max(np.linalg.norm(T_prev, 'fro'), 1e-15)

            # Optional JPT loss (not used for convergence plot)
            total_loss = sum(cpd_loss(jpts[n], A[n], B[n], C[n]) for n in range(N))
            loss_history.append(total_loss)

            if self.verbose and (it % 100 == 0 or it < 5):
                print(f"  iter {it:4d}: ||dT||={T_delta:.6e}, "
                      f"||dO||={O_delta:.6e}, rel_dT={rel_change:.2e}")

            if rel_change < self.tol:
                if self.verbose:
                    print(f"  Converged at iter {it}")
                break

            T_prev = T.copy()

        # Final emissions are the B factor matrices
        O_final = [proj_col_stochastic(B[n]) for n in range(N)]

        return FitResult(
            T=T,
            O=O_final,
            pi=pi,
            loss_history=loss_history,
            T_delta_history=T_delta_history,
            O_delta_history=O_delta_history,
            n_iter=it + 1,
            converged=(it + 1 < self.max_iter),
            elapsed_s=time.time() - t0,
        )
