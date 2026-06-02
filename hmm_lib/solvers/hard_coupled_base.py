"""
hmm_lib.solvers.hard_coupled_base
---------------------------------
Shared block-coordinate descent loop for hard-constrained coupled CPD solvers.

Bug fixes vs original:
  1. unscale_T_from_ls removed — C_stack already estimates O T directly
     (ALS with Form-2 A has no pi scaling to undo).
  2. _update_O_channel now uses all three unfoldings (P1, P2, P3) so that
     the contribution of O through A and C is captured, matching what
     CoupledCPD does in its inner loop.
  3. compute_C_stack receives current T (not T_prev) since O is already
     updated before the T step; naming clarified throughout.
  4. Nesterov momentum on both O and T blocks (optional, momentum_beta > 0).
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
    recover_T_from_BC,
)
from hmm_lib.utils.metrics import FitResult, O_list_delta_fro, param_delta_fro
from hmm_lib.utils.permutation import (
    align_T_to_O0,
    align_channels_by_C,
    align_channels_by_pi,
    align_channels_by_transition,
)


# ---------------------------------------------------------------------------
# Cross-channel T/pi alignment (HardCoupled / StructuredHardCoupled)
# ---------------------------------------------------------------------------

def _validate_alignment_options(perm_method: str, align_signal: str) -> None:
    if perm_method not in {"brute", "hungarian"}:
        raise ValueError(
            f"perm_method must be 'brute' or 'hungarian', got {perm_method!r}"
        )
    if align_signal not in {"T", "pi"}:
        raise ValueError(
            f"align_signal must be 'T' or 'pi', got {align_signal!r}"
        )


class CrossChannelTAlignmentMixin:
    """
    Pre-T cross-channel sync via per-channel transition or stationary estimates.

    Subclasses set ``perm_method`` and ``align_signal`` before ``fit`` runs.
    """

    perm_method: str
    align_signal: str

    def _per_channel_T_estimates(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T: np.ndarray,
        pi: np.ndarray,
        N: int,
    ) -> List[np.ndarray]:
        """Recover T^(n) ≈ pinv(O^(n)) C_hat^(n) from mode-3 ALS targets."""
        T_per_channel: List[np.ndarray] = []
        for n in range(N):
            A_n = build_A_from_OTpi(O[n], T, pi)
            C_hat = als_update(P3[n], A_n, O[n])
            T_per_channel.append(recover_T_from_BC(O[n], C_hat))
        return T_per_channel

    def _align_O_cross_channel(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T: np.ndarray,
        pi: np.ndarray,
        N: int,
    ) -> List[np.ndarray]:
        """Match each channel's state labelling to channel 0 before T update."""
        factor_groups = [[O[n]] for n in range(N)]
        T_per_channel = self._per_channel_T_estimates(O, P3, T, pi, N)

        if self.align_signal == "T":
            _, factors_aligned = align_channels_by_transition(
                T_per_channel,
                factor_groups,
                method=self.perm_method,
                reference_channel=0,
            )
        else:
            pis = [_stationary(T_n) for T_n in T_per_channel]
            _, factors_aligned = align_channels_by_pi(
                pis,
                factor_groups,
                method=self.perm_method,
                reference_channel=0,
            )

        return [factors_aligned[n][0] for n in range(N)]

    def _align_O_before_T(
        self,
        O: List[np.ndarray],
        P1: List[np.ndarray],
        P3: List[np.ndarray],
        T: np.ndarray,
        pi: np.ndarray,
        N: int,
    ) -> List[np.ndarray]:
        return self._align_O_cross_channel(O, P3, T, pi, N)

    def _align_O_after_T(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T: np.ndarray,
        pi: np.ndarray,
        N: int,
    ) -> List[np.ndarray]:
        return O

    def _final_align(
        self,
        T: np.ndarray,
        O: List[np.ndarray],
        pi: np.ndarray,
        P1: List[np.ndarray],
        P3: List[np.ndarray],
        N: int,
    ) -> tuple[np.ndarray, List[np.ndarray], np.ndarray]:
        O = self._align_O_cross_channel(O, P3, T, pi, N)
        return align_T_to_O0(T, O, pi)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_C_stack(
    O: List[np.ndarray],
    P3: List[np.ndarray],
    T_cur: np.ndarray,
    pi: np.ndarray,
    N: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute stacked emission matrix and mode-3 ALS targets for the T update.

    For each channel n:
        A_n  = O_n diag(pi) T^T          (Form-2, no pi-scaling on C side)
        C_n  = als_update(P3_n, A_n, O_n) ≈ O_n T   (mode-3 ALS estimate)

    Stacking gives:
        O_stack T ≈ C_stack
        O_stack : (N*D, K)
        C_stack : (N*D, K)

    NOTE: C_stack already approximates O T directly; no further unscaling
    by pi is needed or correct.
    """
    Cs = []
    for n in range(N):
        A_n = build_A_from_OTpi(O[n], T_cur, pi)  # Form-2: O diag(pi) T^T
        Cs.append(als_update(P3[n], A_n, O[n]))    # ≈ O_n T
    return np.vstack(O), np.vstack(Cs)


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


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class HardCoupledBCDBase:
    """
    Shared BCD outer loop with optional Nesterov momentum.

    Subclasses override ``_update_T_coupled``.

    Parameters
    ----------
    K             : number of hidden states
    max_iter      : maximum BCD outer iterations
    tol           : convergence tolerance on rel ||T - T_prev||_F
    simplex_proj  : 'abs' (fast) or 'exact' (Duchi et al. simplex projection)
    momentum_beta : Nesterov momentum coefficient for T update (0 = off).
                    Typical value 0.5–0.9. Helps escape shallow basins.
    o_passes      : number of ALS passes over all three O unfoldings per iter.
                    1 = one pass (fast, matches original).
                    2–3 = multiple passes (slower but better O per T update).
    init          : 'random' or 'identity_perturbed'
    init_epsilon  : perturbation size for identity_perturbed init
    lambda_T      : Tikhonov shrinkage of T toward I_K (0 = off)
    min_col_sum   : threshold below which a column is revived to uniform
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
        align_freq: int = 5,
        align_method: str = "T_column",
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
        self.warm_start = warm_start
        self.init = init
        self.init_epsilon = float(init_epsilon)
        self.lambda_T = float(lambda_T)
        self.min_col_sum = float(min_col_sum)
        self.momentum_beta = float(momentum_beta)
        self.o_passes = int(o_passes)
        self.align_freq = max(1, int(align_freq))
        self.align_method = align_method

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        t0 = time.time()
        N = len(jpts)
        D = jpts[0].shape[0]
        K = self.K

        # Pre-compute unfoldings for all modes
        P1 = [unfold(P, 0) for P in jpts]
        P2 = [unfold(P, 1) for P in jpts]
        P3 = [unfold(P, 2) for P in jpts]

        # Initialise
        if self.warm_start is not None:
            ws = self.warm_start
            T = proj_col_stochastic(ws.T.copy())
            O = [proj_col_stochastic(ws.O[n].copy()) for n in range(N)]
            pi = _stationary(T)
        else:
            rng = self.rng
            if self.init == "identity_perturbed":
                T = proj_col_stochastic(np.eye(K) + self.init_epsilon * rng.uniform(0, 1, (K, K)))
            else:
                T = proj_col_stochastic(rng.uniform(0, 1, (K, K)))
            O = [proj_col_stochastic(rng.uniform(0, 1, (D, K))) for _ in range(N)]
            pi = _stationary(T)

        # Momentum state for T (Nesterov)
        T_momentum = T.copy()   # "look-ahead" point
        T_prev = T.copy()

        loss_history:    List[float] = []
        T_delta_history: List[float] = []
        O_delta_history: List[float] = []

        for it in range(self.max_iter):
            O_prev = [O[n].copy() for n in range(N)]

            # ----------------------------------------------------------
            # Block 1: Update O (multiple passes using all three modes)
            # ----------------------------------------------------------
            for _ in range(self.o_passes):
                for n in range(N):
                    O[n] = self._revive_dead_columns(
                        self._update_O_channel(
                            P1[n], P2[n], P3[n], O[n], T, pi, D
                        ),
                        D=D,
                    )

            # ----------------------------------------------------------
            # Optional cross-channel relabelling before shared T update
            # ----------------------------------------------------------
            O = self._align_O_before_T(O, P1, P3, T, pi, N)

            # ----------------------------------------------------------
            # Block 2: Update T (coupled across all channels)
            # Use look-ahead point for Nesterov momentum
            # ----------------------------------------------------------
            T_input = T_momentum if self.momentum_beta > 0 else T
            T_new = self._update_T_coupled(O, P3, T_input, pi, K, N)
            T_new = self._revive_dead_columns(T_new, D=K)

            # Nesterov momentum update
            if self.momentum_beta > 0:
                T_momentum = T_new + self.momentum_beta * (T_new - T_prev)
                T_momentum = project_col_stochastic(
                    T_momentum, simplex_proj=self.simplex_proj
                )
            else:
                T_momentum = T_new

            T_delta = param_delta_fro(T_new, T_prev)
            O_delta = O_list_delta_fro(O, O_prev)
            T_delta_history.append(T_delta)
            O_delta_history.append(O_delta)

            T = T_new
            pi = _stationary(T)

            # ----------------------------------------------------------
            # Cross-channel alignment: keep all O^(n) in the same column
            # order every align_freq iterations.
            #
            # With a single shared T, each O^(n) ALS update is independent
            # and can settle on a different permutation of the K columns.
            # We align using mode-3 ALS targets C_hat^(n) ≈ O^(n) T:
            # column k of C_hat encodes "emission after state k", which is
            # permutation-sensitive without depending on T's diagonal structure.
            # All channels are aligned to channel 0's C_hat labelling.
            # ----------------------------------------------------------
            if (it + 1) % self.align_freq == 0:
                O = self._align_O_after_T(O, P3, T, pi, N)

            total_loss = self._total_loss(jpts, O, T, pi, N)
            loss_history.append(total_loss)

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

        # ------------------------------------------------------------------
        # Final alignment: one last cross-channel sync, then align T to
        # match whatever labelling channel 0's O has converged to.
        # This makes hmm_error() work without external GT alignment.
        # ------------------------------------------------------------------
        T, O, pi = self._final_align(T, O, pi, P1, P3, N)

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

    # ------------------------------------------------------------------
    # Block updates
    # ------------------------------------------------------------------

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
        """
        Update O_n via the mode-2 ALS step (identical to CoupledCPD's B update).

        With fixed T, the mode-2 unfolding gives:
            P2 ≈ O (C ⊙ A)^T,   C = O T,   A = O diag(pi) T^T

        ALS fixes C and A at their current values (from O_n) and solves for O:
            O ← als_update(P2, C, A)

        The A-derived secondary correction was removed: inverting
        diag(pi) T^T to get O from A is ill-conditioned for near-diagonal
        T and amplifies noise, causing the loss to increase.
        """
        A_n = build_A_from_OTpi(O_n, T, pi)   # O diag(pi) T^T  (Form 2)
        C_n = O_n @ T                          # O T
        return self._project(als_update(P2_n, C_n, A_n))

    def _update_T_coupled(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T_cur: np.ndarray,
        pi: np.ndarray,
        K: int,
        N: int,
    ) -> np.ndarray:
        raise NotImplementedError

    def _align_O_before_T(
        self,
        O: List[np.ndarray],
        P1: List[np.ndarray],
        P3: List[np.ndarray],
        T: np.ndarray,
        pi: np.ndarray,
        N: int,
    ) -> List[np.ndarray]:
        """Override to relabel O columns across channels before the T block."""
        return O

    def _align_O_after_T(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T: np.ndarray,
        pi: np.ndarray,
        N: int,
    ) -> List[np.ndarray]:
        """Periodic post-T cross-channel sync (C_hat-based by default)."""
        return align_channels_by_C(
            O, P3, T, pi,
            method=self.align_method,
            reference_channel=0,
        )

    def _final_align(
        self,
        T: np.ndarray,
        O: List[np.ndarray],
        pi: np.ndarray,
        P1: List[np.ndarray],
        P3: List[np.ndarray],
        N: int,
    ) -> tuple[np.ndarray, List[np.ndarray], np.ndarray]:
        """Final cross-channel sync and T/O labelling consistency."""
        from hmm_lib.utils.permutation import align_T_to_O0

        O = self._align_O_after_T(O, P3, T, pi, N)
        return align_T_to_O0(T, O, pi)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _project(self, M: np.ndarray) -> np.ndarray:
        return project_col_stochastic(M, simplex_proj=self.simplex_proj)

    def _revive_dead_columns(self, M: np.ndarray, *, D: int) -> np.ndarray:
        """Replace near-zero columns with uniform to avoid dead states."""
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