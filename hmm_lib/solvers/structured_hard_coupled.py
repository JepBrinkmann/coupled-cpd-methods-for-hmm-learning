"""
hmm_lib.solvers.structured_hard_coupled
---------------------------------------
Hard-coupled CPD via block coordinate descent on the structured decomposition

    P^(n) ≈ [[A^(n), B^(n), C^(n)]],   A^(n) = B^(n) G,  C^(n) = B^(n) H

with  G = diag(π) T^T diag(Tπ)^{-1},  H = T,  and  B^(n) = O^(n).

Block 1 (O): one pass per outer iteration (all channels), then cross-channel
permutation sync, then Block 2 (T).  The base BCD loop alternates O → align → T → π
with ``o_passes=1`` fixed.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.optimize import nnls

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.hard_coupled_base import (
    HardCoupledBCDBase,
    compute_C_stack,
    project_col_stochastic,
)
from hmm_lib.utils.linalg import (
    als_update,
    build_A_from_OTpi,
    khatri_rao,
    proj_simplex,
    recover_T_from_BC,
)
from hmm_lib.utils.permutation import (
    align_channels_by_pi,
    align_channels_by_transition,
    align_T_to_O0,
)


def _mode2_block_O(
    P2: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    A: np.ndarray,
    *,
    use_nnls: bool,
) -> np.ndarray:
    """
    Block-1 mode-2 update (LaTeX Block 1, second step):

        B ← argmin ||P_(2) − B (C ⊙ A)^T||_F^2

    with CP Khatri–Rao  (C ⊙ A) ≡ khatri_rao(C, A).
    """
    if not use_nnls:
        return als_update(P2, C, A)

    KR = khatri_rao(C, A)  # (D², K)
    K = B.shape[1]
    B_new = B.copy()
    for j in range(K):
        residual = P2.copy()
        for k in range(K):
            if k != j:
                residual -= np.outer(B_new[:, k], KR[:, k])
        k = KR[:, j]
        norm_k2 = max(float(k @ k), 1e-15)
        b_ls = (residual @ k) / norm_k2
        B_new[:, j] = proj_simplex(np.maximum(b_ls, 0.0))
    return B_new


class StructuredHardCoupledCPD(HardCoupledBCDBase):
    """
    BCD hard-coupled CPD: A = B G, B = O, C = B H.

    Parameters
    ----------
    alpha :
        Coupled-CPD constraint weight for A/C (ALS + α · HMM structure).
    use_nnls_O :
        If True, mode-2 block uses sequential simplex projection;
        otherwise closed-form ALS (same as CoupledCPD mode-2 step).
    perm_method :
        Cross-channel permutation sync before each T update:
        ``'brute'`` (exact K! search) or ``'hungarian'`` (O(K^3)).
    align_signal :
        Signal for cross-channel permutation matching:
        ``'T'`` — per-channel T from ``pinv(O) @ C_hat`` (CoupledCPD-style);
        ``'pi'`` — stationary distribution of each per-channel T estimate.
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
        alpha: float = 0.05,
        use_nnls_O: bool = False,
        perm_method: str = "brute",
        align_signal: str = "T",
    ):
        if perm_method not in {"brute", "hungarian"}:
            raise ValueError(f"perm_method must be 'brute' or 'hungarian', got {perm_method!r}")
        if align_signal not in {"T", "pi"}:
            raise ValueError(f"align_signal must be 'T' or 'pi', got {align_signal!r}")

        # C_hat-based post-T sync is unreliable here (near-diagonal T); disable it.
        super().__init__(
            K=K,
            max_iter=max_iter,
            tol=tol,
            simplex_proj=simplex_proj,
            rng=rng,
            verbose=verbose,
            warm_start=warm_start,
            init=init,
            init_epsilon=init_epsilon,
            lambda_T=lambda_T,
            min_col_sum=min_col_sum,
            momentum_beta=momentum_beta,
            o_passes=1,
            align_freq=max_iter + 1,
        )
        self.alpha = float(alpha)
        self.use_nnls_O = bool(use_nnls_O)
        self.perm_method = perm_method
        self.align_signal = align_signal

    # ------------------------------------------------------------------
    # Block 1: O (= B) given (T, π)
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
        Per-channel O block with fixed (T, π).

        Step 1 — coupled CPD (modes 1 & 3), α-blended toward HMM structure:
            A ← proj(A_als + α · build_A(B, T, π))
            C ← proj(C_als + α · B T)

        Step 2 — mode-2 block minimisation for B (= O); return projected B.

        Single pass only; the outer BCD loop alternates this O block with one T block.
        """
        alpha = self.alpha
        B = O_n.copy()

        # Structured C from current B (used in mode-1 ALS, as in CoupledCPD)
        C = B @ T

        # --- Mode 1: A (partial ALS + partial HMM structure) ---
        A_als = als_update(P1_n, B, C)
        A_struct = build_A_from_OTpi(B, T, pi)
        A = self._project(A_als + alpha * A_struct)

        # --- Mode 3: C (partial ALS + partial HMM structure) ---
        C_als = als_update(P3_n, A, B)
        C_struct = B @ T
        C = self._project(C_als + alpha * C_struct)

        # --- Mode 2: B = O (LaTeX block minimisation only) ---
        B = _mode2_block_O(P2_n, B, C, A, use_nnls=self.use_nnls_O)
        return self._project(B)

    # ------------------------------------------------------------------
    # Block 2: shared T given {O^(n)}, π  (stacked mode-3 NNLS)
    # ------------------------------------------------------------------

    def _update_T_coupled(
        self,
        O: List[np.ndarray],
        P3: List[np.ndarray],
        T_cur: np.ndarray,
        pi: np.ndarray,
        K: int,
        N: int,
    ) -> np.ndarray:
        """Stacked mode-3 NNLS for shared T (not per-channel pinv averaging)."""
        O_stack, C_stack = compute_C_stack(O, P3, T_cur, pi, N)

        T_new = np.zeros((K, K))
        for j in range(K):
            T_new[:, j], _ = nnls(O_stack, C_stack[:, j])

        if self.lambda_T > 0.0:
            w = self.lambda_T / (1.0 + self.lambda_T)
            T_new = (1.0 - w) * T_new + w * np.eye(K)

        return project_col_stochastic(T_new, simplex_proj=self.simplex_proj)

    # ------------------------------------------------------------------
    # Cross-channel permutation sync (after O block, before T block)
    # ------------------------------------------------------------------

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
        """
        Match each channel's state labelling to channel 0 before T update.

        Uses per-channel transition estimates (CoupledCPD-style) or their
        stationary distributions; O columns are permuted accordingly.
        """
        factor_groups = [[O[n]] for n in range(N)]

        if self.align_signal == "T":
            T_per_channel = self._per_channel_T_estimates(O, P3, T, pi, N)
            _, factors_aligned = align_channels_by_transition(
                T_per_channel,
                factor_groups,
                method=self.perm_method,
                reference_channel=0,
            )
        else:
            T_per_channel = self._per_channel_T_estimates(O, P3, T, pi, N)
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