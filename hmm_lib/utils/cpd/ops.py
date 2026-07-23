"""
CPD operations: ALS factor updates and weighted CP reconstruction.
"""

from __future__ import annotations

import numpy as np

from hmm_lib.utils.math import khatri_rao


# Soft-coupling weight: ``α·ALS + (1-α)·HMM structure`` (paper default).
DEFAULT_COUPLED_ALPHA: float = 0.95


def als_update(
    P_unfold: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """
    One ALS update for a factor matrix given an unfolded tensor and the
    other two factors.

    Solves:   min_X  || P_unfold − X (V ⊙ W)ᵀ ||_F²

    Khatri–Rao order
    ----------------
    Must match ``hmm_lib.core.jpt.unfold`` (NumPy C-order: last remaining
    mode varies fastest). For a CP model P ≈ [[A, B, C]] that means::

        A ← als_update(P_(1), B, C)   # B ⊙ C
        B ← als_update(P_(2), A, C)   # A ⊙ C
        C ← als_update(P_(3), A, B)   # A ⊙ B

    Many papers / MATLAB toolboxes write C ⊙ B for mode-1 because their
    unfolding cycles the *first* remaining index fastest. Swapping V and W
    here without changing ``unfold`` breaks the least-squares problem.
    """
    KR = khatri_rao(V, W)
    gram = (V.T @ V) * (W.T @ W)
    rhs = P_unfold @ KR
    gram_pinv = np.linalg.pinv(gram)
    return rhs @ gram_pinv


def cpd_reconstruct_lambda(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    lam: np.ndarray,
) -> np.ndarray:
    """
    Rank-K CP reconstruction with per-component weights:

        P[a, b, c] = sum_k λ[k] A[a, k] B[b, k] C[c, k]
    """
    D, K = A.shape
    P = np.zeros((D, D, D))
    for k in range(K):
        P += lam[k] * np.einsum("i,j,l->ijl", A[:, k], B[:, k], C[:, k])
    return P
