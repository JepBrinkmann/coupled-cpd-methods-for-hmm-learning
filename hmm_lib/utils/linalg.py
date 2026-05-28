"""
hmm_lib.utils.linalg
--------------------
Shared linear algebra primitives used across solvers.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple


# ---------------------------------------------------------------------------
# Stochastic projections
# ---------------------------------------------------------------------------

def proj_col_stochastic(M: np.ndarray) -> np.ndarray:
    """
    Project each column of M onto the probability simplex:
        min ||x - m_k||  s.t.  x >= 0,  sum(x) = 1

    Uses the absolute-value normalisation (fast, standard for CPD).
    For a proper Euclidean projection onto the simplex see proj_simplex.
    """
    M = np.abs(M)
    col_sums = M.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums < 1e-15, 1.0, col_sums)
    return M / col_sums


def proj_simplex(v: np.ndarray) -> np.ndarray:
    """
    Exact Euclidean projection of vector v onto the probability simplex.
    O(n log n) algorithm (Duchi et al., 2008).
    """
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1))[0][-1]
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0)


def proj_col_simplex(M: np.ndarray) -> np.ndarray:
    """
    Apply exact simplex projection to each column of M.
    """
    return np.column_stack([proj_simplex(M[:, k]) for k in range(M.shape[1])])


# ---------------------------------------------------------------------------
# Khatri-Rao and Hadamard products
# ---------------------------------------------------------------------------

def khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Khatri-Rao product (column-wise Kronecker product).

    Parameters
    ----------
    A : (m, K)
    B : (n, K)

    Returns
    -------
    C : (m*n, K)  where C[:, k] = kron(A[:, k], B[:, k])
    """
    m, K = A.shape
    n, K2 = B.shape
    assert K == K2, "A and B must have the same number of columns"
    # Efficient: reshape and multiply
    return (A[:, np.newaxis, :] * B[np.newaxis, :, :]).reshape(m * n, K)


def hadamard(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Element-wise product (alias for clarity in CPD update equations)."""
    return A * B


# ---------------------------------------------------------------------------
# ALS update step
# ---------------------------------------------------------------------------

def als_update(
    P_unfold: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """
    One ALS update for a factor matrix given an unfolded tensor and the
    Khatri-Rao product of the other two factors.

    Solves:   min_X  || P_unfold - X (V ⊙ W)^T ||_F²

    Closed-form solution:
        X = P_unfold (V ⊙ W) [(V^T V) * (W^T W)]^†

    Parameters
    ----------
    P_unfold : (D, D²)  mode-n unfolding of the target tensor
    V        : (D, K)   one factor matrix
    W        : (D, K)   another factor matrix

    Returns
    -------
    X : (D, K)  updated factor matrix (un-projected)
    """
    KR = khatri_rao(V, W)                     # (D², K)
    gram = (V.T @ V) * (W.T @ W)              # (K, K) Hadamard of Gram matrices
    rhs = P_unfold @ KR                        # (D, K)
    gram_pinv = np.linalg.pinv(gram)           # (K, K)
    return rhs @ gram_pinv                     # (D, K)


# ---------------------------------------------------------------------------
# CPD reconstruction
# ---------------------------------------------------------------------------

def cpd_reconstruct(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Reconstruct a rank-K tensor from factor matrices A, B, C each (D, K).

    P = sum_k  a_k ⊗ b_k ⊗ c_k

    Returns
    -------
    P : (D, D, D)
    """
    D, K = A.shape
    P = np.zeros((D, D, D))
    for k in range(K):
        P += np.einsum('i,j,l->ijl', A[:, k], B[:, k], C[:, k])
    return P


def cpd_loss(
    P: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
) -> float:
    """Frobenius norm of residual between P and its CPD approximation."""
    residual = P - cpd_reconstruct(A, B, C)
    return float(np.linalg.norm(residual.ravel()))


# ---------------------------------------------------------------------------
# HMM parameter recovery from factor matrices
# ---------------------------------------------------------------------------

def recover_T_from_BC(B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Recover the transition matrix T = B^† C from CPD factor matrices.

    Parameters
    ----------
    B : (D, K)   middle factor (approximates O)
    C : (D, K)   right factor (approximates O T)

    Returns
    -------
    T : (K, K)  column-stochastic transition matrix estimate
    """
    T_raw = np.linalg.pinv(B) @ C
    return proj_col_stochastic(T_raw)


def build_A_from_OTpi(
    O: np.ndarray,
    T: np.ndarray,
    pi: np.ndarray,
) -> np.ndarray:
    """
    Compute the left factor matrix A from HMM parameters:

        A = O diag(pi) T^T diag(T pi)^{-1}
    """
    Tpi = T @ pi
    inv_diag = np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
    return O @ np.diag(pi) @ T.T @ inv_diag
