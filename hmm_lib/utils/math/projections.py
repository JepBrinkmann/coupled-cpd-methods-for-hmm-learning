"""
Math primitives: simplex projections and Khatri–Rao product.
"""

from __future__ import annotations

import numpy as np


def proj_col_stochastic(M: np.ndarray) -> np.ndarray:
    """
    Project each column onto the probability simplex via absolute-value
    normalisation (fast; standard for CPD).

    Near-zero columns (sum ``< 1e-15`` after ``abs``) are left as **zero**
    columns (divisor replaced by 1), not replaced by a uniform PMF.  Use
    ``revive_cols`` / ``min_col_sum`` when dead-column revival is desired.

    For exact Euclidean projection see ``proj_simplex`` / ``proj_col_simplex``.
    """
    M = np.abs(M)
    col_sums = M.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums < 1e-15, 1.0, col_sums)
    return M / col_sums


def proj_simplex(v: np.ndarray) -> np.ndarray:
    """
    Exact Euclidean projection of vector ``v`` onto the probability simplex
    (Duchi et al., 2008).
    """
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1))[0][-1]
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0)


def proj_col_simplex(M: np.ndarray) -> np.ndarray:
    """Apply exact Euclidean simplex projection to each column of ``M``."""
    return np.column_stack([proj_simplex(M[:, k]) for k in range(M.shape[1])])


def khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Khatri–Rao product (column-wise Kronecker product).

        C[:, k] = kron(A[:, k], B[:, k])
    """
    m, K = A.shape
    n, K2 = B.shape
    assert K == K2, "A and B must have the same number of columns"
    return (A[:, np.newaxis, :] * B[np.newaxis, :, :]).reshape(m * n, K)
