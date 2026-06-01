"""
hmm_lib.utils.mirror_descent
-----------------------------
Exponentiated gradient (mirror descent on the simplex) for column-stochastic matrices.

The update rule for a column-stochastic matrix M with gradient G is:
    M[:, k] ← M[:, k] * exp(-step * G[:, k])
    M[:, k] ← M[:, k] / sum(M[:, k])

This is the multiplicative weights update / exponentiated gradient algorithm.
It automatically maintains non-negativity and is well-suited for probability
simplex constraints.

Reference: Kivinen & Warmuth (1997), "Exponentiated Gradient versus
Gradient Descent for Linear Predictors".
"""

from __future__ import annotations

import numpy as np


def mirror_descent_simplex_columns(
    M: np.ndarray,
    grad: np.ndarray,
    step_size: float = 0.1,
    n_inner: int = 1,
) -> np.ndarray:
    """
    Apply n_inner steps of exponentiated gradient descent on column simplices.

    Parameters
    ----------
    M         : (n, K) column-stochastic matrix (each column sums to 1, >= 0)
    grad      : (n, K) gradient of the loss with respect to M
    step_size : learning rate (eta)
    n_inner   : number of mirror steps to apply

    Returns
    -------
    M_new : (n, K) updated column-stochastic matrix
    """
    M_cur = M.copy()
    for _ in range(n_inner):
        # Multiplicative update: M * exp(-eta * grad)
        log_M = np.log(np.maximum(M_cur, 1e-300))
        log_M_new = log_M - step_size * grad
        # Subtract column max for numerical stability before exp
        log_M_new -= log_M_new.max(axis=0, keepdims=True)
        M_new = np.exp(log_M_new)
        # Normalise columns to simplex
        col_sums = M_new.sum(axis=0, keepdims=True)
        col_sums = np.where(col_sums > 1e-15, col_sums, 1.0)
        M_cur = M_new / col_sums
    return M_cur
