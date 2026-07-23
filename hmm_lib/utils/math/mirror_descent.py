"""
hmm_lib.utils.math.mirror_descent
----------------------------
Exponentiated-gradient (mirror descent) steps on the probability simplex.
"""

from __future__ import annotations

import numpy as np


def mirror_descent_simplex_columns(
    X: np.ndarray,
    grad: np.ndarray,
    *,
    step_size: float,
    n_inner: int = 1,
    min_mass: float = 1e-12,
) -> np.ndarray:
    """
    Mirror-descent update on each column of ``X`` (simplex constraints).

    ``X[:, k] <- X[:, k] * exp(-eta * grad[:, k]) / Z`` with
    ``eta = step_size / max(1, ||grad||_F)``.
    """
    X = np.maximum(X, min_mass)
    for _ in range(n_inner):
        scale = max(float(np.linalg.norm(grad, "fro")), 1.0)
        eta = step_size / scale
        X = X * np.exp(-eta * grad)
        X = np.maximum(X, min_mass)
        X = X / X.sum(axis=0, keepdims=True)
    return X
