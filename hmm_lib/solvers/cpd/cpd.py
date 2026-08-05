"""
Solver-layer CPD / Form-2 helpers.

Thin wrappers over ``hmm_lib.utils`` — no duplicated ALS or projections.
"""

from __future__ import annotations

import numpy as np

from hmm_lib.utils.cpd.ops import als_update, cpd_reconstruct_lambda, DEFAULT_COUPLED_ALPHA
from hmm_lib.utils.math import proj_col_stochastic


def form2_A(O: np.ndarray, T: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Form-2 factor A = O diag(π) Tᵀ diag(Tπ)⁻¹ (valid with weight λ=Tπ)."""
    Tpi = T @ pi
    inv = 1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15)
    return O @ np.diag(pi) @ T.T @ np.diag(inv)


def mode3_C_target(
    P3: np.ndarray,
    O: np.ndarray,
    T: np.ndarray,
    pi: np.ndarray,
) -> np.ndarray:
    """Data-driven C via mode-3 ALS with Form-2 A (for BCD fit blocks)."""
    A = form2_A(O, T, pi)
    return als_update(P3, A, O)


def project_factors(
    A: np.ndarray,
    O: np.ndarray,
    C: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        proj_col_stochastic(A),
        proj_col_stochastic(O),
        proj_col_stochastic(C),
    )


__all__ = [
    "DEFAULT_COUPLED_ALPHA",
    "als_update",
    "cpd_reconstruct_lambda",
    "form2_A",
    "mode3_C_target",
    "project_factors",
]
