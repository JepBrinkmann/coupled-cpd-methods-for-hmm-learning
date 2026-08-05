"""
HMM ↔ CPD factor maps and JPT reconstruction / mismatch helpers.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from hmm_lib.utils.cpd.ops import cpd_reconstruct_lambda
from hmm_lib.utils.math import proj_col_stochastic


def hmm_to_cpd_factors(
    O: np.ndarray,
    T: np.ndarray,
    pi: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map HMM parameters to CPD factors ``(A, B, C)`` (Form 2).

        A = O diag(π) Tᵀ diag(Tπ)⁻¹
        B = O
        C = O T

    Reconstruct the JPT with **weights** ``λ = Tπ`` (equals ``π`` under
    stationarity)::

        P = [[Tπ; A, B, C]]

    (see ``reconstruct_jpt_from_OTpi`` / ``cpd_reconstruct_lambda``).
    """
    Tpi = T @ pi
    A = O @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
    return A, O, O @ T


def reconstruct_jpt_from_OTpi(
    O: np.ndarray,
    T: np.ndarray,
    pi: np.ndarray,
) -> np.ndarray:
    """
    Analytical HMM JPT for one channel (matches ``HMM.true_jpt``).

    Builds Form-2 factors ``(A,B,C)`` and reconstructs the weighted CPD
    ``P = [[Tπ; A, B, C]]``.  Under stationarity ``Tπ = π``.
    """
    A, B, C = hmm_to_cpd_factors(O, T, pi)
    return cpd_reconstruct_lambda(A, B, C, T @ pi)


def cpd_factors_to_hmm(
    lam: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map fitted CP factors ``(λ, B, C)`` to ``(T, O, π)`` for one channel."""
    T_raw = np.linalg.pinv(B) @ C
    O = proj_col_stochastic(B)
    T = proj_col_stochastic(T_raw)
    pi = np.maximum(lam, 0.0)
    s = pi.sum()
    pi = pi / s if s > 1e-15 else np.ones(len(lam)) / len(lam)
    return T, O, pi


def total_jpt_frobenius_norm(jpts: List[np.ndarray]) -> float:
    """Sum of Frobenius norms ||P^(n)||_F across channels."""
    return float(sum(np.linalg.norm(P.ravel()) for P in jpts))


def total_jpt_mismatch(jpts_a: List[np.ndarray], jpts_b: List[np.ndarray]) -> float:
    """Sum of Frobenius norms ||P_a^(n) − P_b^(n)||_F across channels."""
    return float(sum(
        np.linalg.norm((a - b).ravel()) for a, b in zip(jpts_a, jpts_b)
    ))


def normalized_jpt_mismatch(
    jpts_ref: List[np.ndarray],
    jpts_other: List[np.ndarray],
) -> float:
    """sum_n ||P_ref^(n) − P_other^(n)||_F / sum_n ||P_ref^(n)||_F"""
    denom = total_jpt_frobenius_norm(jpts_ref)
    if denom < 1e-15:
        return total_jpt_mismatch(jpts_ref, jpts_other)
    return total_jpt_mismatch(jpts_ref, jpts_other) / denom


def max_jpt_recon_discrepancy(
    jpts_a: List[np.ndarray],
    jpts_b: List[np.ndarray],
) -> float:
    """Max normalized Frobenius mismatch between two JPT lists (per channel)."""
    return float(max(
        normalized_jpt_mismatch([a], [b])
        for a, b in zip(jpts_a, jpts_b)
    ))
