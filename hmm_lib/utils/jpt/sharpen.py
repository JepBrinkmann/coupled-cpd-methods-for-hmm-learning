"""
hmm_lib.utils.jpt.sharpen
-------------------------
Post-process empirical JPTs to **restore peakedness** lost under additive
observation noise (noise flattens / uniformises the tensor; Dirichlet
smoothing in ``jpt_smoothing`` does the same — these ops go the other way).

All ops return a non-negative tensor renormalised to a PMF (sum 1).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from hmm_lib.core.jpt import unfold
from hmm_lib.utils.cpd.ops import als_update, cpd_reconstruct_lambda


def _as_pmf(P: np.ndarray) -> np.ndarray:
    P = np.maximum(np.asarray(P, dtype=float), 0.0)
    s = float(P.sum())
    if s <= 0:
        D = P.shape[0]
        return np.full_like(P, 1.0 / (D ** 3))
    return P / s


def power_sharpen(P: np.ndarray, gamma: float = 2.0) -> np.ndarray:
    """
    Entrywise power map ``P ↦ P^γ / ‖P^γ‖₁`` with ``γ > 1``.

    Amplifies large cells relative to the diffuse floor.
    """
    g = max(float(gamma), 1.0)
    return _as_pmf(np.asarray(P, dtype=float) ** g)


def background_subtract(
    P: np.ndarray,
    level: Optional[float] = None,
    level_frac: float = 1.0,
) -> np.ndarray:
    """
    Subtract a uniform background, then renormalise.

    Default level is ``level_frac / D³`` (full uniform cell mass when
    ``level_frac=1``).  Cells that go non-positive are clipped to 0.
    """
    P = np.asarray(P, dtype=float)
    D = P.shape[0]
    if level is None:
        level = float(level_frac) / float(D ** 3)
    return _as_pmf(P - float(level))


def soft_threshold(
    P: np.ndarray,
    frac_of_max: float = 0.02,
) -> np.ndarray:
    """
    Zero cells below ``frac_of_max * max(P)``, keep the rest, renormalise.

    Removes the diffuse low-mass carpet that additive noise fills in.
    """
    P = np.asarray(P, dtype=float)
    thr = float(frac_of_max) * float(np.max(P))
    return _as_pmf(np.where(P >= thr, P, 0.0))


def entropy_sharpen(P: np.ndarray, target_frac: float = 0.5) -> np.ndarray:
    """
    Raise ``P`` to a power chosen so that Shannon entropy is reduced toward
    ``target_frac`` of the raw entropy (binary search on γ ∈ [1, 8]).

    Adapts sharpening strength to how flat the empirical tensor already is.
    """
    P = _as_pmf(P)
    flat = P.ravel()
    flat = flat[flat > 0]
    H0 = float(-np.sum(flat * np.log(flat)))
    H_target = float(target_frac) * H0
    if H0 <= 0 or target_frac >= 1.0:
        return P.copy()

    def entropy_of_power(gamma: float) -> float:
        Q = _as_pmf(P ** gamma).ravel()
        Q = Q[Q > 0]
        return float(-np.sum(Q * np.log(Q)))

    lo, hi = 1.0, 8.0
    if entropy_of_power(hi) > H_target:
        return power_sharpen(P, gamma=hi)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if entropy_of_power(mid) > H_target:
            lo = mid
        else:
            hi = mid
    return power_sharpen(P, gamma=0.5 * (lo + hi))


def cp_project(
    P: np.ndarray,
    K: int,
    *,
    n_iter: int = 25,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Project onto a non-negative rank-``K`` CP model (ALS), then PMF-normalise.

    Uses the HMM-relevant low-rank structure as a denoiser / sharpener.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    P = np.asarray(P, dtype=float)
    D = P.shape[0]
    K = int(K)
    A = np.abs(rng.normal(size=(D, K))) + 1e-3
    B = np.abs(rng.normal(size=(D, K))) + 1e-3
    C = np.abs(rng.normal(size=(D, K))) + 1e-3

    U1, U2, U3 = unfold(P, 0), unfold(P, 1), unfold(P, 2)
    for _ in range(int(n_iter)):
        A = np.maximum(als_update(U1, B, C), 0.0)
        B = np.maximum(als_update(U2, A, C), 0.0)
        C = np.maximum(als_update(U3, A, B), 0.0)
        # Keep scales from blowing up: normalise each factor's Frobenius.
        for M in (A, B, C):
            nrm = float(np.linalg.norm(M))
            if nrm > 0:
                M /= nrm

    lam = np.ones(K)
    P_hat = cpd_reconstruct_lambda(A, B, C, lam)
    return _as_pmf(P_hat)


# Registry for experiments / CLI.
TENSOR_METHODS = {
    "power": lambda P, **kw: power_sharpen(P, gamma=kw.get("gamma", 2.0)),
    "entropy": lambda P, **kw: entropy_sharpen(
        P, target_frac=kw.get("target_frac", 0.5),
    ),
    "bg_sub": lambda P, **kw: background_subtract(
        P, level_frac=kw.get("level_frac", 1.0),
    ),
    "thresh": lambda P, **kw: soft_threshold(
        P, frac_of_max=kw.get("frac_of_max", 0.02),
    ),
    "cp_proj": lambda P, **kw: cp_project(
        P, K=int(kw["K"]), n_iter=int(kw.get("n_iter", 25)),
        rng=kw.get("rng"),
    ),
}
