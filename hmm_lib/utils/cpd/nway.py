"""
Order-N weighted CP-ALS for same-time cross-channel joints.

Model
-----
``M ≈ sum_k λ_k ⊗_n O^{(n)}_{:k}`` with column-stochastic ``O^{(n)}`` and
``λ ≈ π`` on the probability simplex.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

import numpy as np

from hmm_lib.utils.math import khatri_rao, proj_col_stochastic, proj_simplex


def unfold_n(M: np.ndarray, mode: int) -> np.ndarray:
    """Mode-``mode`` matricisation (Kolda–Bader); shape ``(D_mode, ∏_{i≠mode} D_i)``."""
    return np.reshape(np.moveaxis(M, mode, 0), (M.shape[mode], -1))


def khatri_rao_except(factors: Sequence[np.ndarray], skip: int) -> np.ndarray:
    """
    Khatri–Rao of all factors except ``skip``, ordered so the highest mode
    index varies fastest (matches ``unfold_n`` C-order trailing axes).
    """
    rest = [factors[i] for i in range(len(factors)) if i != skip]
    if not rest:
        raise ValueError("need at least one other factor")
    kr = rest[-1]
    for F in reversed(rest[:-1]):
        kr = khatri_rao(F, kr)
    return kr


def _hadamard_grams(factors: Sequence[np.ndarray], skip: int) -> np.ndarray:
    K = factors[0].shape[1]
    G = np.ones((K, K), dtype=np.float64)
    for i, F in enumerate(factors):
        if i == skip:
            continue
        G *= F.T @ F
    return G


@dataclass
class SameTimeCPDResult:
    O: List[np.ndarray]
    pi: np.ndarray
    rec_error: float
    n_iter: int
    history: List[float] = field(default_factory=list)


def fit_same_time_cpd(
    M: np.ndarray,
    K: int,
    *,
    max_iter: int = 80,
    tol: float = 1e-8,
    n_inits: int = 3,
    rng: Optional[Union[int, np.random.Generator]] = None,
    project: str = "exact",
) -> SameTimeCPDResult:
    """
    Weighted CP-ALS on an order-N tensor ``M``.

    Parameters
    ----------
    M : ndarray, shape ``(D,) * N``
    K : rank
    project : ``"exact"`` (Euclidean simplex; default) or ``"abs"`` (fast)
    n_inits : independent random restarts; best reconstruction wins
    """
    if isinstance(rng, np.random.Generator):
        gen = rng
    else:
        gen = np.random.default_rng(rng)

    N = M.ndim
    D = M.shape[0]
    if any(s != D for s in M.shape):
        raise ValueError(f"M must be cubic; got {M.shape}")
    if K < 1:
        raise ValueError(f"K must be ≥ 1; got {K}")

    proj = proj_col_stochastic if project == "abs" else (
        lambda X: np.column_stack(
            [proj_simplex(X[:, k]) for k in range(X.shape[1])]
        )
    )

    best: Optional[SameTimeCPDResult] = None
    M_norm = float(np.linalg.norm(M))
    M_norm = max(M_norm, 1e-15)

    for _init in range(n_inits):
        factors = [proj(gen.random((D, K))) for _ in range(N)]
        lam = proj_simplex(gen.random(K))
        hist: List[float] = []
        prev = np.inf

        for it in range(max_iter):
            for n in range(N):
                Pun = unfold_n(M, n)
                KR = khatri_rao_except(factors, n)
                # M_(n) ≈ O_n @ diag(λ) @ KR.T
                KR_w = KR * lam[np.newaxis, :]
                G = _hadamard_grams(factors, n) * np.outer(lam, lam)
                rhs = Pun @ KR_w
                On = rhs @ np.linalg.pinv(G)
                factors[n] = proj(On)

            # λ update given fixed factors (LS in K dimensions)
            Gλ = np.ones((K, K), dtype=np.float64)
            rhsλ = np.zeros(K, dtype=np.float64)
            for k in range(K):
                T = M
                for n in range(N):
                    T = np.tensordot(T, factors[n][:, k], axes=([0], [0]))
                rhsλ[k] = float(T)
            for k in range(K):
                for kp in range(K):
                    g = 1.0
                    for n in range(N):
                        g *= float(factors[n][:, k] @ factors[n][:, kp])
                    Gλ[k, kp] = g
            lam = np.linalg.pinv(Gλ) @ rhsλ
            lam = proj_simplex(np.maximum(lam, 0.0))

            # reconstruction error
            rec = np.zeros_like(M)
            for k in range(K):
                ak = lam[k] * factors[0][:, k]
                for n in range(1, N):
                    ak = ak[..., None] * factors[n][:, k].reshape(
                        (1,) * n + (D,)
                    )
                rec += ak
            err = float(np.linalg.norm(M - rec) / M_norm)
            hist.append(err)
            if abs(prev - err) < tol:
                break
            prev = err

        result = SameTimeCPDResult(
            O=[F.copy() for F in factors],
            pi=lam.copy(),
            rec_error=hist[-1] if hist else np.inf,
            n_iter=len(hist),
            history=hist,
        )
        if best is None or result.rec_error < best.rec_error:
            best = result

    assert best is not None
    return best
