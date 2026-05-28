"""
hmm_lib.core.jpt
----------------
Joint Probability Tensor (JPT) construction from observed sequences.

A third-order JPT P has entries:

    P[a, b, c] = P(y_{t-1} = a,  y_t = b,  y_{t+1} = c)

estimated empirically as the normalised count of consecutive triplets
(y_{t-1}, y_t, y_{t+1}) in a length-m sequence.
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional


def make_jpt(
    data: List[np.ndarray],
    D: int,
    normalise: bool = True,
) -> List[np.ndarray]:
    """
    Build empirical JPTs from multivariate observation data.

    Parameters
    ----------
    data : list of N arrays, each shape (m,)
        Discrete observations (integers in [0, D-1]) per channel.
    D : int
        Alphabet size.
    normalise : bool
        If True, each JPT sums to 1.  If False, return raw counts.

    Returns
    -------
    jpts : list of N np.ndarray, each shape (D, D, D)
    """
    jpts = []
    for obs in data:
        jpts.append(_make_jpt_single(obs, D, normalise))
    return jpts


def make_jpt_single(
    obs: np.ndarray,
    D: int,
    normalise: bool = True,
) -> np.ndarray:
    """Build a single JPT from one observation channel."""
    return _make_jpt_single(obs, D, normalise)


def _make_jpt_single(
    obs: np.ndarray,
    D: int,
    normalise: bool,
) -> np.ndarray:
    """
    Internal: build a D×D×D JPT from a 1-D integer sequence.

    Uses np.add.at for speed — avoids explicit Python loops over m.
    """
    m = len(obs)
    if m < 3:
        raise ValueError(f"Sequence length {m} is too short; need at least 3.")

    P = np.zeros((D, D, D), dtype=np.float64)

    a = obs[:-2].astype(int)   # y_{t-1}
    b = obs[1:-1].astype(int)  # y_t
    c = obs[2:].astype(int)    # y_{t+1}

    # Vectorised accumulation using flat indices
    flat_idx = a * D * D + b * D + c
    np.add.at(P.ravel(), flat_idx, 1.0)

    if normalise:
        total = P.sum()
        if total > 0:
            P /= total

    return P


def jpt_from_hmm(hmm, n: int = 0) -> np.ndarray:
    """
    Convenience wrapper: return the analytical JPT for channel n.
    Delegates to HMM.true_jpt.
    """
    return hmm.true_jpt(n)


def stack_jpts(jpts: List[np.ndarray]) -> np.ndarray:
    """
    Stack a list of N JPTs into a single (N, D, D, D) array.
    """
    return np.stack(jpts, axis=0)


def unfold(P: np.ndarray, mode: int) -> np.ndarray:
    """
    Mode-n matricisation of a 3-way tensor P of shape (D, D, D).

    Mode indexing follows the convention in Kolda & Bader (2009):
        mode=0 → rows are mode-1 fibres  (shape: D × D²)
        mode=1 → rows are mode-2 fibres
        mode=2 → rows are mode-3 fibres

    Parameters
    ----------
    P    : np.ndarray, shape (D, D, D)
    mode : int, 0, 1, or 2

    Returns
    -------
    P_n  : np.ndarray, shape (D, D²)
    """
    return np.reshape(
        np.moveaxis(P, mode, 0),
        (P.shape[mode], -1),
    )
