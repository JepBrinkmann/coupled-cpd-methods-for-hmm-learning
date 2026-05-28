"""
hmm_lib.utils.jpt_smoothing
---------------------------
Optional Dirichlet smoothing for empirical JPTs (pseudo-count util).
"""

from __future__ import annotations

from typing import List

import numpy as np


def dirichlet_smooth_jpts(
    jpts: List[np.ndarray],
    alpha: float = 0.0,
) -> List[np.ndarray]:
    """
    Apply symmetric Dirichlet smoothing to empirical JPTs.

    ``P_smooth = (1 - alpha) * P_emp + alpha / D^3`` so each cell receives
    a uniform pseudo-count when ``alpha > 0``.  Returns a copy; ``alpha=0``
    is a no-op.

    Intended as an optional preprocessing step before CPD fitting when
    ``m`` is small or emission overlap is high.
    """
    if alpha <= 0.0:
        return [P.copy() for P in jpts]
    out: List[np.ndarray] = []
    for P in jpts:
        D = P.shape[0]
        uniform = 1.0 / (D ** 3)
        out.append((1.0 - alpha) * P + alpha * uniform)
    return out
