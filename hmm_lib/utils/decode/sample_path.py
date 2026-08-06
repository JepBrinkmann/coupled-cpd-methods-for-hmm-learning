"""
Fast Markov sampling helpers for same-time / decode experiments.

``sample_hmm_fast`` uses per-timestep Python loops for emissions; here
emissions are vectorised given the state path.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np

from hmm_lib.core.hmm.model import HMM


def sample_markov_states(
    T: np.ndarray,
    pi: np.ndarray,
    m: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a length-``m`` state path (int64). Sequential in ``t``."""
    T_cum = np.cumsum(T, axis=0)
    pi_cum = np.cumsum(pi)
    states = np.empty(m, dtype=np.int64)
    u = rng.random(m)
    states[0] = int(np.searchsorted(pi_cum, u[0]))
    for t in range(1, m):
        states[t] = int(np.searchsorted(T_cum[:, states[t - 1]], u[t]))
    return states


def emit_given_states(
    O: List[np.ndarray],
    states: np.ndarray,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Vectorised emissions given a state path."""
    m = len(states)
    D = O[0].shape[0]
    out: List[np.ndarray] = []
    for n in range(len(O)):
        cdf = np.cumsum(O[n], axis=0)[:, states]  # (D, m)
        u = rng.random(m)
        sym = np.sum(cdf < u, axis=0, dtype=np.int64)
        out.append(np.minimum(sym, D - 1))
    return out


def sample_hmm_path(
    hmm: HMM,
    m: int,
    rng: Optional[Union[int, np.random.Generator]] = None,
    *,
    return_states: bool = True,
) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
    """
    Sample multichannel observations (and optional true states).

    Faster than ``sample_hmm_fast`` for large ``m`` (vectorised emissions).
    """
    if isinstance(rng, np.random.Generator):
        gen = rng
    else:
        gen = np.random.default_rng(rng)
    states = sample_markov_states(hmm.T, hmm.pi, m, gen)
    obs = emit_given_states(hmm.O, states, gen)
    if return_states:
        return obs, states
    return obs, None
