"""
Consensus MAP state decoding and transition counting.

Given aligned emission matrices ``O^{(n)}`` and stationary ``π``, each time
``t`` is decoded independently as the mixture posterior MAP

    x̂_t = argmax_k  π_k ∏_n O^{(n)}(Y_t^{(n)} | k)

(product consensus across channels, weighted by ``π``).  Hard majority
vote is avoided — even ``N`` does not create ties beyond floating-point
equality of the posterior scores.

Transitions are then counted from consecutive ``x̂_t`` and column-normalised
to form ``T̂``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from hmm_lib.utils.math import proj_col_stochastic


def consensus_log_scores(
    obs: Sequence[np.ndarray],
    O: Sequence[np.ndarray],
    pi: np.ndarray,
) -> np.ndarray:
    """
    Log unnormalised posterior scores, shape ``(m, K)``.

        score[t, k] = log π_k + ∑_n log O^{(n)}[y_t^{(n)}, k]
    """
    O_list = [np.asarray(o, dtype=np.float64) for o in O]
    pi = np.asarray(pi, dtype=np.float64).reshape(-1)
    N = len(O_list)
    if len(obs) != N:
        raise ValueError(f"obs has {len(obs)} channels, O has {N}")
    m = len(obs[0])
    K = O_list[0].shape[1]
    for n, o in enumerate(obs):
        if len(o) != m:
            raise ValueError("channel lengths differ")
        if O_list[n].shape[1] != K:
            raise ValueError("O columns (K) disagree")

    log_pi = np.log(np.maximum(pi, 1e-300))
    scores = np.broadcast_to(log_pi, (m, K)).copy()
    for n in range(N):
        On = O_list[n]
        yn = np.asarray(obs[n], dtype=np.int64)
        # On[yn, :] → (m, K)
        scores += np.log(np.maximum(On[yn, :], 1e-300))
    return scores


def decode_consensus_map(
    obs: Sequence[np.ndarray],
    O: Sequence[np.ndarray],
    pi: np.ndarray,
) -> np.ndarray:
    """Hard MAP state path ``x̂`` of shape ``(m,)`` (int64)."""
    scores = consensus_log_scores(obs, O, pi)
    return np.argmax(scores, axis=1).astype(np.int64)


def count_transitions(
    states: np.ndarray,
    K: int,
    *,
    prior: float = 0.0,
) -> np.ndarray:
    """
    Column-stochastic ``T`` from consecutive state pairs.

    ``T[j, i] ≈ P(X_{t+1}=j | X_t=i)``  (column-stochastic convention).
    """
    states = np.asarray(states, dtype=np.int64)
    if states.ndim != 1 or len(states) < 2:
        raise ValueError("need a 1-D state path of length ≥ 2")
    counts = np.full((K, K), float(prior), dtype=np.float64)
    src = states[:-1]
    dst = states[1:]
    np.add.at(counts, (dst, src), 1.0)
    return proj_col_stochastic(counts)


@dataclass
class DecodeCountResult:
    """Output of consensus decode + transition counting."""

    T: np.ndarray
    O: List[np.ndarray]
    pi: np.ndarray
    states_hat: Optional[np.ndarray] = None
    n_tied: int = 0  # timesteps where top-2 scores were equal (rare)


def decode_and_count_T(
    obs: Sequence[np.ndarray],
    O: Sequence[np.ndarray],
    pi: np.ndarray,
    *,
    return_states: bool = True,
    transition_prior: float = 0.0,
    chunk: Optional[int] = None,
) -> DecodeCountResult:
    """
    Decode full sequences and count transitions.

    Parameters
    ----------
    return_states
        If True, keep ``states_hat`` for comparison to the true path.
        If False, only ``T`` is retained (saves the ``(m,)`` int array).
    chunk
        If set (or auto when ``m`` is large and ``return_states`` is False),
        decode in blocks to avoid an ``(m, K)`` score matrix.
    """
    O_list = [np.asarray(o, dtype=np.float64) for o in O]
    pi = np.asarray(pi, dtype=np.float64).reshape(-1)
    K = O_list[0].shape[1]
    m = len(obs[0])

    # Auto-chunk when scores (m,K) would be huge and we don't need the path
    if chunk is None and (not return_states) and m >= 5_000_000:
        chunk = 2_000_000

    if chunk is None:
        scores = consensus_log_scores(obs, O_list, pi)
        part = np.partition(scores, -2, axis=1)
        n_tied = int(np.sum(np.isclose(part[:, -1], part[:, -2])))
        states = np.argmax(scores, axis=1).astype(np.int64)
        T = count_transitions(states, K, prior=transition_prior)
        return DecodeCountResult(
            T=T,
            O=O_list,
            pi=pi.copy(),
            states_hat=states if return_states else None,
            n_tied=n_tied,
        )

    # Chunked decode / count (optionally assemble full path)
    counts = np.full((K, K), float(transition_prior), dtype=np.float64)
    n_tied = 0
    prev_hat: Optional[int] = None
    states_out = np.empty(m, dtype=np.int64) if return_states else None
    for start in range(0, m, int(chunk)):
        stop = min(start + int(chunk), m)
        obs_c = [np.asarray(o[start:stop]) for o in obs]
        scores = consensus_log_scores(obs_c, O_list, pi)
        part = np.partition(scores, -2, axis=1)
        n_tied += int(np.sum(np.isclose(part[:, -1], part[:, -2])))
        hat = np.argmax(scores, axis=1).astype(np.int64)
        if states_out is not None:
            states_out[start:stop] = hat
        if prev_hat is not None and len(hat) > 0:
            counts[hat[0], prev_hat] += 1.0
        if len(hat) >= 2:
            np.add.at(counts, (hat[1:], hat[:-1]), 1.0)
        prev_hat = int(hat[-1]) if len(hat) else prev_hat
    T = proj_col_stochastic(counts)
    return DecodeCountResult(
        T=T,
        O=O_list,
        pi=pi.copy(),
        states_hat=states_out,
        n_tied=n_tied,
    )


def stream_decode_and_count_T(
    sample_chunk_fn,
    O: Sequence[np.ndarray],
    pi: np.ndarray,
    m: int,
    *,
    chunk: int = 2_000_000,
    transition_prior: float = 0.0,
) -> DecodeCountResult:
    """
    Stream observation chunks through consensus MAP and accumulate ``T``.

    ``sample_chunk_fn(b, state0) -> (obs_list, states_true_or_None, state_last)``
    must return ``b`` observations (and optionally true states).  Chunk
    boundaries carry the last decoded state so transitions are not dropped.

    Does **not** return ``states_hat`` (by design — use
    ``decode_and_count_T(..., return_states=True)`` for that).
    """
    O_list = [np.asarray(o, dtype=np.float64) for o in O]
    pi = np.asarray(pi, dtype=np.float64).reshape(-1)
    K = pi.shape[0]
    counts = np.full((K, K), float(transition_prior), dtype=np.float64)
    remaining = int(m)
    prev_hat: Optional[int] = None
    state0 = None
    n_tied = 0
    while remaining > 0:
        b = min(int(chunk), remaining)
        obs, _true, state0 = sample_chunk_fn(b, state0)
        scores = consensus_log_scores(obs, O_list, pi)
        part = np.partition(scores, -2, axis=1)
        n_tied += int(np.sum(np.isclose(part[:, -1], part[:, -2])))
        hat = np.argmax(scores, axis=1).astype(np.int64)
        if prev_hat is not None and len(hat) > 0:
            counts[hat[0], prev_hat] += 1.0
        if len(hat) >= 2:
            np.add.at(counts, (hat[1:], hat[:-1]), 1.0)
        prev_hat = int(hat[-1]) if len(hat) else prev_hat
        remaining -= b
    T = proj_col_stochastic(counts)
    return DecodeCountResult(
        T=T, O=O_list, pi=pi.copy(), states_hat=None, n_tied=n_tied,
    )


def state_path_accuracy(
    states_true: np.ndarray,
    states_hat: np.ndarray,
    perm: Optional[np.ndarray] = None,
) -> dict:
    """
    Compare decoded path to ground truth.

    ``perm`` is the joint emission permutation with
    ``O_hat[:, perm]`` aligned to ``O_true`` (same as
    ``find_best_permutation_joint_emission_brute``).  Hat label
    ``s`` therefore corresponds to true label ``inv[s]`` where
    ``inv[perm[k]] = k``.
    """
    s_true = np.asarray(states_true, dtype=np.int64)
    s_hat = np.asarray(states_hat, dtype=np.int64)
    if s_true.shape != s_hat.shape:
        raise ValueError("state path shapes differ")
    if perm is not None:
        perm = np.asarray(perm, dtype=np.int64)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(len(perm), dtype=np.int64)
        s_al = inv[s_hat]
    else:
        s_al = s_hat
    acc = float(np.mean(s_al == s_true))
    return {
        "accuracy": acc,
        "n_mismatch": int(np.sum(s_al != s_true)),
        "m": int(len(s_true)),
    }
