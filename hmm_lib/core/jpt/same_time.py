"""
Same-time order-N joint across channels:

    M[a_1, …, a_N] = P(Y_t^{(1)}=a_1, …, Y_t^{(N)}=a_N)

Under the shared-state HMM this is a rank-K CPD with factors
``O^{(1)}, …, O^{(N)}`` and weights ``π``.  Materializing ``M`` costs
``D^N`` entries — only for small ``(D, N)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from hmm_lib.core.jpt.tensor import JPTKind


@dataclass(frozen=True)
class SameTimeBudget:
    """Storage / parameter accounting for a dense same-time joint CPD."""

    D: int
    N: int
    K: int
    n_entries: int
    n_cp_params: int
    bytes_f64: int
    max_entries: int
    ok: bool
    reason: str

    def __str__(self) -> str:
        status = "OK" if self.ok else "CANCEL"
        return (
            f"[{status}] D={self.D} N={self.N} K={self.K}  "
            f"entries=D^N={self.n_entries:,}  "
            f"bytes(f64)={self.bytes_f64:,}  "
            f"CP params=N·D·K+K={self.n_cp_params:,}  "
            f"max_entries={self.max_entries:,}"
            + (f"  ({self.reason})" if self.reason else "")
        )


def recommended_samples(
    D: int,
    N: int,
    K: int,
    *,
    c_hist: float = 25.0,
    c_param: float = 200.0,
) -> dict:
    """
    Heuristic sample length ``m`` for dense same-time CPD.

    Two floors (take the max):

    1. **Histogram / Frobenius.** Empirical ``M`` has
       ``E[‖M̂−M‖_F²] ≤ 1/m``.  Rank-``K`` mass is spread over an
       effective support that grows like ``D^N / K`` in the worst case of
       nearly flat components, so take ``m ≳ c_hist · D^N / K``.
    2. **Parameter count.** CP has ``N·D·K + K`` free parameters; take
       ``m ≳ c_param · (N·D·K + K)``.

    For typical ``(D,N)`` in the dense regime, (1) dominates.  This is
    **not** a minimax theorem — just a working rule for the smoke panel.
    Spectral / streaming CP can need far fewer samples than (1).

    ``K < N`` is **not** required.  Need ``K ≤ D`` for full column rank of
    each ``O^{(n)}``; larger ``N`` *helps* unique CPD recovery of larger
    ``K`` (Kruskal-type conditions).
    """
    n_entries = int(D**N)
    n_params = N * D * K + K
    m_hist = int(np.ceil(c_hist * n_entries / max(K, 1)))
    m_param = int(np.ceil(c_param * n_params))
    m = max(m_hist, m_param)
    return {
        "m": m,
        "m_hist": m_hist,
        "m_param": m_param,
        "n_entries": n_entries,
        "n_cp_params": n_params,
        "c_hist": c_hist,
        "c_param": c_param,
        "binding": "hist" if m_hist >= m_param else "param",
    }


def same_time_budget(
    D: int,
    N: int,
    K: int,
    *,
    max_entries: int = 2_000_000,
) -> SameTimeBudget:
    """
    Decide whether a dense ``D^N`` joint is cheap enough to allocate.

    ``max_entries`` defaults to 2e6 (~16 MiB of float64).  CP parameter
    count ``N·D·K + K`` is reported for comparison but does not gate
    allocation (it stays tiny whenever ``D^N`` is allowed).
    """
    if D < 1 or N < 1 or K < 1:
        raise ValueError(f"D, N, K must be ≥ 1; got D={D}, N={N}, K={K}")
    # Overflow-safe entry count
    n_entries = 1
    for _ in range(N):
        n_entries *= D
        if n_entries > max_entries * 4 and n_entries > max_entries:
            # still record the overflowing product if it fits in int; else cap
            break
    try:
        n_entries = int(D**N)
    except OverflowError:
        n_entries = max_entries + 1

    n_cp_params = N * D * K + K
    bytes_f64 = n_entries * 8 if n_entries <= max_entries * 4 else -1
    ok = n_entries <= max_entries
    reason = ""
    if not ok:
        reason = (
            f"D^N={n_entries:,} exceeds max_entries={max_entries:,}; "
            f"refuse dense allocation"
        )
    return SameTimeBudget(
        D=D, N=N, K=K,
        n_entries=n_entries,
        n_cp_params=n_cp_params,
        bytes_f64=n_entries * 8,
        max_entries=max_entries,
        ok=ok,
        reason=reason,
    )


@dataclass
class SameTimeJoint:
    """Dense same-time joint tensor, shape ``(D,) * N``."""

    M: np.ndarray
    kind: JPTKind = JPTKind.EMPIRICAL
    m: Optional[int] = None

    def __post_init__(self):
        if self.M.ndim < 2:
            raise ValueError(
                f"SameTimeJoint needs order ≥ 2; got ndim={self.M.ndim}"
            )
        if len(set(self.M.shape)) != 1:
            raise ValueError(
                f"SameTimeJoint must be cubic in every mode; got {self.M.shape}"
            )

    @property
    def N(self) -> int:
        return int(self.M.ndim)

    @property
    def D(self) -> int:
        return int(self.M.shape[0])

    @property
    def n_entries(self) -> int:
        return int(self.M.size)

    def __repr__(self) -> str:
        return (
            f"SameTimeJoint(N={self.N}, D={self.D}, "
            f"entries={self.n_entries}, kind={self.kind.value}, m={self.m})"
        )


def sample_same_time_joint(
    obs: Sequence[np.ndarray],
    D: int,
    *,
    normalise: bool = True,
    max_entries: int = 2_000_000,
) -> SameTimeJoint:
    """
    Empirical histogram of same-time multi-indices.

    Raises ``MemoryError`` (via budget check) if ``D^N`` exceeds
    ``max_entries``.
    """
    N = len(obs)
    if N < 2:
        raise ValueError("same-time joint needs at least 2 channels")
    m = len(obs[0])
    for n, o in enumerate(obs):
        if len(o) != m:
            raise ValueError(
                f"channel lengths differ: channel 0 has {m}, "
                f"channel {n} has {len(o)}"
            )
    budget = same_time_budget(D, N, K=1, max_entries=max_entries)
    if not budget.ok:
        raise MemoryError(str(budget))

    seqs = [np.asarray(o, dtype=np.int64) for o in obs]
    flat = seqs[0].copy()
    for n in range(1, N):
        flat = flat * D + seqs[n]
    M = np.zeros((D,) * N, dtype=np.float64)
    np.add.at(M.ravel(), flat, 1.0)
    if normalise:
        total = M.sum()
        if total > 0:
            M /= total
    return SameTimeJoint(M=M, kind=JPTKind.EMPIRICAL, m=m)


def analytical_same_time_joint(
    O: Sequence[np.ndarray],
    pi: np.ndarray,
    *,
    max_entries: int = 2_000_000,
) -> SameTimeJoint:
    """
    Population same-time joint from emission matrices and ``π``:

        M[a] = sum_k π_k prod_n O^{(n)}[a_n, k]
    """
    O_list = [np.asarray(o, dtype=np.float64) for o in O]
    N = len(O_list)
    D, K = O_list[0].shape
    for n, On in enumerate(O_list):
        if On.shape != (D, K):
            raise ValueError(
                f"O[{n}] shape {On.shape} != ({D}, {K})"
            )
    pi = np.asarray(pi, dtype=np.float64).reshape(-1)
    if pi.shape != (K,):
        raise ValueError(f"pi shape {pi.shape} != ({K},)")
    budget = same_time_budget(D, N, K, max_entries=max_entries)
    if not budget.ok:
        raise MemoryError(str(budget))

    M = np.zeros((D,) * N, dtype=np.float64)
    for k in range(K):
        # successive outer products
        ak = pi[k] * O_list[0][:, k]
        for n in range(1, N):
            ak = ak[..., None] * O_list[n][:, k].reshape((1,) * n + (D,))
        M += ak
    return SameTimeJoint(M=M, kind=JPTKind.ANALYTICAL, m=None)


def reconstruct_same_time_cp(
    O: Sequence[np.ndarray],
    lam: np.ndarray,
) -> np.ndarray:
    """Rebuild ``sum_k λ_k ⊗_n O^{(n)}_{:k}`` (no budget check; caller sizes)."""
    O_list = [np.asarray(o, dtype=np.float64) for o in O]
    lam = np.asarray(lam, dtype=np.float64).reshape(-1)
    N = len(O_list)
    D, K = O_list[0].shape
    M = np.zeros((D,) * N, dtype=np.float64)
    for k in range(K):
        ak = lam[k] * O_list[0][:, k]
        for n in range(1, N):
            ak = ak[..., None] * O_list[n][:, k].reshape((1,) * n + (D,))
        M += ak
    return M


def stream_same_time_joint_stationary(
    O: Sequence[np.ndarray],
    pi: np.ndarray,
    m: int,
    *,
    chunk: int = 2_000_000,
    rng: Optional[np.random.Generator | int] = None,
    max_entries: int = 2_000_000,
    normalise: bool = True,
) -> SameTimeJoint:
    """
    Empirical same-time joint by **i.i.d. stationary** draws — no full
    Markov path, no ``N·m`` observation storage.

    Under stationarity the same-time law is exactly

        X ~ π,   Y^{(n)} | X ~ O^{(n)}_{:X},

    so a length-``m`` HMM path and ``m`` i.i.d. mixture draws give the
    **same** expectation for ``M``.  Chunked sampling keeps peak RAM at
    ``O(D^N + chunk)`` instead of ``O(N m)``.
    """
    if isinstance(rng, np.random.Generator):
        gen = rng
    else:
        gen = np.random.default_rng(rng)

    O_list = [np.asarray(o, dtype=np.float64) for o in O]
    pi = np.asarray(pi, dtype=np.float64).reshape(-1)
    N = len(O_list)
    D, K = O_list[0].shape
    if pi.shape != (K,):
        raise ValueError(f"pi shape {pi.shape} != ({K},)")
    budget = same_time_budget(D, N, K, max_entries=max_entries)
    if not budget.ok:
        raise MemoryError(str(budget))
    if m < 1:
        raise ValueError(f"m must be ≥ 1; got {m}")
    chunk = max(int(chunk), 1)

    # Column CDF per channel for vectorised sampling
    O_cdf = [np.cumsum(On, axis=0) for On in O_list]  # (D, K) each
    M = np.zeros((D,) * N, dtype=np.float64)
    remaining = int(m)
    while remaining > 0:
        b = min(chunk, remaining)
        states = gen.choice(K, size=b, p=pi)
        flat = None
        u_all = gen.random((N, b))
        for n in range(N):
            # CDF columns for each sample's state: (D, b)
            cdf = O_cdf[n][:, states]
            # First index where CDF >= u  (along symbol axis)
            sym = np.sum(cdf < u_all[n], axis=0, dtype=np.int64)
            sym = np.minimum(sym, D - 1)
            flat = sym if flat is None else flat * D + sym
        np.add.at(M.ravel(), flat, 1.0)
        remaining -= b

    if normalise:
        total = M.sum()
        if total > 0:
            M /= total
    return SameTimeJoint(M=M, kind=JPTKind.EMPIRICAL, m=int(m))


def memory_report(D: int, N: int, K: int, m: int) -> str:
    """Human-readable memory notes for dense same-time CPD experiments."""
    n_entries = int(D**N)
    bytes_M = n_entries * 8
    bytes_obs_full = N * m * 4  # int32 sequences if stored
    bytes_cp = (N * D * K + K) * 8
    return (
        f"memory: M dense = {bytes_M/1e6:.2f} MB (D^N={n_entries:,}); "
        f"CP factors ≈ {bytes_cp/1e3:.1f} KB; "
        f"full obs store would be {bytes_obs_full/1e9:.2f} GB — "
        f"use stream_same_time_joint_stationary to avoid that"
    )
