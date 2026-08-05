"""Disk cache for HMM + empirical JPTs (optional raw sequences).

Layout (default root ``tests/output/data/jpt_cache``)::

    K{K}_D{D}_N{N}_eps{ε}_spread{s}/
        m{m}_seed{seed}.npz

Each ``.npz`` stores::

    T      (K, K)           ground-truth transitions
    pi     (K,)             ground-truth initial distribution
    O      (N, D, K)        stacked emission matrices
    jpts   (N, D, D, D)     empirical joint probability tensors
    K, D, N, m              int scalars
    epsilon, emission_spread, seed
    has_data                0/1
    data_0 … data_{N-1}     optional int sequences of length ``m``

The cache key is ``(K, D, N, m, epsilon, emission_spread, seed)``.  That is
exactly the argument set of :func:`tests.common.sweep_common.make_problem`,
because ``HMM.random`` and sampling are fully determined by those values.

``make_problem(..., force_regenerate=True)`` (CLI: ``--force-regenerate-jpts``)
skips the read and always resamples, then overwrites the NPZ.  Use that when
wall-time must include generation (CPD vs BW on ``sweep_emissions`` /
``sweep_samples``).  ``use_cache=False`` (``--no-jpt-cache``) disables both
read and write.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from hmm_lib.core.hmm import HMM

def _default_jpt_cache_dir() -> Path:
    """Absolute ``tests/output/data/jpt_cache`` (independent of CWD)."""
    return Path(__file__).resolve().parents[1] / "output" / "data" / "jpt_cache"


DEFAULT_JPT_CACHE_DIR = _default_jpt_cache_dir()


def _fmt_float(x: float) -> str:
    """Stable filename token for a float (0.1 → '0p1', 2.0 → '2')."""
    s = f"{float(x):.12g}"
    return s.replace("-", "m").replace(".", "p")


def problem_cache_key(
    *,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float,
    emission_spread: float,
    seed: int,
) -> str:
    """Human-readable relative key (dir / file stem)."""
    folder = (
        f"K{int(K)}_D{int(D)}_N{int(N)}"
        f"_eps{_fmt_float(epsilon)}_spread{_fmt_float(emission_spread)}"
    )
    fname = f"m{int(m)}_seed{int(seed)}"
    return f"{folder}/{fname}"


def problem_cache_path(
    *,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float,
    emission_spread: float,
    seed: int,
    cache_dir: Optional[os.PathLike | str] = None,
) -> Path:
    root = Path(cache_dir) if cache_dir is not None else DEFAULT_JPT_CACHE_DIR
    return root / f"{problem_cache_key(K=K, D=D, N=N, m=m, epsilon=epsilon, emission_spread=emission_spread, seed=seed)}.npz"


def save_problem(
    path: Path,
    hmm: HMM,
    jpts: List[np.ndarray],
    data: Optional[List[np.ndarray]] = None,
    *,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float,
    emission_spread: float,
    seed: int,
) -> Path:
    """Write HMM + JPTs (+ optional sequences) to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "T": np.asarray(hmm.T, dtype=np.float64),
        "pi": np.asarray(hmm.pi, dtype=np.float64),
        "O": np.stack([np.asarray(On, dtype=np.float64) for On in hmm.O], axis=0),
        "jpts": np.stack([np.asarray(P, dtype=np.float64) for P in jpts], axis=0),
        "K": np.int64(K),
        "D": np.int64(D),
        "N": np.int64(N),
        "m": np.int64(m),
        "epsilon": np.float64(epsilon),
        "emission_spread": np.float64(emission_spread),
        "seed": np.int64(seed),
        "has_data": np.int64(1 if data is not None else 0),
    }
    if data is not None:
        if len(data) != N:
            raise ValueError(f"data has {len(data)} channels, expected N={N}")
        for i, seq in enumerate(data):
            payload[f"data_{i}"] = np.asarray(seq)
    np.savez_compressed(path, **payload)
    return path


def load_problem(
    path: Path,
) -> Tuple[HMM, List[np.ndarray], Optional[List[np.ndarray]]]:
    """Load ``(hmm, jpts, data_or_None)`` from a cache ``.npz``."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        T = np.asarray(z["T"], dtype=np.float64)
        pi = np.asarray(z["pi"], dtype=np.float64)
        O_stack = np.asarray(z["O"], dtype=np.float64)
        jpt_stack = np.asarray(z["jpts"], dtype=np.float64)
        N = int(z["N"])
        has_data = bool(int(z["has_data"]))
        O = [O_stack[n] for n in range(N)]
        jpts = [jpt_stack[n] for n in range(N)]
        data = None
        if has_data:
            data = [np.asarray(z[f"data_{n}"]) for n in range(N)]
    hmm = HMM(T=T, O=O, pi=pi)
    return hmm, jpts, data


def cache_has_problem(
    *,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float,
    emission_spread: float,
    seed: int,
    cache_dir: Optional[os.PathLike | str] = None,
    require_data: bool = False,
) -> bool:
    path = problem_cache_path(
        K=K, D=D, N=N, m=m, epsilon=epsilon,
        emission_spread=emission_spread, seed=seed, cache_dir=cache_dir,
    )
    if not path.is_file():
        return False
    if not require_data:
        return True
    with np.load(path, allow_pickle=False) as z:
        return bool(int(z["has_data"]))
