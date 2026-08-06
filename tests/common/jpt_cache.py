"""Disk cache for HMM + empirical JPTs + optional sequences / same-time joint.

Layout (default root ``tests/output/data/jpt_cache``)::

    K{K}_D{D}_N{N}_eps{ε}_spread{s}/
        m{m}_seed{seed}.npz              # HMM + temporal JPTs (always small)
        m{m}_seed{seed}_data.npz         # optional sequences (sidecar when large)
        m{m}_seed{seed}_same_time.npz    # optional dense same-time joint M

Each problem ``.npz`` stores::

    T      (K, K)           ground-truth transitions
    pi     (K,)             ground-truth initial distribution
    O      (N, D, K)        stacked emission matrices
    jpts   (N, D, D, D)     empirical joint probability tensors
    K, D, N, m              int scalars
    epsilon, emission_spread, seed
    has_data                0/1
    jpt_elapsed_s
    data_0 … data_{N-1}     optional (legacy / small-m inline sequences)

Same-time sidecar stores::

    M      (D,) * N         empirical same-time joint
    (+ matching K,D,N,m,ε,spread,seed metadata)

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

# Inline sequences into the problem NPZ below this many total symbols (m·N);
# above it, use an uncompressed ``*_data.npz`` sidecar for faster crash-safe writes.
_INLINE_DATA_SYMBOLS = 5_000_000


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


def problem_data_path(problem_path: os.PathLike | str) -> Path:
    """Sidecar path for large observation sequences."""
    p = Path(problem_path)
    return p.with_name(f"{p.stem}_data.npz")


def same_time_cache_path(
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
    key = problem_cache_key(
        K=K, D=D, N=N, m=m, epsilon=epsilon,
        emission_spread=emission_spread, seed=seed,
    )
    return root / f"{key}_same_time.npz"


def _core_payload(
    hmm: HMM,
    jpts: List[np.ndarray],
    *,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float,
    emission_spread: float,
    seed: int,
    jpt_elapsed_s: float,
    has_data: bool,
) -> dict:
    return {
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
        "has_data": np.int64(1 if has_data else 0),
        "jpt_elapsed_s": np.float64(jpt_elapsed_s),
    }


def _pack_sequences(data: List[np.ndarray], D: int) -> dict:
    dtype = np.uint8 if int(D) <= 256 else np.int32
    return {f"data_{i}": np.asarray(seq, dtype=dtype) for i, seq in enumerate(data)}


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
    jpt_elapsed_s: float = 0.0,
) -> Path:
    """Write HMM + JPTs (+ optional sequences) to ``path``.

    Writes the small HMM/JPT core first so a crash during sequence I/O still
    leaves a usable JPT cache.  Large sequences go to ``*_data.npz``
    uncompressed; small ones stay inline (legacy-compatible).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data_path = problem_data_path(path)

    # 1) Always persist JPTs immediately (tiny write).
    core = _core_payload(
        hmm, jpts,
        K=K, D=D, N=N, m=m, epsilon=epsilon,
        emission_spread=emission_spread, seed=seed,
        jpt_elapsed_s=jpt_elapsed_s, has_data=False,
    )
    np.savez_compressed(path, **core)

    if data is None:
        if data_path.is_file():
            data_path.unlink()
        return path

    if len(data) != N:
        raise ValueError(f"data has {len(data)} channels, expected N={N}")

    packed = _pack_sequences(data, D)
    n_symbols = int(m) * int(N)
    if n_symbols >= _INLINE_DATA_SYMBOLS:
        # Fast uncompressed sidecar — crash-safe after core is already on disk.
        np.savez(data_path, **packed)
        core["has_data"] = np.int64(1)
        np.savez_compressed(path, **core)
    else:
        if data_path.is_file():
            data_path.unlink()
        core.update(packed)
        core["has_data"] = np.int64(1)
        np.savez_compressed(path, **core)
    return path


def _load_sequences_from_npz(z, N: int) -> Optional[List[np.ndarray]]:
    keys = [f"data_{n}" for n in range(N)]
    if not all(k in z for k in keys):
        return None
    return [np.asarray(z[k]) for k in keys]


def load_problem(
    path: Path,
) -> Tuple[HMM, List[np.ndarray], Optional[List[np.ndarray]], float]:
    """Load ``(hmm, jpts, data_or_None, jpt_elapsed_s)`` from a cache ``.npz``."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        T = np.asarray(z["T"], dtype=np.float64)
        pi = np.asarray(z["pi"], dtype=np.float64)
        O_stack = np.asarray(z["O"], dtype=np.float64)
        jpt_stack = np.asarray(z["jpts"], dtype=np.float64)
        N = int(z["N"])
        has_data = bool(int(z["has_data"]))
        jpt_elapsed_s = float(z["jpt_elapsed_s"]) if "jpt_elapsed_s" in z else 0.0
        O = [O_stack[n] for n in range(N)]
        jpts = [jpt_stack[n] for n in range(N)]
        data = _load_sequences_from_npz(z, N) if has_data else None

    if has_data and data is None:
        side = problem_data_path(path)
        if side.is_file():
            with np.load(side, allow_pickle=False) as zd:
                data = _load_sequences_from_npz(zd, N)

    hmm = HMM(T=T, O=O, pi=pi)
    return hmm, jpts, data, jpt_elapsed_s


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
        if not bool(int(z["has_data"])):
            return False
        N_z = int(z["N"])
        if _load_sequences_from_npz(z, N_z) is not None:
            return True
    return problem_data_path(path).is_file()


def save_same_time(
    path: Path,
    M: np.ndarray,
    *,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float,
    emission_spread: float,
    seed: int,
) -> Path:
    """Persist dense same-time joint ``M`` (shape ``(D,)*N``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    M = np.asarray(M, dtype=np.float64)
    if M.shape != (D,) * N:
        raise ValueError(
            f"same-time M shape {M.shape} != expected {(D,) * N}"
        )
    payload = {
        "M": M,
        "K": np.int64(K),
        "D": np.int64(D),
        "N": np.int64(N),
        "m": np.int64(m),
        "epsilon": np.float64(epsilon),
        "emission_spread": np.float64(emission_spread),
        "seed": np.int64(seed),
    }
    # Uncompressed: D^N floats compress poorly and we want fast crash-safe I/O.
    np.savez(path, **payload)
    return path


def load_same_time(path: Path) -> np.ndarray:
    """Load same-time joint ``M`` from a sidecar NPZ."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["M"], dtype=np.float64)


def cache_has_same_time(
    *,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float,
    emission_spread: float,
    seed: int,
    cache_dir: Optional[os.PathLike | str] = None,
) -> bool:
    return same_time_cache_path(
        K=K, D=D, N=N, m=m, epsilon=epsilon,
        emission_spread=emission_spread, seed=seed, cache_dir=cache_dir,
    ).is_file()
