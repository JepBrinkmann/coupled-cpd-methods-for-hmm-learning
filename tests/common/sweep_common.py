"""
tests.sweep_common
------------------
Shared utilities used by the parameter-sweep and many-seed benchmark scripts.

These helpers:
 - generate a random multivariate HMM with controllable epsilon and
   emission_spread,
 - sample observations and build empirical JPTs,
 - fit all CP-based solvers (promising panel via ``THESIS_CP_METHODS``)
 - optionally fit Baum–Welch multistream (``--include-bw``); off by default
   because it is much slower than the CPD methods.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from tqdm.auto import tqdm

from tests.common.import_path import ensure_project_root

ensure_project_root()

from hmm_lib import HMM, JPTBuilder
from hmm_lib.core.hmm import sample_hmm, sample_hmm_fast
from hmm_lib.solvers import (
    UncoupledCPD, CoupledCPD, Coupled_ALS_NNLS_CPD,
    PINV_BCD_CPD, NNLS_BCD_CPD, Mirror_BCD_CPD, Structured_BCD_CPD,
    BaumWelch,
)
from hmm_lib.utils.matching.permutation import align_fit_result
from hmm_lib.utils.metrics import hmm_error
from hmm_lib.utils.cpd.ops import DEFAULT_COUPLED_ALPHA
from hmm_lib.utils.plot.style import (
    METHOD_COLORS,
    METHOD_MARKERS,
    METHOD_LINESTYLES,
    JPT_METHOD,
    method_color,
    method_marker,
    method_linestyle,
    method_marker_props,
    method_palette,
    pale_color,
)
from hmm_lib.solvers.coupled.naming import (
    HARD_VARIANT_IDS,
    PROMISING_CP_METHOD_IDS,
    canonicalize_method,
    canonicalize_methods,
    file_safe_method,
    method_legend,
    remap_dict_keys,
)


# Shared fixed-problem defaults (each sweep script omits its swept axis).
SWEEP_DEFAULT_K = 4
SWEEP_DEFAULT_D = 30
SWEEP_DEFAULT_N = 5
SWEEP_DEFAULT_M = 1_000_000
SWEEP_DEFAULT_EPSILON = 0.1
SWEEP_DEFAULT_EMISSION_SPREAD = 2.0
SWEEP_DEFAULT_MAX_ITER = 1000
SWEEP_DEFAULT_TOL = 1e-15
SWEEP_DEFAULT_RUNS = 10
SWEEP_DEFAULT_NUM_POINTS = 20

# Default sweep panel when ``THESIS_CP_METHODS`` unset (combo stability 2026-08-05).
CP_METHODS: Tuple[str, ...] = PROMISING_CP_METHOD_IDS

# Strong overnight / sweep performers. Override via env
# THESIS_CP_METHODS=Uncoupled,1a,1b,1h,2b,2d,3b,3h,4b,4h
# BW_multistream is never dropped from plots/checkpoints when data exists.
# Note: ``active_cp_methods`` always injects ``1a`` (legacy Coupled baseline).
PROMISING_CP_METHODS: Tuple[str, ...] = PROMISING_CP_METHOD_IDS


def active_cp_methods() -> Tuple[str, ...]:
    """CP method panel for sweeps (env ``THESIS_CP_METHODS`` or default).

    Legacy Coupled CPD (``1a``) is **always** included: it is the baseline
    for all coupled CPD variants, even when the panel also has ``1b`` / ``3c``
    etc.
    """
    import os
    raw = os.environ.get("THESIS_CP_METHODS", "").strip()
    if not raw:
        methods = CP_METHODS
    elif raw.lower() in {"promising", "promising_cp"}:
        methods = PROMISING_CP_METHODS
    else:
        methods = canonicalize_methods(m.strip() for m in raw.split(",") if m.strip())

    methods = list(methods)
    if "1a" not in methods:
        if "Uncoupled" in methods:
            methods.insert(methods.index("Uncoupled") + 1, "1a")
        else:
            methods.insert(0, "1a")
    return tuple(methods)

# Optional classical baseline (multistream shared-T EM).
BW_METHOD = "BW_multistream"

# Cross-channel T-alignment: support-size ladder (exact) up through this K;
# QAP (+ ladder front-end) beyond.  Raised to 8 once the ladder made
# K=7–8 brute practical for overnight states sweeps.
DEFAULT_PERM_BRUTE_MAX_K = 8


def default_perm_method(K: int, brute_max_K: int = DEFAULT_PERM_BRUTE_MAX_K) -> str:
    """Sweep / trial default: ``brute`` for ``K <= brute_max_K``, else ``qap``."""
    return "brute" if int(K) <= int(brute_max_K) else "qap"

# Experimental BCD / struct variants (no warm-start; fair cold-start).
# Not on the promising axis panel — keys must not collide with taxonomy 3*.
HARD_VARIANT_METHODS: Tuple[str, ...] = HARD_VARIANT_IDS

# Default λ_T grid for spread × lambda sweeps (PINV_BCD Tikhonov strength).
DEFAULT_LAMBDA_T_VALUES: Tuple[float, ...] = (
    1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0,
)

# Shared method colours / markers (MATLAB lines palette — see plot_style).
_DEFAULT_PALETTE = METHOD_COLORS
_PALETTE = METHOD_COLORS


def with_optional_bw(
    methods: Tuple[str, ...],
    include_bw: bool,
) -> Tuple[str, ...]:
    """Append ``BW_multistream`` when requested (idempotent)."""
    if not include_bw or BW_METHOD in methods:
        return methods
    return methods + (BW_METHOD,)


def methods_with_stored_data(
    errors: Optional[Mapping[str, Sequence[Sequence[Any]]]],
) -> Tuple[str, ...]:
    """Method names that have at least one stored trial error in ``errors``."""
    if not errors:
        return ()
    out: List[str] = []
    for m, rows in errors.items():
        if any(len(row) > 0 for row in rows):
            out.append(str(m))
    return tuple(out)


def ordered_sweep_methods(methods: Iterable[str]) -> Tuple[str, ...]:
    """
    Stable legend/table/plot order:

    1. ``BW_multistream`` (classical baseline)
    2. ``Uncoupled``
    3. Taxonomy combos in fit×coupling order (1a…4h, then extras)
    4. Other leftovers
    5. ``JPT`` last (synthetic timing series)
    """
    methods = canonicalize_methods(methods)
    preferred = (
        BW_METHOD,
        "Uncoupled",
        # Fit 1–4 × couplings a…h (competitive panel first within each fit)
        "1a", "1b", "1h", "1c", "1d", "1e", "1f", "1g",
        "2b", "2d", "2h", "2a", "2c", "2e", "2f", "2g",
        "3b", "3h", "3a", "3c", "3d", "3e", "3f", "3g",
        "4b", "4h", "4a", "4c", "4d", "4e", "4f", "4g",
        # v1 aliases / legacy BCD
        "6a", "6b", "6c", "6g",
        "bcd+stacked_nnls", "bcd+stacked_pinv", "bcd+stacked_mirror",
        "bcd+stacked_pinv_lambda",
        JPT_METHOD,
    )
    seen: set[str] = set()
    out: List[str] = []
    for m in preferred:
        if m in methods and m not in seen:
            out.append(m)
            seen.add(m)
    for m in methods:
        if m not in seen:
            out.append(m)
            seen.add(m)
    return tuple(out)


def merge_sweep_methods(*parts: Iterable[str]) -> Tuple[str, ...]:
    """Union method names with ``ordered_sweep_methods`` ordering."""
    combined: List[str] = []
    seen: set[str] = set()
    for part in parts:
        for m in part:
            if m not in seen:
                combined.append(m)
                seen.add(m)
    return ordered_sweep_methods(combined)


def plot_methods_from_summary(
    summary: Mapping[str, Any],
    *,
    payload: Optional[Mapping[str, Any]] = None,
    active: Optional[Tuple[str, ...]] = None,
) -> Tuple[str, ...]:
    """
    Methods to draw on sweep plots.

    Plot **whatever has stored data** (including ``BW_multistream`` and older
    panel members like ``3c``), even if the current fit panel
    (``THESIS_CP_METHODS``) omits them.  ``active`` only affects legend order
    when those methods also have data.
    """
    errors = (payload or {}).get("errors") if payload else None
    stored = methods_with_stored_data(errors)
    # Prefer data-backed methods; active panel only orders / supplements.
    keys = merge_sweep_methods(
        stored,
        summary.keys(),
        active if active is not None else (),
    )
    # Drop methods with no usable summary (empty after a bad checkpoint).
    return tuple(m for m in keys if m in summary)


def _error_plot_methods(methods: Tuple[str, ...]) -> Tuple[str, ...]:
    """Methods shown on error panels (exclude synthetic JPT series)."""
    return tuple(m for m in methods if m != JPT_METHOD)


def _time_plot_methods(
    methods: Tuple[str, ...],
    summary: Mapping[str, Any],
) -> Tuple[str, ...]:
    """Methods shown on runtime panels (append JPT when present)."""
    out = list(_error_plot_methods(methods))
    if JPT_METHOD in summary and "time_mean" in summary.get(JPT_METHOD, {}):
        if JPT_METHOD not in out:
            out.append(JPT_METHOD)
    return tuple(out)


def add_bw_cli_args(parser: argparse.ArgumentParser) -> None:
    """Optional Baum–Welch multistream baseline flags for sweep scripts."""
    g = parser.add_argument_group("Baum–Welch (optional baseline)")
    g.add_argument(
        "--include-bw", action="store_true",
        help="Also fit multistream Baum–Welch (shared T, product emissions). "
             "Much slower; off by default.",
    )
    g.add_argument(
        "--bw-max-iter", type=int, default=100,
        help="Max EM iterations for BW_multistream (default 100).",
    )
    g.add_argument(
        "--bw-max-samples", type=int, default=None,
        help="Cap BW sequence length (default: use full sweep m).",
    )
    g.add_argument(
        "--bw-runs", type=int, default=None,
        help="Number of trials that also fit BW_multistream (default: all "
             "--runs). Use a smaller value (e.g. 2) when BW is too slow.",
    )
    g.add_argument(
        "--bw-max-trial-sec", type=float, default=None,
        help="Skip BW for m >= this threshold once any BW trial exceeds this "
             "wall time (default 300; 0 = no adaptive skip).",
    )


def bw_kwargs_from_args(args: argparse.Namespace) -> Dict:
    """Extract BW options from a parsed argparse namespace."""
    include_bw = bool(getattr(args, "include_bw", False))
    if not include_bw:
        env = os.environ.get("INCLUDE_BW", "").strip()
        if env in {"1", "true", "True", "yes", "YES"}:
            include_bw = True
    bw_runs = getattr(args, "bw_runs", None)
    if bw_runs is None and os.environ.get("BW_RUNS", "").strip():
        bw_runs = int(os.environ["BW_RUNS"])
    bw_max_trial_sec = getattr(args, "bw_max_trial_sec", None)
    if bw_max_trial_sec is None and os.environ.get("BW_MAX_TRIAL_SEC", "").strip():
        bw_max_trial_sec = float(os.environ["BW_MAX_TRIAL_SEC"])
    if bw_max_trial_sec is None:
        bw_max_trial_sec = 300.0
    return dict(
        include_bw=include_bw,
        bw_max_iter=int(getattr(args, "bw_max_iter", 100)),
        bw_max_samples=getattr(args, "bw_max_samples", None),
        bw_runs=bw_runs,
        bw_max_trial_sec=bw_max_trial_sec,
    )


class BwTrialPolicy:
    """
    Cap BW trial count and adaptively skip BW when runs exceed a wall budget.

    Once any BW fit exceeds ``max_trial_sec``, BW is skipped for all later
    grid points with ``m >= skip_m_ge`` (larger samples stay skipped on resume).
    """

    def __init__(
        self,
        include_bw: bool,
        bw_runs: int,
        max_trial_sec: Optional[float] = 300.0,
        skip_m_ge: Optional[int] = None,
    ) -> None:
        self.include_bw = bool(include_bw)
        self.bw_runs = int(bw_runs)
        if max_trial_sec is not None and float(max_trial_sec) <= 0:
            max_trial_sec = None
        self.max_trial_sec = (
            None if max_trial_sec is None else float(max_trial_sec)
        )
        self.skip_m_ge = None if skip_m_ge is None else int(skip_m_ge)

    @classmethod
    def from_meta(
        cls,
        include_bw: bool,
        bw_runs: int,
        meta: Optional[Mapping[str, Any]],
        max_trial_sec: Optional[float] = None,
    ) -> "BwTrialPolicy":
        m = meta or {}
        msec = max_trial_sec if max_trial_sec is not None else m.get(
            "bw_max_trial_sec", 300.0,
        )
        skip = m.get("bw_skip_m_ge")
        return cls(include_bw, bw_runs, msec, skip)

    def should_run(self, trial_idx: int, effective_m: int) -> bool:
        if not self.include_bw or trial_idx >= self.bw_runs:
            return False
        if self.skip_m_ge is not None and int(effective_m) >= self.skip_m_ge:
            return False
        return True

    def record_bw(self, elapsed_s: float, effective_m: int) -> None:
        if self.max_trial_sec is None:
            return
        if float(elapsed_s) > self.max_trial_sec:
            m = int(effective_m)
            if self.skip_m_ge is None or m < self.skip_m_ge:
                self.skip_m_ge = m
                print(
                    f"  [BW] {elapsed_s:.0f}s > {self.max_trial_sec:.0f}s limit "
                    f"— skipping BW for m >= {self.skip_m_ge}",
                )

    def meta_updates(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.max_trial_sec is not None:
            out["bw_max_trial_sec"] = self.max_trial_sec
        if self.skip_m_ge is not None:
            out["bw_skip_m_ge"] = self.skip_m_ge
        return out


def add_companion_scaling_cli(parser: argparse.ArgumentParser) -> None:
    """Optional companion-parameter scaling for confounded axis sweeps."""
    g = parser.add_argument_group("Companion scaling")
    g.add_argument(
        "--companion-scaling",
        choices=("none", "scaled"),
        default="none",
        help="none = isolated axis only; scaled = adjust D/m (etc.) with the "
             "swept value (see tests/common/sweep_scaling.py).",
    )


def companion_scaling_kwargs_from_args(args: argparse.Namespace) -> Dict:
    return {"companion_scaling": str(getattr(args, "companion_scaling", "none"))}


def add_jpt_cache_cli_args(parser: argparse.ArgumentParser) -> None:
    """Disk-cache flags for empirical JPTs / sequences (see ``jpt_cache``)."""
    g = parser.add_argument_group("JPT disk cache")
    g.add_argument(
        "--force-regenerate-jpts",
        action="store_true",
        help="Ignore cached JPTs and resample (still overwrites the cache "
             "entry unless --no-jpt-cache). Use for wall-time comparisons vs "
             "BW where generation cost must be included.",
    )
    g.add_argument(
        "--no-jpt-cache",
        action="store_true",
        help="Disable JPT disk cache entirely (neither read nor write). "
             "Not recommended for long demos — sampling cannot be resumed.",
    )
    g.add_argument(
        "--jpt-cache-dir",
        type=str,
        default=None,
        help="Override cache root (default: tests/output/data/jpt_cache).",
    )


def jpt_cache_kwargs_from_args(args: argparse.Namespace) -> Dict:
    """Extract JPT-cache options for ``run_sweep`` / ``make_problem``."""
    return dict(
        use_cache=not bool(getattr(args, "no_jpt_cache", False)),
        force_regenerate=bool(getattr(args, "force_regenerate_jpts", False)),
        cache_dir=getattr(args, "jpt_cache_dir", None),
    )


def cp_method_palette(include_bw: bool = False) -> Dict[str, str]:
    """Colour map for the standard CP comparison methods (+ optional BW)."""
    methods = with_optional_bw(active_cp_methods(), include_bw)
    return method_palette(methods)


def format_lambda_T(lam: float) -> str:
    """Scientific label for a λ_T value (e.g. ``1e-4``, ``1e0``)."""
    if lam == 0.0:
        return "0"
    exp = int(np.floor(np.log10(abs(lam)) + 1e-12))
    mant = lam / (10.0 ** exp)
    if abs(mant - 1.0) < 1e-9:
        return f"1e{exp}"
    return f"{lam:g}"


def pinv_bcd_lambda_method_name(lam: float) -> str:
    """Display/data name for experimental bcd/pinv at a fixed λ_T."""
    return f"bcd+stacked_pinv λ={format_lambda_T(lam)}"


def structured_bcd_lambda_method_name(lam: float) -> str:
    """Display/data name for 2b (struct/nnls) at a fixed λ_T."""
    return f"2b λ={format_lambda_T(lam)}"


def spread_lambda_methods(
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
) -> Tuple[str, ...]:
    """Uncoupled, 1a, 2b, plus bcd/pinv per λ_T."""
    return ("Uncoupled", "1a", "2b") + tuple(
        pinv_bcd_lambda_method_name(lam) for lam in lambda_values
    )


def spread_lambda_structured_methods(
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
) -> Tuple[str, ...]:
    """Alias for ``spread_lambda_methods`` (Structured uses λ_T=0, not swept)."""
    return spread_lambda_methods(lambda_values)


def build_spread_lambda_palette(
    methods: Tuple[str, ...],
) -> Dict[str, str]:
    """Named baselines from METHOD_COLORS; λ-curves from MATLAB ColorOrder."""
    from hmm_lib.utils.plot.style import MATLAB_LINES

    palette = dict(_DEFAULT_PALETTE)
    pinv_lam = [
        m for m in methods
        if canonicalize_method(m).startswith("bcd+stacked_pinv λ=")
        or str(m).startswith("PINV_BCD λ=")
        or str(m).startswith("3c λ=")  # pre-migration mislabel
    ]
    # Skip blue/orange/yellow used by Uncoupled / 1b / 1a.
    lam_colors = (
        MATLAB_LINES[4], MATLAB_LINES[5], MATLAB_LINES[3], MATLAB_LINES[6],
        MATLAB_LINES[0], MATLAB_LINES[1], MATLAB_LINES[2],
    )
    for i, m in enumerate(pinv_lam):
        palette[m] = lam_colors[i % len(lam_colors)]
    return palette


def build_spread_lambda_structured_palette(
    methods: Tuple[str, ...],
) -> Dict[str, str]:
    """Same palette as ``build_spread_lambda_palette``."""
    return build_spread_lambda_palette(methods)


@dataclass
class TrialResult:
    method: str
    total_err: float
    T_err: float
    O_err: float
    elapsed_s: float
    n_iter: int
    # Optional fit artifacts (for per-trial NPZ dumps; not needed for replot).
    converged: bool = False
    loss_history: Optional[List[float]] = None
    T_delta_history: Optional[List[float]] = None
    O_delta_history: Optional[List[float]] = None
    T: Optional[np.ndarray] = None
    O: Optional[List[np.ndarray]] = None
    pi: Optional[np.ndarray] = None
    # Reproducibility: problem RNG seed vs optional per-method init seed.
    problem_seed: Optional[int] = None
    init_seed: Optional[int] = None


def resolve_trial_seeds(
    *,
    problem_seed: Optional[int] = None,
    init_seed: Optional[int] = None,
    seed: Optional[int] = None,
) -> Tuple[Optional[int], Optional[int]]:
    """
    Resolve ``(problem_seed, default_init_seed)``.

    ``seed`` is the legacy single-seed argument (problem + init).
    When ``init_seed`` is omitted, init defaults to the problem seed.
    """
    if problem_seed is not None:
        ps = int(problem_seed)
    elif seed is not None:
        ps = int(seed)
    else:
        ps = None

    if init_seed is not None:
        ini = int(init_seed)
    elif problem_seed is None and seed is not None:
        ini = int(seed)
    else:
        ini = ps
    return ps, ini


def method_init_seed(
    default_init: Optional[int],
    init_seeds: Optional[Mapping[str, int]],
    method: str,
) -> Optional[int]:
    """Per-method init seed; falls back to ``default_init`` (usually problem seed)."""
    if init_seeds is not None and method in init_seeds:
        return int(init_seeds[method])
    return default_init


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def _unpack_problem(
    result: Tuple,
) -> Tuple[HMM, List[np.ndarray], List[np.ndarray], float]:
    """Normalize ``make_problem`` / custom makers to 4-tuple with JPT time."""
    if len(result) >= 4:
        hmm, jpts, data, jpt_s = result[0], result[1], result[2], result[3]
        return hmm, jpts, data if data is not None else [], float(jpt_s or 0.0)
    hmm, jpts, data = result[0], result[1], result[2]
    return hmm, jpts, data if data is not None else [], 0.0


def make_problem(
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float = 0.1,
    emission_spread: float = 2.0,
    seed: Optional[int] = None,
    *,
    use_cache: bool = True,
    force_regenerate: bool = False,
    cache_dir: Optional[str] = None,
    store_data: bool = True,
) -> Tuple[HMM, List[np.ndarray], List[np.ndarray], float]:
    """
    Generate a random HMM, sample length-m sequences, and build empirical JPTs.

    When ``use_cache`` is True (default), looks under ``tests/output/data/jpt_cache``
    (or ``cache_dir``) for a matching ``(K,D,N,m,ε,spread,seed)`` NPZ and
    reuses it.  On a miss, generates and writes the NPZ for next time.

    ``force_regenerate=True`` skips the cache read (always resample) but still
    overwrites the NPZ when ``use_cache`` is True.  Use this for wall-time
    sweeps that must include sampling cost (e.g. CPD vs Baum–Welch on
    emissions / sample-size axes).

    Returns
    -------
    hmm, jpts, data, jpt_elapsed_s
        ``data`` is the raw per-channel observation list (needed for Baum–Welch).
        ``jpt_elapsed_s`` is wall time for ``JPTBuilder.empirical_set`` over
        **all ``N`` channels together** (not a per-channel average; sampling
        is excluded).  Cached entries reuse the stored timing when available.
    """
    from tests.common.jpt_cache import (
        DEFAULT_JPT_CACHE_DIR,
        load_problem,
        problem_cache_path,
        save_problem,
    )

    if seed is None:
        # Unseeded calls are not cacheable (non-reproducible).
        use_cache = False

    cache_root = cache_dir if cache_dir is not None else str(DEFAULT_JPT_CACHE_DIR)
    path = None
    if use_cache and seed is not None:
        path = problem_cache_path(
            K=K, D=D, N=N, m=m, epsilon=epsilon,
            emission_spread=emission_spread, seed=int(seed),
            cache_dir=cache_root,
        )
        if path.is_file() and not force_regenerate:
            hmm, jpts, data, jpt_s = load_problem(path)
            if data is not None or not store_data:
                # Older cache entries may lack ``jpt_elapsed_s`` (stored as 0).
                # Re-time the JPT build from the cached sequences and rewrite.
                if (
                    data is not None
                    and (not np.isfinite(jpt_s) or float(jpt_s) <= 0.0)
                ):
                    t0 = time.perf_counter()
                    jpts = JPTBuilder.empirical_set(data, D=D).arrays()
                    jpt_s = float(time.perf_counter() - t0)
                    save_problem(
                        path, hmm, jpts, data if store_data else None,
                        K=K, D=D, N=N, m=m,
                        epsilon=epsilon, emission_spread=emission_spread,
                        seed=int(seed),
                        jpt_elapsed_s=jpt_s,
                    )
                return hmm, jpts, data if data is not None else [], float(jpt_s)
            # Partial cache (JPTs only) while caller needs sequences — regenerate.

    rng = np.random.default_rng(seed)
    hmm = HMM.random(
        K=K, D=D, N=N,
        epsilon=epsilon,
        emission_spread=emission_spread,
        rng=rng,
    )
    sampler = sample_hmm_fast if m >= 100_000 else sample_hmm
    data = sampler(hmm, m=m, rng=rng)
    t_jpt0 = time.perf_counter()
    jpts = JPTBuilder.empirical_set(data, D=D).arrays()
    jpt_elapsed_s = float(time.perf_counter() - t_jpt0)

    if use_cache and seed is not None and path is not None:
        save_problem(
            path, hmm, jpts,
            data if store_data else None,
            K=K, D=D, N=N, m=m,
            epsilon=epsilon, emission_spread=emission_spread, seed=int(seed),
            jpt_elapsed_s=jpt_elapsed_s,
        )
    return hmm, jpts, data, jpt_elapsed_s

def _score_aligned(
    name: str,
    res,
    hmm: HMM,
    perm_method: str,
    *,
    problem_seed: Optional[int] = None,
    init_seed: Optional[int] = None,
) -> TrialResult:
    aligned = align_fit_result(res, hmm, method=perm_method)
    err = hmm_error(hmm, aligned)
    return TrialResult(
        method=name,
        total_err=err["total"],
        T_err=err["T"],
        O_err=err["O"],
        elapsed_s=float(getattr(res, "elapsed_s", 0.0) or 0.0),
        n_iter=int(getattr(res, "n_iter", 0) or 0),
        converged=bool(getattr(res, "converged", False)),
        loss_history=list(aligned.loss_history)
        if getattr(aligned, "loss_history", None) is not None else None,
        T_delta_history=list(aligned.T_delta_history)
        if getattr(aligned, "T_delta_history", None) is not None else None,
        O_delta_history=list(aligned.O_delta_history)
        if getattr(aligned, "O_delta_history", None) is not None else None,
        T=np.asarray(aligned.T, dtype=float),
        O=[np.asarray(o, dtype=float) for o in aligned.O],
        pi=np.asarray(aligned.pi, dtype=float),
        problem_seed=None if problem_seed is None else int(problem_seed),
        init_seed=None if init_seed is None else int(init_seed),
    )


def fit_bw_multistream(
    data: List[np.ndarray],
    D: int,
    K: int,
    seed: Optional[int] = None,
    max_iter: int = 100,
    max_samples: Optional[int] = None,
) -> "FitResult":
    """Fit multistream Baum–Welch (shared T, product categorical emissions)."""
    return BaumWelch(
        K=K,
        max_iter=max_iter,
        mode="multistream",
        rng=np.random.default_rng(seed),
        verbose=False,
    ).fit(data, D=D, max_samples=max_samples)


def _maybe_bw_trial(
    out: List[TrialResult],
    hmm: HMM,
    data: Optional[List[np.ndarray]],
    *,
    include_bw: bool,
    seed: Optional[int],
    perm_method: str,
    bw_max_iter: int = 100,
    bw_max_samples: Optional[int] = None,
    problem_seed: Optional[int] = None,
    init_seeds: Optional[Mapping[str, int]] = None,
) -> List[TrialResult]:
    if not include_bw:
        return out
    if data is None:
        raise ValueError("include_bw=True requires raw observation ``data``")
    bw_seed = method_init_seed(seed, init_seeds, BW_METHOD)
    res = fit_bw_multistream(
        data, D=hmm.D, K=hmm.K, seed=bw_seed,
        max_iter=bw_max_iter, max_samples=bw_max_samples,
    )
    out.append(_score_aligned(
        BW_METHOD, res, hmm, perm_method,
        problem_seed=problem_seed, init_seed=bw_seed,
    ))
    return out


# ---------------------------------------------------------------------------
# Solver wrapper
# ---------------------------------------------------------------------------

def fit_cp_methods(
    jpts: List[np.ndarray],
    K: int,
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    hard_lambda_T: float = 0.0,
    hard_init: str = "identity_perturbed",
    hard_init_epsilon: float = 0.1,
    hard_warm_start: bool = False,
    structured_alpha: float = DEFAULT_COUPLED_ALPHA,
    align_signal: str = "T",
    init_seeds: Optional[Mapping[str, int]] = None,
    data: Optional[List[np.ndarray]] = None,
    D: Optional[int] = None,
) -> Dict[str, "FitResult"]:
    """
    Fit the active CP panel (default: Uncoupled, 1a, 1b, 2c, 3c).

    Taxonomy **3c** is extrap/pinv (``cpd_als_extrap`` + ``stacked_pinv``),
    not experimental ``bcd+stacked_pinv``.  Experimental BCD lives under
    ``fit_hard_variants`` / registry keys ``bcd+stacked_*``.

    Fit **4** (``sync_cpd``) needs same-time cross-channel pairs; pass
    ``data`` (and optionally ``D``) so they can be built once per trial.

    Legacy hard/struct kwargs (``hard_warm_start``, ``hard_lambda_T``, …)
    still apply to ``1b`` when present.  Other taxonomy combos go through
    ``make_solver``.

    ``perm_method`` controls internal (cross-channel) state alignment.
    Matching is always on transition matrices ``T`` with one joint
    row/column permutation (``T[i,j] <- T[perm[i], perm[j]]``).
    Brute-force K! search is exact but costs O(K! * K^2) per call, which
    becomes prohibitive at K >= 7.  When ``perm_method`` is None we default
    to 'brute' for K <= DEFAULT_PERM_BRUTE_MAX_K and 'qap' (FAQ on T) otherwise.

    ``align_signal`` must be ``'T'`` (pi-based alignment is disabled).

    ``seed`` is the default init RNG seed for every method.  Optional
    ``init_seeds`` overrides that per method name (for init-stability studies
    on a fixed problem). Legacy method names in ``init_seeds`` are accepted.
    """
    if perm_method is None:
        perm_method = default_perm_method(K)

    # Normalize init_seeds keys so legacy and taxonomy IDs both match.
    init_map: Dict[str, int] = {}
    if init_seeds:
        for k, v in init_seeds.items():
            init_map[canonicalize_method(str(k))] = int(v)

    def _rng(method: str):
        return np.random.default_rng(
            method_init_seed(seed, init_map, canonicalize_method(method))
        )

    rng_u = _rng("Uncoupled")
    rng_c = _rng("1a")
    rng_a = _rng("1b")

    wanted = set(canonicalize_methods(active_cp_methods()))
    out = {}

    if "Uncoupled" in wanted:
        out["Uncoupled"] = UncoupledCPD(
            K=K, max_iter=max_iter, tol=tol,
            perm_method=perm_method, rng=rng_u,
            store_jpt_recon_history=False,
        ).fit(jpts)
    if "1a" in wanted:
        out["1a"] = CoupledCPD(
            K=K, max_iter=max_iter, tol=tol,
            perm_method=perm_method, rng=rng_c,
            store_jpt_recon_history=False,
        ).fit(jpts)
    r_c_ws = out.get("1a")
    if "1b" in wanted:
        out["1b"] = Coupled_ALS_NNLS_CPD(
            K=K, max_iter=max_iter, tol=tol,
            rng=rng_a, alpha=structured_alpha,
            warm_start=r_c_ws if hard_warm_start else None,
            lambda_T=hard_lambda_T,
            store_jpt_recon_history=False,
        ).fit(jpts)

    # Taxonomy combos (2c, 3c, 4b, …) via the composable registry.
    from hmm_lib.core.jpt import JPTBuilder
    from hmm_lib.solvers.coupled.naming import combo_parts
    from hmm_lib.solvers.coupled.registry import make_solver

    cross_pairs = None
    needs_pairs = False
    for mid in wanted:
        if mid in ("Uncoupled",) or mid in out:
            continue
        try:
            fit, _coupling = combo_parts(mid)
        except KeyError:
            continue
        if fit == "sync_cpd":
            needs_pairs = True
            break
    if needs_pairs:
        if not data:
            raise ValueError(
                "sync_cpd methods (fit 4*) require observation sequences; "
                "pass data=… into fit_cp_methods / trial_errors"
            )
        D_use = int(D) if D is not None else int(jpts[0].shape[0])
        cross_pairs = JPTBuilder.cross_channel_pairs(data, D=D_use).M

    for mid in sorted(wanted):
        if mid in out or mid in ("Uncoupled",):
            continue
        try:
            fit, coupling = combo_parts(mid)
        except KeyError:
            continue
        kw = dict(
            K=K,
            max_iter=max_iter,
            tol=tol,
            perm_method=perm_method,
            store_jpt_recon_history=False,
            rng=_rng(mid),
            alpha=structured_alpha,
            lambda_T=hard_lambda_T if mid in ("1b", "2c") else 0.0,
            warm_start=r_c_ws if hard_warm_start and mid in ("1b", "2c", "3c") else None,
        )
        if fit == "cpd_als_extrap":
            kw["momentum_beta"] = 0.1
        if coupling in ("soft_probe", "probe_consensus"):
            kw["rho"] = 0.85
        else:
            kw["rho"] = 0.0
        solver = make_solver(fit, coupling, **kw)
        if fit == "sync_cpd":
            out[mid] = solver.fit(jpts, cross_pairs=cross_pairs)
        else:
            out[mid] = solver.fit(jpts)
    return out


def trial_errors(
    hmm: HMM,
    jpts: List[np.ndarray],
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    hard_lambda_T: float = 0.0,
    hard_init: str = "identity_perturbed",
    hard_init_epsilon: float = 0.1,
    hard_warm_start: bool = False,
    structured_alpha: float = DEFAULT_COUPLED_ALPHA,
    align_signal: str = "T",
    data: Optional[List[np.ndarray]] = None,
    include_bw: bool = False,
    bw_max_iter: int = 100,
    bw_max_samples: Optional[int] = None,
    problem_seed: Optional[int] = None,
    init_seed: Optional[int] = None,
    init_seeds: Optional[Mapping[str, int]] = None,
) -> List[TrialResult]:
    """
    Fit all CP methods (and optional BW), GT-align, return error stats.

    ``problem_seed`` is recorded for reproducibility (HMM/JPT already built).
    ``init_seed`` defaults to the problem seed; ``init_seeds`` overrides per
    method.  Legacy ``seed`` sets both when the dedicated args are omitted.
    """
    if perm_method is None:
        perm_method = default_perm_method(hmm.K)

    ps, default_init = resolve_trial_seeds(
        problem_seed=problem_seed, init_seed=init_seed, seed=seed,
    )

    results = fit_cp_methods(
        jpts, K=hmm.K, seed=default_init,
        max_iter=max_iter, tol=tol,
        perm_method=perm_method,
        hard_lambda_T=hard_lambda_T,
        hard_init=hard_init,
        hard_init_epsilon=hard_init_epsilon,
        hard_warm_start=hard_warm_start,
        structured_alpha=structured_alpha,
        align_signal=align_signal,
        init_seeds=init_seeds,
        data=data,
        D=hmm.D,
    )
    out: List[TrialResult] = [
        _score_aligned(
            name, results[name], hmm, perm_method,
            problem_seed=ps,
            init_seed=method_init_seed(default_init, init_seeds, name),
        )
        for name in active_cp_methods()
        if name in results
    ]
    return _maybe_bw_trial(
        out, hmm, data,
        include_bw=include_bw, seed=default_init, perm_method=perm_method,
        bw_max_iter=bw_max_iter, bw_max_samples=bw_max_samples,
        problem_seed=ps, init_seeds=init_seeds,
    )


# ---------------------------------------------------------------------------
# Plotting / IO helpers
# ---------------------------------------------------------------------------

def _tests_output_root() -> str:
    """Absolute ``tests/output`` directory."""
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")


def default_data_dir(category: str = "sweeps") -> str:
    """Return ``tests/output/data/<category>/``, creating it if needed.

    Checkpoints, fits NPZs, logs, and caches live here.
    """
    out = os.path.join(_tests_output_root(), "data", category)
    os.makedirs(out, exist_ok=True)
    return out


def default_plot_dir(category: str = "sweeps") -> str:
    """Return ``tests/output/plots/<category>/``, creating it if needed.

    PDF / PNG figures live here (separate from JSON / NPZ data).
    """
    out = os.path.join(_tests_output_root(), "plots", category)
    os.makedirs(out, exist_ok=True)
    return out


def default_output_dir(category: str = "sweeps") -> str:
    """Alias for :func:`default_data_dir` (JSON / fits locality).

    Prefer :func:`default_data_dir` / :func:`default_plot_dir` at new call
    sites.  Figures belong under ``default_plot_dir``.
    """
    return default_data_dir(category)


# ---------------------------------------------------------------------------
# Sweep JSON I/O (per-trial errors for replot / resume)
# ---------------------------------------------------------------------------

SWEEP_JSON_SCHEMA = 1


@contextmanager
def quiet_nested_tqdm():
    """
    Disable nested ``tqdm`` bars (solvers, JPT, samplers) for the duration.

    Outer sweep bars should be created *outside* this context.  Prevents
    ``2>&1 | tee`` logs from becoming unreadable tqdm spam.

    Patches ``tqdm.std.tqdm.__init__`` so already-imported ``from tqdm import
    tqdm`` aliases in solvers still go quiet (``TQDM_DISABLE`` is unreliable).
    """
    import tqdm.std as tqdm_std

    real_init = tqdm_std.tqdm.__init__

    def quiet_init(self, *args, **kwargs):
        kwargs["disable"] = True
        return real_init(self, *args, **kwargs)

    tqdm_std.tqdm.__init__ = quiet_init  # type: ignore[method-assign]
    try:
        yield
    finally:
        tqdm_std.tqdm.__init__ = real_init  # type: ignore[method-assign]


def add_results_cli_args(parser: argparse.ArgumentParser) -> None:
    """JSON checkpoint / resume / replot flags shared by sweep scripts."""
    g = parser.add_argument_group("Results JSON (checkpoint / replot)")
    g.add_argument(
        "--results-json", type=str, default=None,
        help="Path for per-trial JSON results "
             "(default: <output-dir>/<sweep_name>.json).",
    )
    g.add_argument(
        "--resume", action="store_true",
        help="Resume from existing results JSON; skip completed trials.",
    )
    g.add_argument(
        "--replot-from", type=str, default=None,
        help="Skip fitting; load this JSON and replot only.",
    )


def resolve_results_json(
    args: argparse.Namespace,
    out_dir: str,
    default_basename: str,
) -> str:
    """Resolve ``--results-json`` or ``<out_dir>/<default_basename>``."""
    path = getattr(args, "results_json", None)
    if path:
        return path
    return os.path.join(out_dir, default_basename)


def fits_dir_for_results_json(results_path: str) -> str:
    """
    Companion directory for per-trial fit NPZs.

    ``tests/output/data/sweeps/sweep_noise.json`` →
    ``tests/output/data/sweeps/sweep_noise_fits/``.
    """
    base, _ = os.path.splitext(results_path)
    return base + "_fits"


def trial_fit_npz_path(
    fits_dir: str,
    value_idx: int,
    trial_idx: int,
    method: str,
) -> str:
    safe = file_safe_method(method)
    return os.path.join(
        fits_dir, f"v{value_idx:03d}_t{trial_idx:02d}_{safe}.npz",
    )


def save_trial_fit_artifact(
    fits_dir: str,
    value_idx: int,
    trial_idx: int,
    tr: TrialResult,
    *,
    sweep_value: Any = None,
) -> str:
    """
    Write one GT-aligned fit to a compressed NPZ (histories + final params).

    Does **not** store ``jpt_recon_history`` (too large).  Load with
    ``load_trial_fit_artifact``.
    """
    os.makedirs(fits_dir, exist_ok=True)
    path = trial_fit_npz_path(fits_dir, value_idx, trial_idx, tr.method)
    payload: Dict[str, Any] = {
        "method": np.asarray(tr.method),
        "value_idx": np.int32(value_idx),
        "trial_idx": np.int32(trial_idx),
        "total_err": np.float64(tr.total_err),
        "T_err": np.float64(tr.T_err),
        "O_err": np.float64(tr.O_err),
        "elapsed_s": np.float64(tr.elapsed_s),
        "n_iter": np.int32(tr.n_iter),
        "converged": np.bool_(tr.converged),
        "loss_history": np.asarray(tr.loss_history or [], dtype=float),
        "T_delta_history": np.asarray(tr.T_delta_history or [], dtype=float),
        "O_delta_history": np.asarray(tr.O_delta_history or [], dtype=float),
    }
    if tr.problem_seed is not None:
        payload["problem_seed"] = np.int64(tr.problem_seed)
    if tr.init_seed is not None:
        payload["init_seed"] = np.int64(tr.init_seed)
    if sweep_value is not None:
        try:
            payload["sweep_value"] = np.float64(float(sweep_value))
        except (TypeError, ValueError):
            payload["sweep_value"] = np.asarray(str(sweep_value))
    if tr.T is not None:
        payload["T"] = np.asarray(tr.T, dtype=float)
    if tr.pi is not None:
        payload["pi"] = np.asarray(tr.pi, dtype=float)
    if tr.O is not None:
        payload["n_channels"] = np.int32(len(tr.O))
        for n, On in enumerate(tr.O):
            payload[f"O_{n}"] = np.asarray(On, dtype=float)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)
    return path


def load_trial_fit_artifact(path: str) -> Dict[str, Any]:
    """Load a ``save_trial_fit_artifact`` NPZ into a plain dict."""
    with np.load(path, allow_pickle=False) as z:
        out: Dict[str, Any] = {k: z[k] for k in z.files}
    # Scalars / strings to Python types.
    for key in ("method",):
        if key in out:
            out[key] = str(out[key])
    for key in ("value_idx", "trial_idx", "n_iter", "n_channels",
                "problem_seed", "init_seed"):
        if key in out:
            out[key] = int(out[key])
    for key in ("total_err", "T_err", "O_err", "elapsed_s", "sweep_value"):
        if key in out and np.ndim(out[key]) == 0:
            out[key] = float(out[key])
    if "converged" in out:
        out["converged"] = bool(out["converged"])
    if "n_channels" in out:
        out["O"] = [out.pop(f"O_{n}") for n in range(out["n_channels"])]
    return out


def _scan_fits_trial_scores(
    fits_dir: str,
) -> Dict[str, Dict[int, Dict[int, Tuple[float, float]]]]:
    """
    Scan ``*_fits/`` NPZs → ``{method: {value_idx: {trial_idx: (err, time)}}}``.
    """
    import glob
    import re

    npz_re = re.compile(r"^v(\d+)_t(\d+)_(.+)\.npz$")
    by_method: Dict[str, Dict[int, Dict[int, Tuple[float, float]]]] = {}
    for npz_path in glob.glob(os.path.join(fits_dir, "v*_t*_*.npz")):
        m = npz_re.match(os.path.basename(npz_path))
        if not m:
            continue
        vi, ti = int(m.group(1)), int(m.group(2))
        method = canonicalize_method(m.group(3))
        art = load_trial_fit_artifact(npz_path)
        # Prefer embedded method name when present (canonicalizes legacy files).
        if "method" in art:
            method = canonicalize_method(str(art["method"]))
        by_method.setdefault(method, {}).setdefault(vi, {})[ti] = (
            float(art["total_err"]),
            float(art["elapsed_s"]),
        )
    return by_method


def restore_methods_from_fits(
    results_path: str,
    *,
    methods: Optional[Iterable[str]] = None,
    dry_run: bool = False,
) -> int:
    """
    Re-inject trial scores from companion ``*_fits/`` NPZs into the sweep JSON.

    Used when a checkpoint was rewritten with a narrower method panel (e.g.
    ``THESIS_CP_METHODS=promising``) but per-trial artifacts for dropped
    methods (``3c``, ``BW_multistream``, …) still exist on disk.

    If ``methods`` is given, only those names are considered; otherwise every
    method present in the fits directory is eligible.
    """
    path = os.path.abspath(results_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    fits_dir = payload.get("fits_dir") or fits_dir_for_results_json(path)
    if not os.path.isdir(fits_dir):
        return 0

    scanned = _scan_fits_trial_scores(fits_dir)
    if not scanned:
        return 0

    wanted: Optional[set[str]] = None
    if methods is not None:
        wanted = set(canonicalize_methods(methods))

    n_values = len(payload["sweep_values"])
    errors = remap_dict_keys(dict(payload.get("errors") or {}))
    times = remap_dict_keys(dict(payload.get("times") or {}))
    restored_names: List[str] = []
    n_restored = 0

    for method, by_vi in sorted(scanned.items()):
        if wanted is not None and method not in wanted:
            continue
        n_npz = sum(len(trial_map) for trial_map in by_vi.values())
        existing = errors.get(method) or []
        n_stored = sum(len(row) for row in existing)
        # Skip if JSON already has at least as many finite scores as NPZs.
        n_finite = sum(
            sum(1 for x in row if x is not None and np.isfinite(float(x)))
            for row in existing
        )
        if n_finite >= n_npz and method in methods_with_stored_data(errors):
            continue

        if method not in errors:
            errors[method] = [[] for _ in range(n_values)]
        if method not in times:
            times[method] = [[] for _ in range(n_values)]
        while len(errors[method]) < n_values:
            errors[method].append([])
        while len(times[method]) < n_values:
            times[method].append([])

        for vi, trial_map in sorted(by_vi.items()):
            if vi >= n_values:
                continue
            max_ti = max(trial_map)
            errs: List[float] = []
            tms: List[float] = []
            for ti in range(max_ti + 1):
                if ti in trial_map:
                    err, elapsed = trial_map[ti]
                    errs.append(err)
                    tms.append(elapsed)
                    n_restored += 1
                else:
                    errs.append(float("nan"))
                    tms.append(float("nan"))
            errors[method][vi] = errs
            times[method][vi] = tms
        restored_names.append(method)

    if n_restored == 0:
        return 0

    merged_methods = merge_sweep_methods(
        payload.get("methods") or (),
        restored_names,
        methods_with_stored_data(errors),
    )
    raw, raw_time = _raw_from_dict_lists(
        merged_methods, n_values, errors=errors, times=times,
    )
    summary = aggregate_sweep(list(payload["sweep_values"]), raw, methods=merged_methods)
    if any(raw_time[m][0] for m in merged_methods if raw_time[m]):
        _attach_timing(summary, list(payload["sweep_values"]), raw_time, merged_methods)

    if dry_run:
        return n_restored

    plot = dict(payload.get("plot") or {})
    # Prefer error bars on subsequent replots (matches time panel).
    if not plot.get("style"):
        plot["style"] = "errorbar"

    save_sweep_results(
        path,
        sweep_name=str(payload["sweep_name"]),
        param_name=str(payload["param_name"]),
        sweep_values=list(payload["sweep_values"]),
        methods=merged_methods,
        raw=raw,
        raw_time=raw_time,
        meta=payload.get("meta"),
        plot=plot,
        summary=summary,
        problem_seeds=(
            _problem_seeds_from_lists(n_values, payload["problem_seeds"])
            if payload.get("problem_seeds") else None
        ),
    )
    return n_restored


def restore_bw_from_fits(
    results_path: str,
    *,
    dry_run: bool = False,
) -> int:
    """
    Re-inject ``BW_multistream`` trial scores from companion ``*_fits/`` NPZs.

    Thin wrapper around :func:`restore_methods_from_fits` for backward
    compatibility.
    """
    return restore_methods_from_fits(
        results_path, methods=(BW_METHOD,), dry_run=dry_run,
    )


def _json_safe(obj: Any) -> Any:
    """Convert numpy scalars/arrays and paths into JSON-serializable forms."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        if isinstance(val, float):
            if np.isnan(val):
                return None
            if np.isinf(val):
                return "inf"
        return val
    if isinstance(obj, float):
        if np.isnan(obj):
            return None
        if np.isinf(obj):
            return "inf"
        return float(obj)
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def _as_float_grid(values: Sequence[Any]) -> np.ndarray:
    """Parse sweep centers; accept ``\"inf\"`` / non-finite as +∞."""
    out: List[float] = []
    for v in values:
        if v in ("inf", "Inf", "Infinity"):
            out.append(math.inf)
        elif v is None:
            out.append(math.nan)
        else:
            out.append(float(v))
    return np.asarray(out, dtype=float)


def _grids_match(a: Sequence[Any], b: Sequence[Any], *, atol: float = 1e-12) -> bool:
    aa = _as_float_grid(a)
    bb = _as_float_grid(b)
    if aa.shape != bb.shape:
        return False
    both_inf = np.isinf(aa) & np.isinf(bb) & (np.sign(aa) == np.sign(bb))
    both_fin = np.isfinite(aa) & np.isfinite(bb)
    close = both_fin & np.isclose(aa, bb, rtol=0.0, atol=atol)
    return bool(np.all(both_inf | close))


def _raw_from_dict_lists(
    methods: Tuple[str, ...],
    n_values: int,
    errors: Optional[Dict[str, List[List[float]]]] = None,
    times: Optional[Dict[str, List[List[float]]]] = None,
) -> Tuple[Dict[str, Dict[int, List[float]]], Dict[str, Dict[int, List[float]]]]:
    raw: Dict[str, Dict[int, List[float]]] = {
        m: {i: [] for i in range(n_values)} for m in methods
    }
    raw_time: Dict[str, Dict[int, List[float]]] = {
        m: {i: [] for i in range(n_values)} for m in methods
    }

    def _as_float_row(vals) -> List[float]:
        out: List[float] = []
        for x in vals:
            if x is None:
                out.append(float("nan"))
            else:
                out.append(float(x))
        return out

    if errors:
        for m in methods:
            if m not in errors:
                continue
            for i, vals in enumerate(errors[m]):
                if i < n_values:
                    raw[m][i] = _as_float_row(vals)
    if times:
        for m in methods:
            if m not in times:
                continue
            for i, vals in enumerate(times[m]):
                if i < n_values:
                    raw_time[m][i] = _as_float_row(vals)
    return raw, raw_time


def _dict_lists_from_raw(
    methods: Tuple[str, ...],
    n_values: int,
    raw: Dict[str, Dict[int, List[float]]],
    raw_time: Dict[str, Dict[int, List[float]]],
) -> Tuple[Dict[str, List[List[float]]], Dict[str, List[List[float]]]]:
    errors = {
        m: [list(raw[m][i]) for i in range(n_values)] for m in methods
    }
    times = {
        m: [list(raw_time[m][i]) for i in range(n_values)] for m in methods
    }
    return errors, times


def _summary_to_jsonable(
    summary: Dict[str, Dict[str, np.ndarray]],
    methods: Tuple[str, ...],
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    # Per-grid-point trial lists may have unequal lengths while a sweep is
    # in progress (or while backfilling an expanded method panel).
    trial_list_keys = ("trials", "time_trials", "jpt_time_trials")
    for m in methods:
        s = summary.get(m)
        if s is None:
            continue
        block: Dict[str, Any] = {}
        for key, val in s.items():
            if key in trial_list_keys:
                block[key] = [np.asarray(v, dtype=float).tolist() for v in val]
            else:
                block[key] = np.asarray(val, dtype=float).tolist()
        out[m] = block
    # JPT synthetic series (attached by _attach_jpt_timing) is not in methods.
    from hmm_lib.utils.plot.style import JPT_METHOD
    if JPT_METHOD in summary and JPT_METHOD not in out:
        s = summary[JPT_METHOD]
        block = {}
        for key, val in s.items():
            if key in trial_list_keys:
                block[key] = [np.asarray(v, dtype=float).tolist() for v in val]
            else:
                block[key] = np.asarray(val, dtype=float).tolist()
        out[JPT_METHOD] = block
    return out


def _empty_problem_seeds(n_values: int) -> Dict[int, List[int]]:
    return {i: [] for i in range(n_values)}


def _problem_seeds_from_lists(
    n_values: int,
    lists: Optional[List[List[Any]]] = None,
) -> Dict[int, List[int]]:
    out = _empty_problem_seeds(n_values)
    if not lists:
        return out
    for i, vals in enumerate(lists):
        if i < n_values:
            out[i] = [int(x) for x in vals]
    return out


def _problem_seed_lists(
    n_values: int,
    raw_seeds: Dict[int, List[int]],
) -> List[List[int]]:
    return [list(raw_seeds[i]) for i in range(n_values)]


def _synthesize_problem_seeds(
    *,
    n_values: int,
    n_done_per_value: List[int],
    meta: Dict[str, Any],
    seeds_fallback: Optional[List[int]] = None,
) -> Dict[int, List[int]]:
    """Backfill problem seeds for older checkpoints that lack them."""
    out = _empty_problem_seeds(n_values)
    seed0 = meta.get("seed0")
    seeds_list = seeds_fallback or meta.get("seeds") or meta.get("problem_seed_list")
    for i in range(n_values):
        n = int(n_done_per_value[i]) if i < len(n_done_per_value) else 0
        if seeds_list is not None:
            out[i] = [int(seeds_list[j]) for j in range(min(n, len(seeds_list)))]
        elif seed0 is not None:
            out[i] = [int(seed0) + j for j in range(n)]
        else:
            out[i] = []
    return out


def save_sweep_results(
    path: str,
    *,
    sweep_name: str,
    param_name: str,
    sweep_values: List,
    methods: Tuple[str, ...],
    raw: Dict[str, Dict[int, List[float]]],
    raw_time: Dict[str, Dict[int, List[float]]],
    meta: Optional[Dict[str, Any]] = None,
    plot: Optional[Dict[str, Any]] = None,
    summary: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    problem_seeds: Optional[Dict[int, List[int]]] = None,
    raw_jpt: Optional[Dict[int, List[float]]] = None,
) -> None:
    """
    Atomically write per-trial sweep results to JSON.

    Stores full trial error/time lists so ``plot_sweep`` can be re-run without
    refitting.  Safe to call after every trial (crash-resilient checkpoint).

    ``problem_seeds`` is ``{value_idx: [seed_trial0, ...]}`` — the RNG seed used
    to generate the shared HMM/JPT for each trial (init seeds default to this).
    ``raw_jpt`` stores per-trial JPT build times (added into CPD wall times
    when plotting).
    """
    n_values = len(sweep_values)
    methods = canonicalize_methods(methods)
    # Remap raw dicts if callers still used legacy keys.
    if raw:
        raw = {canonicalize_method(k): v for k, v in raw.items()}
    if raw_time:
        raw_time = {canonicalize_method(k): v for k, v in raw_time.items()}
    errors, times = _dict_lists_from_raw(methods, n_values, raw, raw_time)
    if raw_jpt is None:
        raw_jpt = {i: [] for i in range(n_values)}
    jpt_lists = [list(raw_jpt.get(i, [])) for i in range(n_values)]
    if summary is None:
        summary = aggregate_sweep(sweep_values, raw, methods=methods)
        _attach_timing(summary, sweep_values, raw_time, methods)
        _attach_jpt_timing(summary, sweep_values, raw_jpt, methods)
    else:
        summary = remap_dict_keys(summary)

    n_done = _n_complete_cp_trials(raw, methods, n_values) if methods else 0
    fits_dir = fits_dir_for_results_json(path)
    if problem_seeds is None:
        problem_seeds = _empty_problem_seeds(n_values)
    payload = {
        "schema_version": SWEEP_JSON_SCHEMA,
        "sweep_name": sweep_name,
        "param_name": param_name,
        "sweep_values": _json_safe(list(sweep_values)),
        "methods": list(methods),
        "n_trials_completed": n_done,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "meta": _json_safe(meta or {}),
        "plot": _json_safe(plot or {}),
        "fits_dir": fits_dir,
        "problem_seeds": _json_safe(_problem_seed_lists(n_values, problem_seeds)),
        "errors": _json_safe(errors),
        "times": _json_safe(times),
        "jpt_times": _json_safe(jpt_lists),
        "summary": _summary_to_jsonable(summary, methods),
    }

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def load_sweep_results(
    path: str,
    *,
    restore_bw: bool = True,
    restore_fits: bool = True,
) -> Tuple[List, Dict[str, Dict[str, np.ndarray]], Dict[str, Any]]:
    """
    Load a sweep JSON into ``(sweep_values, summary, payload)``.

    ``summary`` is rebuilt from per-trial ``errors`` / ``times`` so box
    styles have the full trial lists.

    When ``restore_fits`` is True (default), any method with companion
    ``*_fits/`` NPZs missing from the JSON is re-injected (covers BW and
    dropped CP panel members such as ``3c``).  ``restore_bw`` is kept for
    backward compatibility and is implied by ``restore_fits``.
    """
    if restore_fits or restore_bw:
        # Always try a full fits restore; cheap no-op when JSON is complete.
        restore_methods_from_fits(path)
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if int(payload.get("schema_version", 0)) > SWEEP_JSON_SCHEMA:
        raise ValueError(
            f"Unsupported sweep JSON schema_version="
            f"{payload.get('schema_version')} in {path}"
        )
    # Normalize legacy method names → taxonomy IDs in-memory.
    payload["methods"] = list(canonicalize_methods(payload.get("methods") or ()))
    payload["errors"] = remap_dict_keys(payload.get("errors") or {})
    payload["times"] = remap_dict_keys(payload.get("times") or {})
    if payload.get("summary"):
        payload["summary"] = remap_dict_keys(payload["summary"])
    sweep_values = list(payload["sweep_values"])
    errors = payload.get("errors") or {}
    methods = merge_sweep_methods(
        payload.get("methods") or (),
        methods_with_stored_data(errors),
    )
    raw, raw_time = _raw_from_dict_lists(
        methods, len(sweep_values),
        errors=errors,
        times=payload.get("times"),
    )
    summary = aggregate_sweep(sweep_values, raw, methods=methods)
    if any(raw_time[m][0] for m in methods if raw_time[m]):
        _attach_timing(summary, sweep_values, raw_time, methods)
    raw_jpt = _resume_jpt_times(path, sweep_values, resume=True)
    if any(raw_jpt[i] for i in raw_jpt):
        _attach_jpt_timing(summary, sweep_values, raw_jpt, methods)
    return sweep_values, summary, payload


def try_resume_raw(
    path: Optional[str],
    *,
    sweep_values: List,
    methods: Tuple[str, ...],
    resume: bool,
    expected_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[
    Dict[str, Dict[int, List[float]]],
    Dict[str, Dict[int, List[float]]],
    int,
    Dict[int, List[int]],
    Tuple[str, ...],
]:
    """
    Load checkpoint raw arrays when ``resume`` and the file exists.

    Returns ``(raw, raw_time, n_skipped, problem_seeds, methods)``.  Validates that
    sweep_values and key meta fields (``m``, ``K``, ``D``, ``N``, …) match the
    checkpoint so later ``--runs`` extensions can append trials without mixing
    setups.

    Stored methods from the checkpoint (especially ``BW_multistream``) are merged
    into ``methods`` so resume/replot never drops existing baseline data.
    """
    n_values = len(sweep_values)
    raw, raw_time = _raw_from_dict_lists(methods, n_values)
    problem_seeds = _empty_problem_seeds(n_values)
    if not (resume and path and os.path.isfile(path)):
        return raw, raw_time, 0, problem_seeds, methods

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    prev_values = list(payload.get("sweep_values", []))
    if len(prev_values) != n_values or not _grids_match(prev_values, sweep_values):
        print(
            f"WARNING: --resume ignored; sweep_values in {path} do not match "
            f"the current grid.",
            file=sys.stderr,
        )
        return raw, raw_time, 0, problem_seeds, methods

    if expected_meta:
        prev_meta = dict(payload.get("meta") or {})
        cfg = dict(prev_meta.get("base_config") or {})

        def _lookup(key: str):
            if key in prev_meta and prev_meta[key] is not None:
                return prev_meta[key]
            return cfg.get(key)

        for key in ("m", "K", "D", "N", "epsilon", "emission_spread",
                    "signal_std", "hard_lambda_T"):
            if key not in expected_meta or expected_meta[key] is None:
                continue
            # Skip keys that are themselves the sweep axis.
            if key == expected_meta.get("override_param"):
                continue
            prev = _lookup(key)
            if prev is None:
                continue
            try:
                same = float(prev) == float(expected_meta[key])
            except (TypeError, ValueError):
                same = prev == expected_meta[key]
            if not same:
                print(
                    f"WARNING: --resume ignored; meta[{key!r}] mismatch in "
                    f"{path}: checkpoint={prev!r}, current={expected_meta[key]!r}.",
                    file=sys.stderr,
                )
                return raw, raw_time, 0, problem_seeds, methods

    errors = payload.get("errors") or {}
    merged = merge_sweep_methods(
        methods,
        payload.get("methods") or (),
        methods_with_stored_data(errors),
    )
    for m in merged:
        if m not in methods and m not in errors:
            print(
                f"WARNING: method {m!r} missing from checkpoint; starting empty.",
                file=sys.stderr,
            )

    raw, raw_time = _raw_from_dict_lists(
        merged, n_values,
        errors=errors,
        times=payload.get("times"),
    )
    n_skipped = _n_complete_cp_trials(raw, merged, n_values)
    stored = payload.get("problem_seeds")
    if stored:
        problem_seeds = _problem_seeds_from_lists(n_values, stored)
    else:
        cp0 = _cp_methods(merged)
        n_done = (
            [min(len(raw[m][i]) for m in cp0) for i in range(n_values)]
            if cp0 else []
        )
        problem_seeds = _synthesize_problem_seeds(
            n_values=n_values,
            n_done_per_value=n_done,
            meta=dict(payload.get("meta") or {}),
        )
    print(f"Resuming from {path}  ({n_skipped} trials already done)")
    return raw, raw_time, n_skipped, problem_seeds, merged


def _cp_methods(methods: Tuple[str, ...]) -> Tuple[str, ...]:
    """Active CP panel methods (exclude BW, which has its own backfill)."""
    return tuple(m for m in methods if m != BW_METHOD)


def _is_finite_score(val: Any) -> bool:
    """True for a usable numeric trial score (rejects ``None`` / NaN pads)."""
    if val is None:
        return False
    try:
        return bool(np.isfinite(float(val)))
    except (TypeError, ValueError):
        return False


def _n_complete_cp_trials(
    raw: Dict[str, Dict[int, List[float]]],
    methods: Tuple[str, ...],
    n_values: int,
) -> int:
    """
    Count trials where every CP method has a finite stored score.

    Used for resume progress: expanding ``THESIS_CP_METHODS`` must not treat
    trials as done when only the first method (e.g. Uncoupled) is filled.
    ``None``/NaN pads (e.g. interrupted K=9) do not count as complete.
    """
    cp = _cp_methods(methods)
    if not cp:
        return 0
    total = 0
    for i in range(n_values):
        j = 0
        while _trial_already_done(raw, methods, i, j):
            j += 1
        total += j
    return total


def _trial_already_done(
    raw: Dict[str, Dict[int, List[float]]],
    methods: Tuple[str, ...],
    value_idx: int,
    trial_idx: int,
) -> bool:
    """True iff every CP method has a finite score at ``trial_idx``."""
    cp = _cp_methods(methods)
    if not cp:
        return False
    for m in cp:
        row = raw[m][value_idx]
        if len(row) <= trial_idx or not _is_finite_score(row[trial_idx]):
            return False
    return True


def _store_trial_slot(row: List[Any], trial_idx: int, value: Any) -> None:
    """Append or overwrite a trial slot (fills ``None``/NaN pads on resume)."""
    while len(row) < trial_idx:
        row.append(None)
    if len(row) == trial_idx:
        row.append(value)
    else:
        row[trial_idx] = value


def _backfill_bw_multistream(
    *,
    raw: Dict[str, Dict[int, List[float]]],
    raw_time: Dict[str, Dict[int, List[float]]],
    problem_seeds: Dict[int, List[int]],
    methods: Tuple[str, ...],
    sweep_values: List,
    n_trials: int,
    seeds: List[int],
    base_config: Dict[str, Any],
    override_param: str,
    bw_runs_eff: int,
    bw_max_iter: int,
    bw_max_samples: Optional[int],
    results_path: Optional[str],
    sweep_name: str,
    param_name: str,
    meta_out: Dict[str, Any],
    plot: Optional[Dict[str, Any]],
    make_problem_fn=None,
    problem_cfg_fn=None,
    use_cache: bool = True,
    force_regenerate: bool = False,
    cache_dir: Optional[str] = None,
    bw_policy: Optional[BwTrialPolicy] = None,
    companion_scaling: str = "none",
) -> int:
    """
    Append missing ``BW_multistream`` scores onto CP-only checkpoints.

    When a sweep was run without ``--include-bw`` and is later resumed with
    it, CP trials are already stored under ``methods[0]``.  Re-running those
    trials would double-count CP errors, so this only fits BW for each
    ``(value, trial)`` that already has CP results but lacks BW
    (up to ``bw_runs_eff``).
    """
    if BW_METHOD not in methods:
        return 0

    from tests.common.sweep_scaling import companion_overrides

    if bw_policy is None:
        bw_policy = BwTrialPolicy.from_meta(True, bw_runs_eff, meta_out)

    make_fn = make_problem_fn or make_problem
    n_filled = 0
    cache_kw = dict(
        use_cache=use_cache,
        force_regenerate=force_regenerate,
        cache_dir=cache_dir,
    )

    for i, v in enumerate(sweep_values):
        if problem_cfg_fn is not None:
            problem_cfg = problem_cfg_fn(i, v)
            effective_m = int(problem_cfg.get("m", 0))
        else:
            cfg = dict(base_config)
            cfg[override_param] = v
            cfg.update(
                companion_overrides(
                    override_param, v, base_config, profile=companion_scaling,
                )
            )
            problem_cfg, _ = _split_config(cfg)
            effective_m = int(cfg.get("m", base_config.get("m", 0)))

        n_cp = len(raw[methods[0]][i])
        n_bw = len(raw[BW_METHOD][i])
        for j in range(min(n_cp, bw_runs_eff, n_trials)):
            if j < n_bw:
                continue
            if not bw_policy.should_run(j, effective_m):
                continue
            if j < len(problem_seeds[i]):
                problem_seed = int(problem_seeds[i][j])
            else:
                problem_seed = int(seeds[j])

            t0 = time.perf_counter()
            with quiet_nested_tqdm():
                hmm, _jpts, data, _jpt_s = _unpack_problem(
                    make_fn(seed=problem_seed, **problem_cfg, **cache_kw)
                )
                perm_method = default_perm_method(hmm.K)
                scored: List[TrialResult] = []
                _maybe_bw_trial(
                    scored, hmm, data,
                    include_bw=True,
                    seed=problem_seed,
                    perm_method=perm_method,
                    bw_max_iter=bw_max_iter,
                    bw_max_samples=bw_max_samples,
                    problem_seed=problem_seed,
                )
            duration_s = time.perf_counter() - t0
            for tr in scored:
                raw[tr.method][i].append(float(tr.total_err))
                raw_time[tr.method][i].append(float(tr.elapsed_s))
                if tr.method == BW_METHOD:
                    bw_policy.record_bw(tr.elapsed_s, effective_m)
            meta_out.update(bw_policy.meta_updates())
            n_filled += 1
            trial_scores = {tr.method: float(tr.total_err) for tr in scored}
            print(
                f"  [bw-backfill] {sweep_name}={v}  trial={j + 1}/{n_trials}  "
                f"BW={trial_scores.get(BW_METHOD, float('nan')):.4f}  "
                f"dt={duration_s:.1f}s",
                flush=True,
            )
            if results_path:
                fits_dir = fits_dir_for_results_json(results_path)
                for tr in scored:
                    save_trial_fit_artifact(
                        fits_dir, i, j, tr, sweep_value=v,
                    )
                save_sweep_results(
                    results_path,
                    sweep_name=sweep_name,
                    param_name=param_name,
                    sweep_values=sweep_values,
                    methods=methods,
                    raw=raw,
                    raw_time=raw_time,
                    meta=meta_out,
                    plot=plot,
                    problem_seeds=problem_seeds,
                    raw_jpt=raw_jpt,
                )

    if n_filled:
        print(
            f"Backfilled {n_filled} BW_multistream trial(s) onto existing CP "
            f"checkpoint.",
            flush=True,
        )
    return n_filled


def _log_trial_line(
    *,
    sweep_name: str,
    value: Any,
    trial_idx: int,
    n_trials: int,
    done: int,
    total: int,
    trial_scores: Dict[str, float],
    methods: Tuple[str, ...],
    duration_s: Optional[float] = None,
    eta_s: Optional[float] = None,
) -> None:
    """
    One clean stdout line per completed trial (tee-friendly).

    Prints **this trial's** per-method errors (not a running mean).  Includes
    a wall-clock timestamp, trial duration, and optional ETA for the full
    sweep from ``eta_s`` (seconds remaining).
    """
    from datetime import datetime

    ts = datetime.now().strftime("%H:%M:%S")
    scores = "  ".join(
        f"{m}={trial_scores[m]:.4f}"
        for m in methods
        if m in trial_scores and np.isfinite(trial_scores[m])
    )
    extra = ""
    if duration_s is not None:
        extra += f"  dt={duration_s:.1f}s"
    if eta_s is not None and np.isfinite(eta_s):
        if eta_s >= 3600:
            extra += f"  ETA={eta_s/3600:.1f}h"
        elif eta_s >= 60:
            extra += f"  ETA={eta_s/60:.1f}m"
        else:
            extra += f"  ETA={eta_s:.0f}s"
    print(
        f"{ts}  [{done}/{total}] {sweep_name}={_format_sweep_value(value).strip()}  "
        f"trial={trial_idx + 1}/{n_trials}  {scores}{extra}",
        flush=True,
    )


def _hard_solver_kwargs(
    *,
    lambda_T: float = 0.0,
    init: str = "identity_perturbed",
    init_epsilon: float = 0.1,
) -> dict:
    return dict(
        init=init, init_epsilon=init_epsilon,
        lambda_T=lambda_T, warm_start=None,
    )


def fit_hard_variants(
    jpts: List[np.ndarray],
    K: int,
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    lambda_T: float = 0.1,
    init: str = "identity_perturbed",
    init_epsilon: float = 0.1,
    init_seeds: Optional[Mapping[str, int]] = None,
) -> Dict[str, "FitResult"]:
    """
    Fit 1a (baseline) and cold-start experimental BCD / struct variants.

    Keys match ``HARD_VARIANT_IDS`` (``bcd+stacked_*``, ``2b``) — never
    taxonomy ``3c`` (that id is extrap/pinv on the promising panel).
    """
    if perm_method is None:
        perm_method = default_perm_method(K)

    init_map: Dict[str, int] = {}
    if init_seeds:
        for k, v in init_seeds.items():
            init_map[canonicalize_method(str(k))] = int(v)

    def _rng(method: str):
        return np.random.default_rng(
            method_init_seed(seed, init_map, canonicalize_method(method))
        )

    rng_c = _rng("1a")
    rng_h = _rng("bcd+stacked_pinv")
    rng_s = _rng("2b")
    rng_lam = _rng("bcd+stacked_pinv_lambda")
    rng_nnls = _rng("bcd+stacked_nnls")
    rng_mirror = _rng("bcd+stacked_mirror")

    r_c = CoupledCPD(
        K=K, max_iter=max_iter, tol=tol,
        perm_method=perm_method, rng=rng_c,
        store_jpt_recon_history=False,
    ).fit(jpts)

    base_kw = dict(
        K=K, max_iter=max_iter, tol=tol,
        init=init, init_epsilon=init_epsilon, warm_start=None,
        store_jpt_recon_history=False,
    )
    r_hard = PINV_BCD_CPD(
        **base_kw, rng=rng_h, lambda_T=0.0, perm_method=perm_method,
    ).fit(jpts)
    r_lam = PINV_BCD_CPD(
        **base_kw, rng=rng_lam, lambda_T=lambda_T, perm_method=perm_method,
    ).fit(jpts)
    r_nnls = NNLS_BCD_CPD(**base_kw, rng=rng_nnls, lambda_T=0.0).fit(jpts)
    r_mirror = Mirror_BCD_CPD(**base_kw, rng=rng_mirror, lambda_T=0.0).fit(jpts)
    r_struct = Structured_BCD_CPD(
        K=K, max_iter=max_iter, tol=tol, rng=rng_s,
        init=init, init_epsilon=init_epsilon, warm_start=None,
        lambda_T=0.0, perm_method=perm_method,
        store_jpt_recon_history=False,
    ).fit(jpts)

    return {
        "1a": r_c,
        "bcd+stacked_pinv": r_hard,
        "bcd+stacked_pinv_lambda": r_lam,
        "bcd+stacked_nnls": r_nnls,
        "bcd+stacked_mirror": r_mirror,
        "2b": r_struct,
    }


def trial_hard_variant_errors(
    hmm: HMM,
    jpts: List[np.ndarray],
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    lambda_T: float = 0.1,
    data: Optional[List[np.ndarray]] = None,
    include_bw: bool = False,
    bw_max_iter: int = 100,
    bw_max_samples: Optional[int] = None,
    problem_seed: Optional[int] = None,
    init_seed: Optional[int] = None,
    init_seeds: Optional[Mapping[str, int]] = None,
    **kwargs,
) -> List[TrialResult]:
    """GT-align and score each hard variant (+ optional BW)."""
    if perm_method is None:
        perm_method = default_perm_method(hmm.K)

    ps, default_init = resolve_trial_seeds(
        problem_seed=problem_seed, init_seed=init_seed, seed=seed,
    )
    results = fit_hard_variants(
        jpts, K=hmm.K, seed=default_init,
        max_iter=max_iter, tol=tol,
        perm_method=perm_method, lambda_T=lambda_T,
        init_seeds=init_seeds,
    )
    out: List[TrialResult] = [
        _score_aligned(
            name, results[name], hmm, perm_method,
            problem_seed=ps,
            init_seed=method_init_seed(default_init, init_seeds, name),
        )
        for name in HARD_VARIANT_METHODS
    ]
    return _maybe_bw_trial(
        out, hmm, data,
        include_bw=include_bw, seed=default_init, perm_method=perm_method,
        bw_max_iter=bw_max_iter, bw_max_samples=bw_max_samples,
        problem_seed=ps, init_seeds=init_seeds,
    )


def fit_spread_lambda_comparison(
    jpts: List[np.ndarray],
    K: int,
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
    init: str = "identity_perturbed",
    init_epsilon: float = 0.1,
    structured_alpha: float = DEFAULT_COUPLED_ALPHA,
    align_signal: str = "T",
    init_seeds: Optional[Mapping[str, int]] = None,
) -> Dict[str, "FitResult"]:
    """
    Fit Uncoupled, 1a, 2b (λ_T=0), and bcd/pinv at each λ_T (cold start).
    """
    if perm_method is None:
        perm_method = default_perm_method(K)

    init_map: Dict[str, int] = {}
    if init_seeds:
        for k, v in init_seeds.items():
            init_map[canonicalize_method(str(k))] = int(v)

    def _rng(method: str):
        return np.random.default_rng(
            method_init_seed(seed, init_map, canonicalize_method(method))
        )

    rng_u = _rng("Uncoupled")
    rng_c = _rng("1a")
    rng_s = _rng("2b")

    r_u = UncoupledCPD(
        K=K, max_iter=max_iter, tol=tol,
        perm_method=perm_method, rng=rng_u,
        store_jpt_recon_history=False,
    ).fit(jpts)
    r_c = CoupledCPD(
        K=K, max_iter=max_iter, tol=tol,
        perm_method=perm_method, rng=rng_c,
        store_jpt_recon_history=False,
    ).fit(jpts)

    struct_kw = dict(
        K=K, max_iter=max_iter, tol=tol, rng=rng_s,
        init=init, init_epsilon=init_epsilon, warm_start=None,
        lambda_T=0.0, alpha=structured_alpha,
        perm_method=perm_method, align_signal=align_signal,
        store_jpt_recon_history=False,
    )
    out: Dict[str, "FitResult"] = {
        "Uncoupled": r_u,
        "1a": r_c,
        "2b": Structured_BCD_CPD(**struct_kw).fit(jpts),
    }
    for lam in lambda_values:
        name = pinv_bcd_lambda_method_name(lam)
        out[name] = PINV_BCD_CPD(
            K=K, max_iter=max_iter, tol=tol, rng=_rng(name),
            init=init, init_epsilon=init_epsilon, warm_start=None,
            lambda_T=lam,
            perm_method=perm_method, align_signal=align_signal,
            store_jpt_recon_history=False,
        ).fit(jpts)
    return out


def fit_spread_lambda_structured_comparison(
    jpts: List[np.ndarray],
    K: int,
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
    init: str = "identity_perturbed",
    init_epsilon: float = 0.1,
    alpha: float = DEFAULT_COUPLED_ALPHA,
    align_signal: str = "T",
    init_seeds: Optional[Mapping[str, int]] = None,
    **kwargs,
) -> Dict[str, "FitResult"]:
    """Alias for ``fit_spread_lambda_comparison`` (Structured at λ_T=0)."""
    return fit_spread_lambda_comparison(
        jpts, K=K, seed=seed, max_iter=max_iter, tol=tol,
        perm_method=perm_method, lambda_values=lambda_values,
        init=init, init_epsilon=init_epsilon,
        structured_alpha=alpha,
        align_signal=align_signal,
        init_seeds=init_seeds,
    )


def trial_spread_lambda_errors(
    hmm: HMM,
    jpts: List[np.ndarray],
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
    structured_alpha: float = DEFAULT_COUPLED_ALPHA,
    data: Optional[List[np.ndarray]] = None,
    include_bw: bool = False,
    bw_max_iter: int = 100,
    bw_max_samples: Optional[int] = None,
    problem_seed: Optional[int] = None,
    init_seed: Optional[int] = None,
    init_seeds: Optional[Mapping[str, int]] = None,
    **kwargs,
) -> List[TrialResult]:
    """GT-align and score Uncoupled, Coupled, PINV_BCD at each λ_T (+ optional BW)."""
    if perm_method is None:
        perm_method = default_perm_method(hmm.K)

    ps, default_init = resolve_trial_seeds(
        problem_seed=problem_seed, init_seed=init_seed, seed=seed,
    )
    lam_tuple = tuple(lambda_values)
    methods = spread_lambda_methods(lam_tuple)
    results = fit_spread_lambda_comparison(
        jpts, K=hmm.K, seed=default_init,
        max_iter=max_iter, tol=tol,
        perm_method=perm_method, lambda_values=lam_tuple,
        structured_alpha=structured_alpha,
        init_seeds=init_seeds,
        **{k: v for k, v in kwargs.items() if k in ("init", "init_epsilon")},
    )
    out: List[TrialResult] = [
        _score_aligned(
            name, results[name], hmm, perm_method,
            problem_seed=ps,
            init_seed=method_init_seed(default_init, init_seeds, name),
        )
        for name in methods
    ]
    return _maybe_bw_trial(
        out, hmm, data,
        include_bw=include_bw, seed=default_init, perm_method=perm_method,
        bw_max_iter=bw_max_iter, bw_max_samples=bw_max_samples,
        problem_seed=ps, init_seeds=init_seeds,
    )


def trial_spread_lambda_structured_errors(
    hmm: HMM,
    jpts: List[np.ndarray],
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
    alpha: float = DEFAULT_COUPLED_ALPHA,
    data: Optional[List[np.ndarray]] = None,
    include_bw: bool = False,
    bw_max_iter: int = 100,
    bw_max_samples: Optional[int] = None,
    problem_seed: Optional[int] = None,
    init_seed: Optional[int] = None,
    init_seeds: Optional[Mapping[str, int]] = None,
    **kwargs,
) -> List[TrialResult]:
    """GT-align and score spread×λ sweep methods (Structured at λ_T=0)."""
    return trial_spread_lambda_errors(
        hmm, jpts, seed=seed, max_iter=max_iter, tol=tol,
        perm_method=perm_method, lambda_values=lambda_values,
        structured_alpha=alpha,
        data=data, include_bw=include_bw,
        bw_max_iter=bw_max_iter, bw_max_samples=bw_max_samples,
        problem_seed=problem_seed, init_seed=init_seed, init_seeds=init_seeds,
        **{k: v for k, v in kwargs.items() if k in ("init", "init_epsilon")},
    )


def make_sweep_range(
    lo: float,
    hi: float,
    n: int,
    *,
    scale: str = "linear",
    integer: bool = False,
) -> List:
    """
    Build a 1-D grid of ``n`` values from ``lo`` to ``hi`` inclusive.

    ``scale`` is ``'linear'`` or ``'log'``.  ``integer=True`` rounds each
    value to the nearest int, deduplicates, and sorts; the resulting grid
    will have <= ``n`` points if rounding collapses neighbours.
    """
    if n < 2:
        raise ValueError("need at least 2 points in the sweep range")
    if scale not in {"linear", "log"}:
        raise ValueError(f"unknown scale {scale!r}; use 'linear' or 'log'")
    if scale == "log":
        if lo <= 0 or hi <= 0:
            raise ValueError("log scale requires strictly positive bounds")
        grid = np.geomspace(lo, hi, n)
    else:
        grid = np.linspace(lo, hi, n)
    if integer:
        grid = np.unique(np.round(grid).astype(np.int64))
        return [int(v) for v in grid]
    return [float(v) for v in grid]


def resolve_sweep_values(
    explicit_values: Optional[List],
    *,
    lo: Optional[float],
    hi: Optional[float],
    n_points: int,
    scale: str,
    integer: bool,
    param_name: str,
) -> List:
    """
    Resolve the sweep grid for a given parameter.

    If ``explicit_values`` is non-empty, it wins.  Otherwise build a range
    from (lo, hi, n_points, scale).  Raises if neither is supplied.
    """
    if explicit_values:
        return list(explicit_values)
    if lo is None or hi is None:
        raise SystemExit(
            f"Provide either --{param_name}-values, or "
            f"--{param_name}-min and --{param_name}-max."
        )
    return make_sweep_range(lo, hi, n_points, scale=scale, integer=integer)


def configure_matplotlib() -> None:
    """Pick a non-interactive backend if no display is available."""
    import matplotlib
    if not os.environ.get("DISPLAY"):
        matplotlib.use("Agg")


def aggregate_sweep(
    sweep_values: List,
    results: Dict[str, Dict],
    methods: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Reduce raw trial results into per-method summary statistics.
    """
    if methods is None:
        methods = tuple(results.keys())
    V = len(sweep_values)
    summary: Dict[str, Dict[str, np.ndarray]] = {}
    for method in methods:
        means = np.zeros(V)
        stds = np.zeros(V)
        medians = np.zeros(V)
        q10 = np.zeros(V)
        q25 = np.zeros(V)
        q75 = np.zeros(V)
        q90 = np.zeros(V)
        trials: List[np.ndarray] = []
        for i in range(V):
            vals = np.asarray(results[method][i], dtype=float)
            trials.append(vals)
            if vals.size == 0:
                means[i] = np.nan
                stds[i] = np.nan
                medians[i] = np.nan
                q10[i] = np.nan
                q25[i] = np.nan
                q75[i] = np.nan
                q90[i] = np.nan
            else:
                means[i] = vals.mean()
                stds[i] = vals.std()
                medians[i] = np.median(vals)
                q10[i] = np.quantile(vals, 0.10)
                q25[i] = np.quantile(vals, 0.25)
                q75[i] = np.quantile(vals, 0.75)
                q90[i] = np.quantile(vals, 0.90)
        summary[method] = {
            "mean": means, "std": stds,
            "median": medians,
            "q10": q10, "q25": q25, "q75": q75, "q90": q90,
            "trials": trials,
        }
    return summary


def _attach_timing(
    summary: Dict[str, Dict[str, np.ndarray]],
    sweep_values: List,
    raw_time: Dict[str, Dict[int, List[float]]],
    methods: Tuple[str, ...],
) -> None:
    """Add per-method fit-time stats (mean over trials at each x) into ``summary``."""
    time_summary = aggregate_sweep(sweep_values, raw_time, methods=methods)
    for m in methods:
        summary[m]["time_mean"] = time_summary[m]["mean"]
        summary[m]["time_std"] = time_summary[m]["std"]
        summary[m]["time_median"] = time_summary[m]["median"]
        summary[m]["time_q10"] = time_summary[m]["q10"]
        summary[m]["time_q90"] = time_summary[m]["q90"]
        summary[m]["time_trials"] = time_summary[m]["trials"]


def _resume_jpt_times(
    results_path: Optional[str],
    sweep_values: List,
    *,
    resume: bool,
) -> Dict[int, List[float]]:
    """Load per-trial JPT build times from a checkpoint (or empty lists)."""
    n_values = len(sweep_values)
    empty = {i: [] for i in range(n_values)}
    if not resume or not results_path or not os.path.isfile(results_path):
        return empty
    try:
        with open(results_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return empty
    rows = payload.get("jpt_times")
    if not isinstance(rows, list):
        return empty
    out = {i: [] for i in range(n_values)}
    for i, vals in enumerate(rows):
        if i >= n_values:
            break
        out[i] = [
            float(x) if x is not None else float("nan")
            for x in (vals or [])
        ]
    return out


def _attach_jpt_timing(
    summary: Dict[str, Dict[str, np.ndarray]],
    sweep_values: List,
    raw_jpt: Dict[int, List[float]],
    methods: Tuple[str, ...],
) -> None:
    """
    Attach JPT build-time stats as a separate ``JPT`` series for runtime plots.

    CPD / Uncoupled fit times stay as fit-only; BW unchanged.  The shared
    JPT construction cost is plotted as its own colour-family series.
    """
    from hmm_lib.utils.plot.style import JPT_METHOD

    n = len(sweep_values)
    jpt_means = np.full(n, np.nan)
    jpt_stds = np.full(n, np.nan)
    jpt_med = np.full(n, np.nan)
    jpt_q10 = np.full(n, np.nan)
    jpt_q90 = np.full(n, np.nan)
    jpt_trials: List[np.ndarray] = []
    for i in range(n):
        vals = np.asarray(raw_jpt.get(i, []), dtype=float)
        jpt_trials.append(vals)
        if vals.size:
            jpt_means[i] = float(vals.mean())
            jpt_stds[i] = float(vals.std())
            jpt_med[i] = float(np.median(vals))
            jpt_q10[i] = float(np.quantile(vals, 0.10))
            jpt_q90[i] = float(np.quantile(vals, 0.90))
    for m in methods:
        if m not in summary:
            continue
        summary[m]["jpt_time_mean"] = jpt_means.copy()
        summary[m]["jpt_time_std"] = jpt_stds.copy()
        summary[m]["jpt_time_trials"] = list(jpt_trials)

    if not any(t.size for t in jpt_trials):
        return

    # Synthetic series so runtime panels can draw JPT with its own style.
    summary[JPT_METHOD] = {
        "mean": np.full(n, np.nan),
        "std": np.full(n, np.nan),
        "median": np.full(n, np.nan),
        "q10": np.full(n, np.nan),
        "q90": np.full(n, np.nan),
        "trials": [np.asarray([]) for _ in range(n)],
        "time_mean": jpt_means,
        "time_std": jpt_stds,
        "time_median": jpt_med,
        "time_q10": jpt_q10,
        "time_q90": jpt_q90,
        "time_trials": list(jpt_trials),
    }


def format_param_banner(
    meta: Optional[Mapping[str, Any]] = None,
    *,
    exclude: Optional[Iterable[str]] = None,
) -> str:
    """Compact bottom-banner string of fixed sweep parameters."""
    meta = dict(meta or {})
    base = dict(meta.get("base_config") or {})
    keys = (
        ("K", "K"), ("D", "D"), ("N", "N"), ("m", "m"),
        ("epsilon", "ε"), ("emission_spread", "spread"),
        ("n_trials", "runs"), ("signal_std", "σ_sig"),
    )
    skip = set(exclude or ())
    override = str(meta.get("override_param") or "")
    parts: List[str] = []
    for key, label in keys:
        if key in skip or key == override:
            continue
        val = meta.get(key, base.get(key))
        if val is None:
            continue
        if key == "m":
            try:
                parts.append(f"{label}={int(val):,}")
            except (TypeError, ValueError):
                parts.append(f"{label}={val}")
        elif isinstance(val, float):
            parts.append(f"{label}={val:g}")
        else:
            parts.append(f"{label}={val}")
    scaling = meta.get("companion_scaling")
    if scaling and scaling not in ("none", "", "isolated"):
        parts.append(f"scaling={scaling}")
    return "   ".join(parts)


def short_sweep_title(param_label: str) -> str:
    """Short plot title without embedding fixed parameters."""
    return f"HMM reconstruction error vs {param_label}"


# Sweep figure typography (~50% larger than the previous defaults).
_FS_SCALE = 1.5
_FS_BANNER = 8 * _FS_SCALE          # 12
_FS_SUPTITLE = 12 * _FS_SCALE       # 18
_FS_AX_TITLE = 10 * _FS_SCALE       # 15
_FS_AX_TITLE_LG = 11 * _FS_SCALE    # 16.5
_FS_LEGEND = 8 * _FS_SCALE          # 12
_FS_TICK = 9 * _FS_SCALE            # 13.5
_FS_TICK_ROT = 8 * _FS_SCALE        # 12
_FS_AXIS_LABEL = 10 * _FS_SCALE     # 15
_FS_ANNOT = 8 * _FS_SCALE           # 12
_FS_FOOTNOTE = 7.5 * _FS_SCALE      # 11.25


def _style_axes_fonts(ax) -> None:
    """Axis / tick label sizes for sweep panels."""
    ax.tick_params(axis="both", which="major", labelsize=_FS_TICK)
    ax.tick_params(axis="both", which="minor", labelsize=_FS_TICK_ROT)
    ax.xaxis.label.set_size(_FS_AXIS_LABEL)
    ax.yaxis.label.set_size(_FS_AXIS_LABEL)


def _add_param_banner(fig, banner: Optional[str]) -> None:
    """Draw a small parameter strip at the bottom of the figure."""
    if not banner:
        return
    try:
        eng = fig.get_layout_engine()
        if eng is not None and hasattr(eng, "set"):
            # Leave room for banner (bottom) and suptitle (top).
            eng.set(rect=(0.02, 0.06, 0.98, 0.90))
    except Exception:
        pass
    fig.text(
        0.5, 0.015, banner,
        ha="center", va="bottom",
        fontsize=_FS_BANNER, color="0.35",
        family="sans-serif",
    )


def _apply_figure_title(fig, title: str) -> None:
    """Suptitle with reserved top margin (avoids overlap with subplot titles)."""
    fig.suptitle(title, fontsize=_FS_SUPTITLE, fontweight="bold", y=0.995)
    try:
        eng = fig.get_layout_engine()
        if eng is not None and hasattr(eng, "set"):
            eng.set(rect=(0.02, 0.05, 0.98, 0.90))
    except Exception:
        pass


def _save_figure(fig, path: Optional[str], show: bool = False) -> None:
    """Save a vector PDF (single crisp artifact per plot)."""
    import matplotlib.pyplot as plt

    if path:
        base, _ = os.path.splitext(path)
        pdf_path = f"{base}.pdf"
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        print(f"  Saved {pdf_path}")
    if show:
        plt.show()
    plt.close(fig)


def _has_timing(
    summary: Dict[str, Dict[str, np.ndarray]],
    methods: Tuple[str, ...],
) -> bool:
    return bool(methods) and "time_mean" in summary.get(methods[0], {})


def _format_sweep_value(v) -> str:
    """Pretty-print a sweep-axis value (int or float) in <= 10 chars."""
    if isinstance(v, (int, np.integer)):
        return f"{int(v):>10d}"
    f = float(v)
    if f == 0.0:
        return f"{0.0:>10.4f}"
    a = abs(f)
    if 1e-3 <= a < 1e4:
        return f"{f:>10.4f}"
    return f"{f:>10.3e}"


def print_sweep_table(
    param_name: str,
    sweep_values: List,
    summary: Dict[str, Dict[str, np.ndarray]],
    methods: Optional[Tuple[str, ...]] = None,
) -> None:
    """Print a compact mean +/- std table over the sweep."""
    if methods is None:
        methods = ordered_sweep_methods(summary.keys())
    else:
        methods = ordered_sweep_methods(methods)
    header = f"{param_name:>10s} | " + " | ".join(
        f"{method_legend(m):>22s}" for m in methods
    )
    print(header)
    print("-" * len(header))
    for i, v in enumerate(sweep_values):
        row = f"{_format_sweep_value(v)} | "
        cells = []
        for m in methods:
            cells.append(
                f"{summary[m]['mean'][i]:>9.4f} +/- {summary[m]['std'][i]:>7.4f}"
            )
        row += " | ".join(cells)
        print(row)


# ---------------------------------------------------------------------------
# Sweep runner (parallel over trials for one sweep value)
# ---------------------------------------------------------------------------

PROBLEM_KEYS = frozenset({"K", "D", "N", "m", "epsilon", "emission_spread"})


def _split_config(cfg: Dict) -> Tuple[Dict, Dict]:
    problem_cfg = {k: v for k, v in cfg.items() if k in PROBLEM_KEYS}
    solver_cfg = {k: v for k, v in cfg.items() if k not in PROBLEM_KEYS}
    return problem_cfg, solver_cfg


def run_sweep(
    sweep_name: str,
    sweep_values: List,
    n_trials: int,
    base_config: Dict,
    override_param: str,
    seeds: Optional[List[int]] = None,
    verbose: bool = True,
    show_progress: bool = True,
    include_bw: bool = False,
    bw_max_iter: int = 100,
    bw_max_samples: Optional[int] = None,
    bw_runs: Optional[int] = None,
    bw_max_trial_sec: Optional[float] = 300.0,
    results_path: Optional[str] = None,
    resume: bool = False,
    meta: Optional[Dict[str, Any]] = None,
    plot: Optional[Dict[str, Any]] = None,
    param_name: Optional[str] = None,
    use_cache: bool = True,
    force_regenerate: bool = False,
    cache_dir: Optional[str] = None,
    companion_scaling: str = "none",
) -> Tuple[List, Dict[str, Dict[str, np.ndarray]]]:
    """
    For each value in ``sweep_values``, set ``base_config[override_param] = v``,
    run ``n_trials`` independent random HMMs and fit all CP methods, then
    aggregate the per-method totals.

    Pass ``include_bw=True`` to also fit multistream Baum–Welch on the same
    sampled sequences (optional; much slower).  ``bw_runs`` caps how many of
    the ``n_trials`` indices also run BW (default: all).

    If ``results_path`` is set, per-trial errors/times are checkpointed to JSON
    after every trial (crash-safe).  Pass ``resume=True`` to skip completed
    trials from an existing file.

    JPT disk cache (default on): see ``make_problem`` / ``--force-regenerate-jpts``.
    """
    if seeds is None:
        seeds = list(range(n_trials))
    assert len(seeds) >= n_trials, "Need at least n_trials seeds."

    methods = with_optional_bw(active_cp_methods(), include_bw)
    return _run_sweep_loop(
        sweep_name=sweep_name,
        param_name=param_name or sweep_name,
        sweep_values=sweep_values,
        n_trials=n_trials,
        base_config=base_config,
        override_param=override_param,
        seeds=seeds,
        methods=methods,
        trial_fn=None,
        verbose=verbose,
        show_progress=show_progress,
        include_bw=include_bw,
        bw_max_iter=bw_max_iter,
        bw_max_samples=bw_max_samples,
        bw_runs=bw_runs,
        bw_max_trial_sec=bw_max_trial_sec,
        results_path=results_path,
        resume=resume,
        meta=meta,
        plot=plot,
        use_cache=use_cache,
        force_regenerate=force_regenerate,
        cache_dir=cache_dir,
        companion_scaling=companion_scaling,
    )


def run_custom_sweep(
    sweep_name: str,
    sweep_values: List,
    n_trials: int,
    base_config: Dict,
    override_param: str,
    trial_fn,
    methods: Tuple[str, ...],
    seeds: Optional[List[int]] = None,
    verbose: bool = True,
    show_progress: bool = True,
    include_bw: bool = False,
    bw_max_iter: int = 100,
    bw_max_samples: Optional[int] = None,
    bw_runs: Optional[int] = None,
    bw_max_trial_sec: Optional[float] = 300.0,
    results_path: Optional[str] = None,
    resume: bool = False,
    meta: Optional[Dict[str, Any]] = None,
    plot: Optional[Dict[str, Any]] = None,
    param_name: Optional[str] = None,
    use_cache: bool = True,
    force_regenerate: bool = False,
    cache_dir: Optional[str] = None,
) -> Tuple[List, Dict[str, Dict[str, np.ndarray]]]:
    """
    Generic sweep runner: ``trial_fn(hmm, jpts, data=..., **solver_cfg) -> List[TrialResult]``.

    When ``include_bw`` is True, ``BW_multistream`` is appended to ``methods`` and
    ``data`` / BW kwargs are passed into ``trial_fn`` (which should forward them
    to ``_maybe_bw_trial`` / the ``trial_*`` helpers).  ``bw_runs`` caps how many
    trial indices per sweep point also run BW (default: all).

    See ``run_sweep`` for ``results_path`` / ``resume`` JSON checkpointing.
    """
    if seeds is None:
        seeds = list(range(n_trials))
    assert len(seeds) >= n_trials

    methods = with_optional_bw(methods, include_bw)
    return _run_sweep_loop(
        sweep_name=sweep_name,
        param_name=param_name or sweep_name,
        sweep_values=sweep_values,
        n_trials=n_trials,
        base_config=base_config,
        override_param=override_param,
        seeds=seeds,
        methods=methods,
        trial_fn=trial_fn,
        verbose=verbose,
        show_progress=show_progress,
        include_bw=include_bw,
        bw_max_iter=bw_max_iter,
        bw_max_samples=bw_max_samples,
        bw_runs=bw_runs,
        bw_max_trial_sec=bw_max_trial_sec,
        results_path=results_path,
        resume=resume,
        meta=meta,
        plot=plot,
        use_cache=use_cache,
        force_regenerate=force_regenerate,
        cache_dir=cache_dir,
    )


def _run_sweep_loop(
    *,
    sweep_name: str,
    param_name: str,
    sweep_values: List,
    n_trials: int,
    base_config: Dict,
    override_param: str,
    seeds: List[int],
    methods: Tuple[str, ...],
    trial_fn,
    verbose: bool,
    show_progress: bool,
    include_bw: bool,
    bw_max_iter: int,
    bw_max_samples: Optional[int],
    bw_runs: Optional[int] = None,
    bw_max_trial_sec: Optional[float] = 300.0,
    results_path: Optional[str],
    resume: bool,
    meta: Optional[Dict[str, Any]],
    plot: Optional[Dict[str, Any]],
    use_cache: bool = True,
    force_regenerate: bool = False,
    cache_dir: Optional[str] = None,
    companion_scaling: str = "none",
) -> Tuple[List, Dict[str, Dict[str, np.ndarray]]]:
    """Shared trial loop for ``run_sweep`` / ``run_custom_sweep``."""
    bw_runs_eff = (
        n_trials if bw_runs is None else max(0, min(int(bw_runs), n_trials))
    )
    raw, raw_time, n_skipped, problem_seeds, methods = try_resume_raw(
        results_path,
        sweep_values=sweep_values,
        methods=methods,
        resume=resume,
        expected_meta={
            **dict(base_config),
            "override_param": override_param,
            **(meta or {}),
        },
    )
    raw_jpt = _resume_jpt_times(results_path, sweep_values, resume=resume)

    meta_out = dict(meta or {})
    meta_out.setdefault("n_trials", n_trials)
    meta_out.setdefault("override_param", override_param)
    meta_out.setdefault("base_config", dict(base_config))
    meta_out.setdefault("seeds", list(seeds[:n_trials]))
    meta_out.setdefault("init_seed_policy", "same_as_problem")
    meta_out["include_bw"] = bool(include_bw)
    meta_out["bw_runs"] = int(bw_runs_eff)
    meta_out["bw_max_iter"] = int(bw_max_iter)
    if bw_max_samples is not None:
        meta_out["bw_max_samples"] = int(bw_max_samples)
    meta_out["jpt_use_cache"] = bool(use_cache)
    meta_out["jpt_force_regenerate"] = bool(force_regenerate)
    if cache_dir is not None:
        meta_out["jpt_cache_dir"] = str(cache_dir)
    meta_out["companion_scaling"] = str(companion_scaling)
    bw_policy = BwTrialPolicy.from_meta(
        include_bw, bw_runs_eff, meta_out, max_trial_sec=bw_max_trial_sec,
    )
    meta_out.update(bw_policy.meta_updates())

    from tests.common.sweep_scaling import companion_overrides

    cache_kw = dict(
        use_cache=use_cache,
        force_regenerate=force_regenerate,
        cache_dir=cache_dir,
    )

    if include_bw:
        _backfill_bw_multistream(
            raw=raw,
            raw_time=raw_time,
            problem_seeds=problem_seeds,
            methods=methods,
            sweep_values=sweep_values,
            n_trials=n_trials,
            seeds=list(seeds[:n_trials]),
            base_config=base_config,
            override_param=override_param,
            bw_runs_eff=bw_runs_eff,
            bw_max_iter=bw_max_iter,
            bw_max_samples=bw_max_samples,
            bw_policy=bw_policy,
            results_path=results_path,
            sweep_name=sweep_name,
            param_name=param_name,
            meta_out=meta_out,
            plot=plot,
            companion_scaling=companion_scaling,
            **cache_kw,
        )

    total = len(sweep_values) * n_trials
    bar = tqdm(
        total=total,
        desc=f"sweep[{sweep_name}]",
        unit="trial",
        disable=not show_progress,
        leave=True,
        initial=n_skipped,
    )
    done = n_skipped

    for i, v in enumerate(sweep_values):
        cfg = dict(base_config)
        cfg[override_param] = v
        cfg.update(
            companion_overrides(
                override_param, v, base_config, profile=companion_scaling,
            )
        )
        problem_cfg, solver_cfg = _split_config(cfg)
        effective_m = int(cfg.get("m", base_config.get("m", 0)))
        for j in range(n_trials):
            if _trial_already_done(raw, methods, i, j):
                continue

            if j < len(problem_seeds[i]):
                problem_seed = int(problem_seeds[i][j])
            else:
                problem_seed = int(seeds[j])
            include_bw_trial = bw_policy.should_run(j, effective_m)
            with quiet_nested_tqdm():
                t_trial0 = time.perf_counter()
                hmm, jpts, data, jpt_s = _unpack_problem(
                    make_problem(seed=problem_seed, **problem_cfg, **cache_kw)
                )
                if trial_fn is None:
                    trials = trial_errors(
                        hmm, jpts,
                        problem_seed=problem_seed,
                        max_iter=solver_cfg.get("max_iter", 500),
                        tol=solver_cfg.get("tol", 1e-15),
                        hard_lambda_T=solver_cfg.get("hard_lambda_T", 0.0),
                        data=data,
                        include_bw=include_bw_trial,
                        bw_max_iter=bw_max_iter,
                        bw_max_samples=bw_max_samples,
                    )
                else:
                    trials = trial_fn(
                        hmm, jpts,
                        seed=problem_seed,
                        problem_seed=problem_seed,
                        data=data,
                        include_bw=include_bw_trial,
                        bw_max_iter=bw_max_iter,
                        bw_max_samples=bw_max_samples,
                        **solver_cfg,
                    )
                duration_s = time.perf_counter() - t_trial0

            # Panel expansion / resume: fill missing / None-padded slots only.
            if len(raw_jpt[i]) <= j or not _is_finite_score(
                raw_jpt[i][j] if len(raw_jpt[i]) > j else None
            ):
                _store_trial_slot(raw_jpt[i], j, float(jpt_s))
            for tr in trials:
                err_row = raw[tr.method][i]
                time_row = raw_time[tr.method][i]
                missing = (
                    len(err_row) <= j
                    or not _is_finite_score(err_row[j])
                )
                if missing:
                    _store_trial_slot(err_row, j, tr.total_err)
                    _store_trial_slot(time_row, j, tr.elapsed_s)
                    if tr.method == BW_METHOD:
                        bw_policy.record_bw(tr.elapsed_s, effective_m)
            if len(problem_seeds[i]) == j:
                problem_seeds[i].append(problem_seed)
            meta_out.update(bw_policy.meta_updates())

            done += 1
            trial_scores = {tr.method: float(tr.total_err) for tr in trials}
            eta_s = duration_s * (total - done)
            _log_trial_line(
                sweep_name=sweep_name, value=v, trial_idx=j,
                n_trials=n_trials, done=done, total=total,
                trial_scores=trial_scores, methods=methods,
                duration_s=duration_s, eta_s=eta_s,
            )
            bar.set_postfix_str(
                f"{sweep_name}={v}  dt={duration_s:.0f}s  "
                + "  ".join(f"{m[0]}={trial_scores[m]:.3f}" for m in methods
                            if m in trial_scores),
                refresh=False,
            )
            bar.update(1)

            if results_path:
                fits_dir = fits_dir_for_results_json(results_path)
                for tr in trials:
                    save_trial_fit_artifact(
                        fits_dir, i, j, tr, sweep_value=v,
                    )
                save_sweep_results(
                    results_path,
                    sweep_name=sweep_name,
                    param_name=param_name,
                    sweep_values=sweep_values,
                    methods=methods,
                    raw=raw,
                    raw_time=raw_time,
                    meta=meta_out,
                    plot=plot,
                    problem_seeds=problem_seeds,
                    raw_jpt=raw_jpt,
                )

    bar.close()

    if verbose:
        for i, v in enumerate(sweep_values):
            means = {m: float(np.mean(raw[m][i])) for m in methods}
            print(
                f"  [{sweep_name}={v}]  "
                + "  ".join(f"{m}={means[m]:.4f}" for m in methods)
            )

    summary = aggregate_sweep(sweep_values, raw, methods=methods)
    _attach_timing(summary, sweep_values, raw_time, methods)
    _attach_jpt_timing(summary, sweep_values, raw_jpt, methods)

    if results_path:
        save_sweep_results(
            results_path,
            sweep_name=sweep_name,
            param_name=param_name,
            sweep_values=sweep_values,
            methods=methods,
            raw=raw,
            raw_time=raw_time,
            meta=meta_out,
            plot=plot,
            summary=summary,
            problem_seeds=problem_seeds,
            raw_jpt=raw_jpt,
        )
        print(f"Saved sweep results → {results_path}")
        print(f"Fit artifacts       → {fits_dir_for_results_json(results_path)}/")

    return sweep_values, summary


_PALETTE = _DEFAULT_PALETTE


def _safe_lower(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Clip the lower band so it stays positive on log axes."""
    return np.maximum(arr, eps)


def _normalize_plot_style(style: str) -> str:
    """Map legacy ``band`` / ``both`` onto ``errorbar`` (band plots removed)."""
    s = str(style or "errorbar").lower()
    if s in {"band", "both"}:
        return "errorbar"
    if s in {"errorbar", "box"}:
        return s
    raise ValueError(f"unknown style {style!r}; use errorbar/box")


def _legend_outside_right(
    fig,
    axes,
    *,
    fontsize: float = _FS_LEGEND,
    ncol: int = 1,
) -> None:
    """
    Single legend to the right of the figure (outside the data area).

    ``axes`` may be one Axes or a sequence; handles are merged in order
    with duplicate labels dropped — so stacked error/time panels share
    one legend instead of covering the data.
    """
    if not isinstance(axes, (list, tuple)):
        axes = (axes,)
    uniq_h, uniq_l = [], []
    seen = set()
    for ax in axes:
        if ax is None:
            continue
        handles, labels = ax.get_legend_handles_labels()
        for h, lab in zip(handles, labels):
            if not lab or lab in seen:
                continue
            seen.add(lab)
            uniq_h.append(h)
            uniq_l.append(lab)
    if not uniq_h:
        return
    fig.legend(
        uniq_h, uniq_l,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        bbox_transform=fig.transFigure,
        framealpha=0.9,
        fontsize=fontsize,
        ncol=ncol,
        borderaxespad=0.0,
        handlelength=2.2,
    )

def _timing_summary_view(
    summary: Dict[str, Dict[str, np.ndarray]],
    methods: Tuple[str, ...],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Remap ``time_*`` fields onto the usual mean/std/trials keys for plotting."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for m in methods:
        s = summary[m]
        out[m] = {
            "mean": s["time_mean"],
            "std": s["time_std"],
            "median": s.get("time_median", s["time_mean"]),
            "q10": s["time_q10"],
            "q90": s["time_q90"],
            "trials": s["time_trials"],
        }
    return out


def _method_line_kwargs(
    method: str,
    index: int,
    palette: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Colour + marker kwargs for errorbar / plot lines."""
    pal = palette or _PALETTE
    props = method_marker_props(method, index)
    color = pal.get(method, props["color"])
    props = dict(props)
    props["color"] = color
    if props.get("fillstyle") == "none":
        props["markeredgecolor"] = color
        props["markerfacecolor"] = "none"
    else:
        props["markerfacecolor"] = color
        props["markeredgecolor"] = color
    props["ls"] = METHOD_LINESTYLES.get(method, method_linestyle(method, index))
    return props


def _format_box_tick(v: float, *, log_x: bool) -> str:
    """Compact tick label for a sweep value on clustered box plots."""
    if v in ("inf", "Inf", "Infinity"):
        return "∞"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "∞"
    if isinstance(v, (int, np.integer)) or f.is_integer():
        iv = int(round(f))
        if abs(iv) >= 1000:
            return f"{iv:.0e}"
        return str(iv)
    a = abs(f)
    if log_x or a >= 1e3 or (a > 0 and a < 1e-2):
        return f"{f:.2g}"
    if a >= 10:
        return f"{f:.3g}"
    return f"{f:.3g}"


def _finite_x_for_plot(sweep_values) -> np.ndarray:
    """
    Map sweep centers to finite x for plotting (esp. log axes).

    Non-finite values (e.g. SNR = ∞ for zero noise) are placed one geometric
    step past the largest finite center so they sit at the clean end of a
    log axis.
    """
    raw = []
    for v in sweep_values:
        if v in ("inf", "Inf", "Infinity"):
            raw.append(math.inf)
        else:
            try:
                raw.append(float(v))
            except (TypeError, ValueError):
                raw.append(math.nan)
    x = np.asarray(raw, dtype=float)
    if x.size == 0:
        return x
    finite = x[np.isfinite(x) & (x > 0)]
    if finite.size == 0:
        # Fall back: replace non-finite with 1.0 so something renders.
        return np.where(np.isfinite(x), x, 1.0)
    hi = float(np.max(finite))
    if finite.size >= 2:
        lo = float(np.min(finite))
        step = (hi / lo) ** (1.0 / (finite.size - 1)) if lo > 0 else 2.0
    else:
        step = 2.0
    proxy = hi * step
    return np.where(np.isfinite(x), x, proxy)


def _apply_exact_xticks(ax, sweep_values, *, log_x: bool) -> None:
    """Place major ticks exactly at run sweep values (no auto decade ticks)."""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    x = _finite_x_for_plot(sweep_values)
    if x.size == 0:
        return
    labels = [_format_box_tick(v, log_x=log_x) for v in sweep_values]
    rotate = len(x) > 12
    ax.xaxis.set_major_locator(FixedLocator(x))
    ax.xaxis.set_major_formatter(FixedFormatter(labels))
    ax.xaxis.set_minor_locator(NullLocator())
    for label in ax.get_xticklabels():
        label.set_rotation(45 if rotate else 0)
        label.set_ha("right" if rotate else "center")
        label.set_fontsize(_FS_TICK_ROT if rotate else _FS_TICK)


def perm_switch_x(
    sweep_values,
    *,
    brute_max_K: int = DEFAULT_PERM_BRUTE_MAX_K,
    categorical: bool = False,
) -> Optional[float]:
    """
    X position of the brute → QAP switch, or ``None`` if the sweep does not
    span both sides of the cutoff.

    For continuous axes the line sits at ``brute_max_K + 0.5`` (between
    ``K=6`` and ``K=7``).  For categorical box plots it sits midway between
    the group centers of those two K values.
    """
    vals = np.asarray(sweep_values, dtype=float)
    if vals.size == 0:
        return None
    lo = float(brute_max_K)
    hi = float(brute_max_K + 1)
    has_lo = np.any(vals <= lo)
    has_hi = np.any(vals >= hi)
    if not (has_lo and has_hi):
        return None
    if not categorical:
        return lo + 0.5
    # Box plots use 0..n-1 group indices over the plotted values.
    idx_lo = [i for i, v in enumerate(vals) if abs(v - lo) < 1e-9]
    idx_hi = [i for i, v in enumerate(vals) if abs(v - hi) < 1e-9]
    if not idx_lo or not idx_hi:
        # Nearest values on each side of the cut.
        below = [(i, v) for i, v in enumerate(vals) if v <= lo]
        above = [(i, v) for i, v in enumerate(vals) if v >= hi]
        if not below or not above:
            return None
        i_lo = max(below, key=lambda t: t[1])[0]
        i_hi = min(above, key=lambda t: t[1])[0]
        return 0.5 * (float(i_lo) + float(i_hi))
    return 0.5 * (float(idx_lo[-1]) + float(idx_hi[0]))


def draw_perm_switch(
    fig,
    axes,
    sweep_values,
    *,
    brute_max_K: int = DEFAULT_PERM_BRUTE_MAX_K,
    categorical: bool = False,
    with_footnote: bool = True,
) -> None:
    """
    Draw a vertical cutoff and a figure footnote for the default
    brute (``K <= brute_max_K``) → QAP (``K >= brute_max_K+1``) switch.
    """
    xcut = perm_switch_x(
        sweep_values, brute_max_K=brute_max_K, categorical=categorical,
    )
    if xcut is None:
        return

    ax_list = list(axes) if np.ndim(axes) else [axes]
    for ax in ax_list:
        if ax is None:
            continue
        ax.axvline(
            xcut, color="0.25", ls="--", lw=1.4, zorder=4, alpha=0.9,
        )
        ax.text(
            xcut, 0.98, "brute → QAP",
            transform=ax.get_xaxis_transform(),
            rotation=90, va="top", ha="right",
            fontsize=_FS_ANNOT, color="0.25", fontweight="bold",
            clip_on=False,
        )

    if not with_footnote:
        return

    note = (
        f"* Cross-channel T-alignment switches at K={brute_max_K}: "
        f"brute-force for K≤{brute_max_K} "
        f"(exact, O(K!·K²)); QAP/FAQ for K≥{brute_max_K + 1} "
        f"because brute becomes prohibitive."
    )
    fig.text(
        0.5, 0.01, note,
        ha="center", va="bottom", fontsize=_FS_FOOTNOTE, style="italic",
        color="0.25",
    )


# Back-compat alias (avoid shadowing bool params named annotate_perm_switch).
annotate_perm_switch = draw_perm_switch


def _populated_sweep_indices(
    summary: Dict[str, Dict[str, np.ndarray]],
    methods: Tuple[str, ...],
    n_values: int,
) -> List[int]:
    """Indices with at least one finite trial for any method."""
    out: List[int] = []
    for i in range(n_values):
        for m in methods:
            vals = np.asarray(summary[m]["trials"][i], dtype=float)
            if vals.size and np.any(np.isfinite(vals)):
                out.append(i)
                break
    return out


def _plot_box(
    ax, x, summary, *, log_y: bool, log_x: bool, methods: Tuple[str, ...],
    palette: Optional[Dict[str, str]] = None,
    box_alpha: float = 0.78,
) -> None:
    """
    Clustered box plots: one group per sweep value, methods side-by-side.

    Box = Q1–Q3 (IQR; grows with trial spread ≈ std).  Whiskers use Tukey's
    rule (1.5×IQR) and end at the most extreme **non-outlier** trial
    (min/max of points inside the fences) — not fixed percentiles.
    Markers are only true outliers beyond those fences; tightly packed
    runs (typical at n≈10) usually show none.  With a single trial the
    box collapses to a short stub.
    """
    x = np.asarray(x, dtype=float)
    populated = _populated_sweep_indices(summary, methods, len(x))
    if not populated:
        return

    n_methods = len(methods)
    cluster_width = 0.82
    box_w = cluster_width / max(n_methods, 1)
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * box_w

    pal = palette or _PALETTE
    centers = np.arange(len(populated), dtype=float)
    tick_labels = [_format_box_tick(float(x[i]), log_x=log_x) for i in populated]

    # Separators between x-groups (~70% as dark as the previous strong lines).
    for left, right in zip(centers[:-1], centers[1:]):
        ax.axvline(
            0.5 * (left + right),
            color="0.37", alpha=0.76, lw=1.05, zorder=0,
        )

    for k, m in enumerate(methods):
        color = pal.get(m, method_color(m, k))
        props = _method_line_kwargs(m, k, palette)
        marker = props["marker"]
        positions: List[float] = []
        data: List[np.ndarray] = []
        raw_trials: List[np.ndarray] = []
        for g, i in enumerate(populated):
            vals = np.asarray(summary[m]["trials"][i], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            if log_y:
                vals = _safe_lower(vals)
            raw_trials.append(vals.copy())
            plot_vals = vals
            if vals.size == 1:
                v = float(vals[0])
                if log_y:
                    plot_vals = np.array([v / (1.0 + 0.04), v, v * (1.0 + 0.04)])
                else:
                    eps = max(abs(v) * 0.04, 1e-12)
                    plot_vals = np.array([v - eps, v, v + eps])
            positions.append(float(centers[g] + offsets[k]))
            data.append(plot_vals)

        if not data:
            continue

        bp = ax.boxplot(
            data, positions=positions, widths=box_w * 0.85,
            patch_artist=True, manage_ticks=False,
            showfliers=True, whis=1.5,
            flierprops=dict(
                marker=marker,
                markersize=6.0,
                markerfacecolor=props.get("markerfacecolor", color),
                markeredgecolor=props.get("markeredgecolor", color),
                markeredgewidth=props.get("markeredgewidth", 1.2),
                fillstyle=props.get("fillstyle", "full"),
                alpha=1.0,
                linestyle="none",
                zorder=3,
            ),
            zorder=2,
        )
        for patch in bp["boxes"]:
            # Pale fill; full-strength edge matches markers / median line.
            patch.set_facecolor(pale_color(color, mix=0.55))
            patch.set_alpha(box_alpha)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.35)
            patch.set_zorder(2)
        for elt in ("whiskers", "caps"):
            for line in bp[elt]:
                line.set_color(color)
                line.set_alpha(1.0)
                line.set_linewidth(1.25)
                line.set_zorder(2)
        for line in bp["medians"]:
            line.set_color("0.15")
            line.set_alpha(1.0)
            line.set_linewidth(1.2)
            line.set_zorder(2)
        # Hide fliers for single-trial stubs (synthetic spread is not real data).
        for fl, vals in zip(bp["fliers"], raw_trials):
            if vals.size < 2:
                fl.set_data([], [])

        ax.plot(
            [], [], linestyle="none", markersize=7,
            label=method_legend(m),
            **{k: props[k] for k in (
                "marker", "fillstyle", "markerfacecolor",
                "markeredgecolor", "markeredgewidth", "color",
            )},
        )

    ax.set_xticks(centers)
    ax.set_xticklabels(tick_labels, rotation=45 if len(populated) > 10 else 0,
                       ha="right" if len(populated) > 10 else "center",
                       fontsize=_FS_TICK_ROT if len(populated) > 10 else _FS_TICK)
    ax.set_xlim(centers[0] - 0.6, centers[-1] + 0.6)
    ax.grid(True, axis="y", alpha=0.3, which="both", zorder=0)
    ax.tick_params(axis="y", which="major", labelsize=_FS_TICK)
    ax.yaxis.label.set_size(_FS_AXIS_LABEL)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)


def _plot_time(
    ax,
    x: np.ndarray,
    summary: Dict[str, Dict[str, np.ndarray]],
    *,
    methods: Tuple[str, ...],
    palette: Optional[Dict[str, str]] = None,
    log_x: bool = False,
    log_y: bool = True,
    line_alpha: float = 1.0,
) -> None:
    """Fit / JPT wall time: median with 10–90% caps (same style as error)."""
    faint = {"Uncoupled", "1a", BW_METHOD}
    x = _finite_x_for_plot(x)
    all_lo: List[np.ndarray] = []
    all_hi: List[np.ndarray] = []
    for i, m in enumerate(methods):
        s = summary[m]
        if "time_mean" not in s and "time_median" not in s:
            continue
        props = _method_line_kwargs(m, i, palette)
        if "time_median" in s and "time_q10" in s and "time_q90" in s:
            center = np.asarray(s["time_median"], dtype=float)
            lo = np.asarray(s["time_q10"], dtype=float)
            hi = np.asarray(s["time_q90"], dtype=float)
        else:
            center = np.asarray(s["time_mean"], dtype=float)
            std = np.asarray(s.get("time_std", np.zeros_like(center)), dtype=float)
            lo, hi = _errorbar_bounds(center, std, log_y=log_y)
        # Drop non-positive centers on log axes (legacy zero JPT cache times).
        mask = np.isfinite(center) & np.isfinite(lo) & np.isfinite(hi)
        if log_y:
            mask = mask & (center > 0) & (hi > 0)
            lo = np.where(mask, np.maximum(lo, 1e-12), lo)
            lo = np.where(mask, np.minimum(lo, center), lo)
            hi = np.where(mask, np.maximum(hi, center), hi)
        if not np.any(mask):
            continue
        all_lo.append(lo[mask])
        all_hi.append(hi[mask])
        xm, ym = x[mask], center[mask]
        yerr = np.vstack([
            np.clip(ym - lo[mask], 0.0, None),
            np.clip(hi[mask] - ym, 0.0, None),
        ])
        alpha = (0.40 * line_alpha) if m in faint else line_alpha
        zorder = 1 if m in faint else 3
        ax.errorbar(
            xm, ym, yerr=yerr,
            lw=2.0 if m in faint else 2.4, ms=5.5 if m in faint else 6.5,
            capsize=3.0, capthick=1.15, elinewidth=1.15,
            label=method_legend(m), zorder=zorder, alpha=alpha,
            **{k: props[k] for k in (
                "color", "ls", "marker", "fillstyle",
                "markerfacecolor", "markeredgecolor", "markeredgewidth",
            )},
        )
    ax.set_ylabel("Median time (s)")
    ax.set_title(
        "Runtime (median; bars = 10–90%; JPT = shared build, all N)",
        fontsize=_FS_AX_TITLE, fontweight="bold",
    )
    ax.grid(True, alpha=0.3, which="both")
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if all_lo and all_hi:
        _set_data_axis_limits(
            ax, x[np.isfinite(x)], np.concatenate(all_lo), np.concatenate(all_hi),
            log_x=log_x, log_y=log_y,
        )


def _box_save_path(save_path: Optional[str]) -> Optional[str]:
    """Derive ``…_box.pdf`` next to the main figure path.

    Style suffixes on the primary stem (``_errorbar``, ``_band``, ``_time``,
    ``_box``) are stripped so the companion is always ``{sweep}_box.pdf``,
    never ``{sweep}_errorbar_box.pdf``.
    """
    if not save_path:
        return None
    root, _ = os.path.splitext(save_path)
    changed = True
    while changed:
        changed = False
        for suffix in ("_errorbar", "_band", "_time", "_box"):
            if root.endswith(suffix):
                root = root[: -len(suffix)]
                changed = True
                break
    return f"{root}_box.pdf"


def _time_save_path(save_path: Optional[str]) -> Optional[str]:
    """Derive ``…_time.png`` next to the error figure path (legacy helper)."""
    if not save_path:
        return None
    root, ext = os.path.splitext(save_path)
    if root.endswith("_time"):
        return save_path
    return f"{root}_time{ext or '.png'}"


def build_summary_from_mean_std(
    sweep_values: List,
    means_stds: Dict[str, tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build a ``summary`` dict for ``plot_sweep`` from pre-aggregated mean/std arrays."""
    summary: Dict[str, Dict[str, np.ndarray]] = {}
    for method, (mean, std) in means_stds.items():
        mean = np.asarray(mean, dtype=float)
        std = np.asarray(std, dtype=float)
        summary[method] = {
            "mean": mean,
            "std": std,
            "median": mean,
            "q10": np.maximum(mean - std, 0.0),
            "q25": np.maximum(mean - std, 0.0),
            "q75": mean + std,
            "q90": mean + std,
            "trials": [np.array([mean[i]]) for i in range(len(mean))],
        }
    return summary


def _errorbar_bounds(
    mean: np.ndarray,
    std: np.ndarray,
    *,
    log_y: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lo, hi) for mean +/- std, with sane lower caps on log axes."""
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    # NaN / negative std → 0 so whiskers stay well-defined.
    std = np.where(np.isfinite(std), np.maximum(std, 0.0), 0.0)
    hi = mean + std
    if log_y:
        # Avoid pinning the lower whisker to 1e-12 when mean - std is small/negative.
        lo = np.maximum(mean - std, mean * 0.45)
        # Floor at 1e-4 only when it does not push lo above mean (tiny means).
        lo = np.where(
            np.isfinite(mean) & (mean >= 1e-4),
            np.maximum(lo, 1e-4),
            np.maximum(mean - std, 0.0),
        )
        # Matplotlib rejects negative yerr; keep lo ≤ mean ≤ hi on finite points.
        lo = np.where(np.isfinite(mean), np.minimum(lo, mean), lo)
        hi = np.where(np.isfinite(mean), np.maximum(hi, mean), hi)
    else:
        lo = np.maximum(mean - std, 0.0)
    return lo, hi


def _set_data_axis_limits(
    ax,
    x: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    log_x: bool,
    log_y: bool,
) -> None:
    """Tight axis limits from actual data (no empty half-decades on log scales)."""
    x = np.asarray(x, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if log_x:
        x_finite = x[np.isfinite(x)]
        if x_finite.size:
            ax.set_xlim(x_finite.min() * 0.92, x_finite.max() * 1.08)
    if log_y:
        lo_f = lo[np.isfinite(lo)]
        hi_f = hi[np.isfinite(hi)]
        if lo_f.size and hi_f.size:
            ax.set_ylim(lo_f.min() * 0.88, hi_f.max() * 1.12)


def _plot_errorbar(
    ax,
    x,
    summary,
    *,
    log_y: bool,
    log_x: bool,
    methods: Tuple[str, ...],
    palette: Optional[Dict[str, str]] = None,
    single_method: Optional[str] = None,
    show_legend: bool = True,
    title: Optional[str] = None,
    line_alpha: float = 1.0,
) -> None:
    """
    Robust error curves: **median** line with caps to the 10th/90th
    percentile over trials (not mean ± std — heavy tails made the old
    mean curves unreadable with many methods).

    Baseline methods (Uncoupled / soft ``1a`` / BW) are drawn fainter so
    the competitive hard-coupled panel stays readable.
    """
    # Soft / classical baselines — keep on the figure but de-emphasize.
    faint = {"Uncoupled", "1a", BW_METHOD}
    plot_methods = (single_method,) if single_method else methods
    x = _finite_x_for_plot(x)
    all_lo: List[np.ndarray] = []
    all_hi: List[np.ndarray] = []
    for i, m in enumerate(plot_methods):
        s = summary[m]
        props = _method_line_kwargs(m, i, palette)
        # Prefer median / quantiles; fall back to mean±std for old summaries.
        if "median" in s and "q10" in s and "q90" in s:
            center = np.asarray(s["median"], dtype=float)
            lo = np.asarray(s["q10"], dtype=float)
            hi = np.asarray(s["q90"], dtype=float)
        else:
            center = np.asarray(s["mean"], dtype=float)
            std = np.asarray(s["std"], dtype=float)
            lo, hi = _errorbar_bounds(center, std, log_y=log_y)
        mask = np.isfinite(center) & np.isfinite(lo) & np.isfinite(hi)
        if not np.any(mask):
            continue
        if log_y:
            lo = np.maximum(lo, 1e-12)
            hi = np.maximum(hi, lo)
            # Keep lo ≤ center ≤ hi on finite points.
            lo = np.minimum(lo, center)
            hi = np.maximum(hi, center)
        all_lo.append(lo[mask])
        all_hi.append(hi[mask])
        xm, ym = x[mask], center[mask]
        yerr = np.vstack([
            np.clip(ym - lo[mask], 0.0, None),
            np.clip(hi[mask] - ym, 0.0, None),
        ])
        label = method_legend(m) if show_legend else None
        alpha = (0.40 * line_alpha) if m in faint else line_alpha
        zorder = 1 if m in faint else 3
        ax.errorbar(
            xm, ym, yerr=yerr,
            lw=2.0 if m in faint else 2.4, ms=5.5 if m in faint else 6.5,
            capsize=3.0, capthick=1.15, elinewidth=1.15,
            label=label, zorder=zorder, alpha=alpha,
            **{k: props[k] for k in (
                "color", "ls", "marker", "fillstyle",
                "markerfacecolor", "markeredgecolor", "markeredgewidth",
            )},
        )
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if all_lo and all_hi:
        _set_data_axis_limits(
            ax, x[np.isfinite(x)], np.concatenate(all_lo), np.concatenate(all_hi),
            log_x=log_x, log_y=log_y,
        )
    ax.grid(True, alpha=0.3, which="both")
    if title:
        ax.set_title(title, fontsize=_FS_AX_TITLE, fontweight="bold")


def _plot_error_time_layout(
    sweep_values: List,
    summary: Dict[str, Dict[str, np.ndarray]],
    *,
    xlabel: str,
    title: str,
    log_x: bool,
    log_y: bool,
    methods: Tuple[str, ...],
    palette: Optional[Dict[str, str]] = None,
    line_alpha: float = 1.0,
    annotate_perm_switch_k: Optional[int] = None,
    param_banner: Optional[str] = None,
) -> "plt.Figure":
    """2×1: error (mean ± std) on top, runtime below when available."""
    import matplotlib.pyplot as plt

    has_time = _has_timing(summary, methods)
    x = _finite_x_for_plot(sweep_values)
    # Extra width for the outside-right legend.
    if has_time:
        fig, (ax_err, ax_time) = plt.subplots(
            2, 1, figsize=(12.2, 9.6),
            constrained_layout=True, sharex=True,
        )
    else:
        fig, ax_err = plt.subplots(figsize=(12.2, 6.2), constrained_layout=True)
        ax_time = None

    err_methods = _error_plot_methods(methods)
    time_methods = _time_plot_methods(methods, summary)

    _plot_errorbar(
        ax_err, x, summary,
        log_y=log_y, log_x=log_x, methods=err_methods, palette=palette,
        show_legend=True, line_alpha=line_alpha,
        title="Total error (median; bars = 10–90%)",
    )
    ax_err.set_ylabel(r"Total HMM error  $C(T,\hat T) + C(O,\hat O)$")
    if ax_time is not None:
        _plot_time(
            ax_time, x, summary, methods=time_methods, palette=palette,
            log_x=log_x, line_alpha=line_alpha,
        )
        ax_time.set_xlabel(xlabel)
    else:
        ax_err.set_xlabel(xlabel)

    _style_axes_fonts(ax_err)
    if ax_time is not None:
        _style_axes_fonts(ax_time)

    tick_ax = ax_time if ax_time is not None else ax_err
    _apply_exact_xticks(tick_ax, sweep_values, log_x=log_x)
    if ax_time is not None:
        _apply_exact_xticks(ax_err, sweep_values, log_x=log_x)
        plt.setp(ax_err.get_xticklabels(), visible=False)
    if annotate_perm_switch_k is not None:
        axes = (ax_err, ax_time) if ax_time is not None else (ax_err,)
        draw_perm_switch(
            fig, axes, sweep_values,
            brute_max_K=annotate_perm_switch_k, categorical=False,
        )
    # One shared legend outside to the right (panel has many methods now).
    _legend_outside_right(fig, (ax_err, ax_time))
    _apply_figure_title(fig, title)
    _add_param_banner(fig, param_banner)
    return fig


def _plot_box_time_layout(
    sweep_values: List,
    summary: Dict[str, Dict[str, np.ndarray]],
    *,
    xlabel: str,
    title: str,
    log_x: bool,
    log_y: bool,
    methods: Tuple[str, ...],
    palette: Optional[Dict[str, str]] = None,
    annotate_perm_switch_k: Optional[int] = None,
    param_banner: Optional[str] = None,
) -> "plt.Figure":
    """2×1 stacked boxplots: error on top, runtime below when available."""
    import matplotlib.pyplot as plt

    has_time = _has_timing(summary, methods)
    x = _finite_x_for_plot(sweep_values)
    err_methods = _error_plot_methods(methods)
    time_methods = _time_plot_methods(methods, summary)
    populated = _populated_sweep_indices(summary, err_methods, len(x))
    n_pop = len(populated)
    n_meth = max(len(err_methods), 1)
    # Wider canvas: box widths scale with figure size; flier markers stay in
    # points, so more inches reduces marker-vs-neighbour-box overlap.
    # Extra width for the outside-right legend.
    panel_w = max(12.0, min(18.0, 1.05 * max(n_pop, 1) + 0.22 * n_meth + 6.5))

    if has_time:
        fig, (ax_err, ax_time) = plt.subplots(
            2, 1, figsize=(panel_w, 9.6),
            constrained_layout=True, sharex=True,
        )
    else:
        fig, ax_err = plt.subplots(figsize=(panel_w, 5.6), constrained_layout=True)
        ax_time = None

    _plot_box(
        ax_err, x, summary, log_y=log_y, log_x=log_x,
        methods=err_methods, palette=palette,
    )
    if log_y:
        ax_err.set_yscale("log")
    ax_err.set_ylabel(r"Total HMM error  $C(T,\hat T) + C(O,\hat O)$")
    ax_err.set_title("Error (mean / IQR / Tukey outliers)", fontsize=_FS_AX_TITLE, fontweight="bold")

    if ax_time is not None:
        time_view = _timing_summary_view(summary, time_methods)
        _plot_box(
            ax_time, x, time_view, log_y=True, log_x=log_x,
            methods=time_methods, palette=palette,
        )
        ax_time.set_yscale("log")
        ax_time.set_ylabel("Time (s)")
        ax_time.set_xlabel(xlabel)
        ax_time.set_title(
            "Runtime (fit; JPT = shared build, all N)",
            fontsize=_FS_AX_TITLE, fontweight="bold",
        )
    else:
        ax_err.set_xlabel(xlabel)

    _style_axes_fonts(ax_err)
    if ax_time is not None:
        _style_axes_fonts(ax_time)
    # Preserve categorical box tick sizes (wider figures use more groups).
    _fs_box = _FS_TICK_ROT if n_pop > 10 else _FS_TICK
    for _ax in ((ax_err, ax_time) if ax_time is not None else (ax_err,)):
        for label in _ax.get_xticklabels():
            label.set_fontsize(_fs_box)
        _ax.xaxis.label.set_size(_FS_AXIS_LABEL)
        _ax.yaxis.label.set_size(_FS_AXIS_LABEL)

    if annotate_perm_switch_k is not None and populated:
        plotted = x[populated]
        axes = (ax_err, ax_time) if ax_time is not None else (ax_err,)
        draw_perm_switch(
            fig, axes, plotted,
            brute_max_K=annotate_perm_switch_k, categorical=True,
        )
    _legend_outside_right(fig, (ax_err, ax_time))
    _apply_figure_title(fig, title)
    _add_param_banner(fig, param_banner)
    return fig


def plot_sweep(
    sweep_values: List,
    summary: Dict[str, Dict[str, np.ndarray]],
    *,
    xlabel: str,
    title: str,
    save_path: Optional[str] = None,
    log_x: bool = False,
    log_y: bool = True,
    show: bool = False,
    style: str = "errorbar",
    methods: Optional[Tuple[str, ...]] = None,
    palette: Optional[Dict[str, str]] = None,
    line_alpha: float = 1.0,
    also_box: bool = True,
    annotate_perm_switch: bool = False,
    perm_brute_max_K: int = DEFAULT_PERM_BRUTE_MAX_K,
    param_banner: Optional[str] = None,
    meta: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Sweep visualisation: error and runtime stacked (2×1).

    ``log_x`` is an explicit flag from the sweep script (usually
    ``args.scale == "log"``), stored in the results JSON ``plot.log_x``.
    Exact run values are always used as x-axis major ticks/labels on
    continuous plots.

    ``style`` selects the **primary** figure written to ``save_path``:
      - ``"errorbar"`` (default): mean ± std lines for error (top) and
        time (bottom).  Legend sits outside to the right.
      - ``"box"``: clustered boxplots for error (top) and time (bottom).

    Legacy ``"band"`` / ``"both"`` are accepted and mapped to ``errorbar``
    (percentile-band plots were removed).

    When ``also_box=True`` and ``save_path`` is set, a companion
    ``*_box.pdf`` is always written with the 2×1 stacked
    boxplot layout (unless the primary style is already ``"box"``).
    Box markers show Tukey outliers beyond 1.5×IQR whiskers only.

    If ``annotate_perm_switch`` is True, draw a vertical cutoff and footnote
    for the default brute→QAP cross-channel alignment switch at
    ``perm_brute_max_K`` (used by the states sweep).

    Std / whiskers need ``n_trials>1`` to be meaningful; with one trial the
    mean markers still plot and error-bar caps have zero height.
    """
    import matplotlib.pyplot as plt  # noqa: F401  (kept for callers / side effects)

    style = _normalize_plot_style(style)

    log_x = bool(log_x)

    if methods is None:
        methods = ordered_sweep_methods(summary.keys())
    else:
        methods = ordered_sweep_methods(methods)

    perm_k = perm_brute_max_K if annotate_perm_switch else None

    if palette is None and methods is not None:
        if any(m.startswith("Hard λ=") for m in methods):
            palette = build_spread_lambda_palette(methods)

    if param_banner is None and meta is not None:
        param_banner = format_param_banner(meta)

    def _save(fig, path: Optional[str]) -> None:
        _save_figure(fig, path, show=show)

    if style == "errorbar":
        fig = _plot_error_time_layout(
            sweep_values, summary,
            xlabel=xlabel, title=title, log_x=log_x, log_y=log_y,
            methods=methods, palette=palette, line_alpha=line_alpha,
            annotate_perm_switch_k=perm_k,
            param_banner=param_banner,
        )
        _save(fig, save_path)
    else:  # box
        fig = _plot_box_time_layout(
            sweep_values, summary,
            xlabel=xlabel, title=title, log_x=log_x, log_y=log_y,
            methods=methods, palette=palette,
            annotate_perm_switch_k=perm_k,
            param_banner=param_banner,
        )
        _save(fig, save_path)

    # Companion boxplot figure (error + time), unless primary was already box.
    if also_box and style != "box" and save_path:
        box_path = _box_save_path(save_path)
        fig_b = _plot_box_time_layout(
            sweep_values, summary,
            xlabel=xlabel, title=title, log_x=log_x, log_y=log_y,
            methods=methods, palette=palette,
            annotate_perm_switch_k=perm_k,
            param_banner=param_banner,
        )
        _save(fig_b, box_path)

    # Browser-interactive Plotly twin (non-Cursor).
    if save_path:
        try:
            from tests.common.export_sweep_html import maybe_export_from_plot_path
            maybe_export_from_plot_path(save_path)
        except Exception as exc:  # never fail a sweep on HTML export
            print(f"  WARNING: interactive HTML export skipped ({exc})")


# ---------------------------------------------------------------------------
# Structured_BCD α × λ_T grid
# ---------------------------------------------------------------------------

def _log_bar_edges(values: List[float]) -> np.ndarray:
    """Cell edges for log-spaced values (for pcolormesh)."""
    v = np.asarray(values, dtype=float)
    if len(v) == 1:
        f = np.sqrt(10.0)
        return np.array([v[0] / f, v[0] * f])
    logv = np.log10(v)
    d = np.diff(logv)
    edges_log = np.empty(len(v) + 1)
    edges_log[1:-1] = (logv[:-1] + logv[1:]) / 2.0
    edges_log[0] = logv[0] - d[0] / 2.0
    edges_log[-1] = logv[-1] + d[-1] / 2.0
    return 10.0 ** edges_log


def run_structured_alpha_lambda_grid(
    alpha_values: List[float],
    lambda_values: List[float],
    *,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float = SWEEP_DEFAULT_EPSILON,
    emission_spread: float = SWEEP_DEFAULT_EMISSION_SPREAD,
    max_iter: int = SWEEP_DEFAULT_MAX_ITER,
    tol: float = SWEEP_DEFAULT_TOL,
    n_trials: int = 3,
    perm_method: Optional[str] = None,
    align_signal: str = "T",
    hard_init: str = "random",
    hard_init_epsilon: float = 0.1,
    seed_base: int = 0,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Grid search over (α, λ_T) for ``Structured_BCD_CPD`` only.

    Returns
    -------
    alpha_values, lambda_values, mean_err, std_err
    mean_err / std_err : (n_lambda, n_alpha) — row = λ_T, column = α
    """
    if perm_method is None:
        perm_method = default_perm_method(K)

    n_a = len(alpha_values)
    n_l = len(lambda_values)
    mean_err = np.zeros((n_l, n_a))
    std_err = np.zeros((n_l, n_a))

    total = n_a * n_l * n_trials
    bar = tqdm(
        total=total,
        desc=f"Structured α×λ grid[{n_a}×{n_l}]",
        unit="fit",
        disable=not show_progress,
        leave=True,
    )

    for ai, alpha in enumerate(alpha_values):
        for li, lam in enumerate(lambda_values):
            errs: List[float] = []
            for t in range(n_trials):
                seed = seed_base + ai * 10_000 + li * 100 + t
                hmm, jpts, _data, _jpt = make_problem(
                    K=K, D=D, N=N, m=m,
                    epsilon=epsilon, emission_spread=emission_spread,
                    seed=seed,
                )
                res = Structured_BCD_CPD(
                    K=K, max_iter=max_iter, tol=tol,
                    rng=np.random.default_rng(seed),
                    init=hard_init, init_epsilon=hard_init_epsilon,
                    warm_start=None,
                    lambda_T=lam, alpha=alpha,
                    perm_method=perm_method, align_signal=align_signal,
                    store_jpt_recon_history=False,
                ).fit(jpts)
                aligned = align_fit_result(
                    res, hmm, method=perm_method,
                )
                errs.append(float(hmm_error(hmm, aligned)["total"]))
                bar.set_postfix_str(
                    f"α={alpha:g} λ={lam:g} err={np.mean(errs):.4f}",
                    refresh=False,
                )
                bar.update(1)
            mean_err[li, ai] = float(np.mean(errs))
            std_err[li, ai] = float(np.std(errs))

    bar.close()
    return (
        np.asarray(alpha_values, dtype=float),
        np.asarray(lambda_values, dtype=float),
        mean_err,
        std_err,
    )


def print_alpha_lambda_table(
    alpha_values: np.ndarray,
    lambda_values: np.ndarray,
    mean_err: np.ndarray,
) -> None:
    """Print grid mean errors and highlight the best (α, λ_T) cell."""
    best = np.unravel_index(int(np.argmin(mean_err)), mean_err.shape)
    li, ai = best
    print()
    print(f"  Best: α={alpha_values[ai]:g}, λ_T={lambda_values[li]:g}, "
          f"mean error={mean_err[li, ai]:.4f}")
    print()
    header = f"{'λ_T \\ α':>12s} | " + " | ".join(
        f"{a:>10g}" for a in alpha_values
    )
    print(header)
    print("-" * len(header))
    for li, lam in enumerate(lambda_values):
        row = " | ".join(f"{mean_err[li, ai]:>10.4f}" for ai in range(len(alpha_values)))
        print(f"{lam:>12g} | {row}")


def plot_alpha_lambda_heatmap(
    alpha_values: np.ndarray,
    lambda_values: np.ndarray,
    mean_err: np.ndarray,
    std_err: Optional[np.ndarray] = None,
    *,
    title: str,
    save_path: Optional[str] = None,
    show: bool = False,
    log_x: bool = True,
    log_y: bool = True,
) -> None:
    """2D heatmap: α on x-axis, λ_T on y-axis, colour = mean total HMM error."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    alpha_e = _log_bar_edges(list(alpha_values)) if log_x else None
    lambda_e = _log_bar_edges(list(lambda_values)) if log_y else None

    fig, ax = plt.subplots(figsize=(11, 8))

    vmin = max(float(mean_err.min()), 1e-4)
    vmax = float(mean_err.max())
    norm = LogNorm(vmin=vmin, vmax=vmax) if vmax / vmin > 20 else None

    if log_x and log_y:
        im = ax.pcolormesh(
            alpha_e, lambda_e, mean_err,
            shading="flat", cmap="viridis_r", norm=norm,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
    else:
        im = ax.imshow(
            mean_err, origin="lower", aspect="auto", cmap="viridis_r", norm=norm,
            extent=[
                -0.5, len(alpha_values) - 0.5,
                -0.5, len(lambda_values) - 0.5,
            ],
        )
        ax.set_xticks(range(len(alpha_values)))
        ax.set_xticklabels([f"{a:g}" for a in alpha_values], rotation=45, ha="right")
        ax.set_yticks(range(len(lambda_values)))
        ax.set_yticklabels([f"{l:g}" for l in lambda_values])

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Mean total HMM error  $C(T,\hat T)+C(O,\hat O)$")

    best = np.unravel_index(int(np.argmin(mean_err)), mean_err.shape)
    li, ai = best
    bx = alpha_values[ai]
    by = lambda_values[li]
    ax.plot(bx, by, "r*", ms=14, mew=1.5, markeredgecolor="white",
            label=f"best α={bx:g}, λ={by:g}")
    ax.legend(loc="upper right", framealpha=0.9)

    ax.set_xlabel(r"Coupled-CPD α  (A/C structure weight)")
    ax.set_ylabel(r"$\lambda_T$  (T shrinkage toward $I_K$)")
    ax.set_title(title, fontsize=_FS_AX_TITLE_LG, fontweight="bold")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)
