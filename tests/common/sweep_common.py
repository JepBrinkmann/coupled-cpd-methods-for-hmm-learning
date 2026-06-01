"""
tests.sweep_common
------------------
Shared utilities used by the parameter-sweep and many-seed benchmark scripts.

These helpers:
 - generate a random multivariate HMM with controllable epsilon and
   emission_spread,
 - sample observations and build empirical JPTs,
 - fit all CP-based solvers (Uncoupled, Coupled, HardCoupled, StructuredHardCoupled)

Baum-Welch is intentionally NOT included here -- it is too slow for sweeps.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm.auto import tqdm

from tests.common.import_path import ensure_project_root

ensure_project_root()

from hmm_lib import HMM, make_jpt
from hmm_lib.core.hmm import sample_hmm, sample_hmm_fast
from hmm_lib.solvers import (
    UncoupledCPD, CoupledCPD, HardCoupledCPD,
    HardCoupledNNLS, HardCoupledMirrorCPD, StructuredHardCoupledCPD,
)
from hmm_lib.utils.permutation import align_fit_result_to_ground_truth
from hmm_lib.utils.metrics import hmm_error


# Shared fixed-problem defaults (each sweep script omits its swept axis).
SWEEP_DEFAULT_K = 4
SWEEP_DEFAULT_D = 30
SWEEP_DEFAULT_N = 5
SWEEP_DEFAULT_M = 250_000
SWEEP_DEFAULT_EPSILON = 0.1
SWEEP_DEFAULT_EMISSION_SPREAD = 2.0
SWEEP_DEFAULT_MAX_ITER = 1000
SWEEP_DEFAULT_TOL = 1e-15
SWEEP_DEFAULT_RUNS = 20

# Method names in a fixed display order (standard CP comparison).
CP_METHODS: Tuple[str, ...] = (
    "Uncoupled", "Coupled", "HardCoupled", "StructuredHardCoupled",
)

# Hard-coupled solver variants (no warm-start; fair cold-start comparison).
HARD_VARIANT_METHODS: Tuple[str, ...] = (
    "Coupled",
    "Hard",
    "HardLambda",
    "HardNNLS",
    "HardMirror",
    "Structured",
)

# Default λ_T grid for spread × lambda sweeps (HardCoupled Tikhonov strength).
DEFAULT_LAMBDA_T_VALUES: Tuple[float, ...] = (
    1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0,
)

_DEFAULT_PALETTE = {
    "Uncoupled":      "#1f77b4",
    "Coupled":        "#d62728",
    "HardCoupled":    "#2ca02c",
    "StructuredHardCoupled": "#17becf",
    "Hard":           "#2ca02c",
    "HardLambda":     "#9467bd",
    "HardRidge":      "#9467bd",  # legacy alias
    "HardNNLS":       "#ff7f0e",
    "HardMirror":     "#8c564b",
    "Structured":     "#17becf",
}


def cp_method_palette() -> Dict[str, str]:
    """Colour map for the four standard CP comparison methods."""
    return {m: _DEFAULT_PALETTE[m] for m in CP_METHODS}


def format_lambda_T(lam: float) -> str:
    """Scientific label for a λ_T value (e.g. ``1e-4``, ``1e0``)."""
    if lam == 0.0:
        return "0"
    exp = int(np.floor(np.log10(abs(lam)) + 1e-12))
    mant = lam / (10.0 ** exp)
    if abs(mant - 1.0) < 1e-9:
        return f"1e{exp}"
    return f"{lam:g}"


def hard_lambda_method_name(lam: float) -> str:
    """Display name for HardCoupled at a fixed λ_T."""
    return f"Hard λ={format_lambda_T(lam)}"


def structured_lambda_method_name(lam: float) -> str:
    """Display name for StructuredHardCoupled at a fixed λ_T."""
    return f"Structured λ={format_lambda_T(lam)}"


def spread_lambda_methods(
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
) -> Tuple[str, ...]:
    """Uncoupled, Coupled, StructuredHardCoupled, plus HardCoupled per λ_T."""
    return ("Uncoupled", "Coupled", "StructuredHardCoupled") + tuple(
        hard_lambda_method_name(lam) for lam in lambda_values
    )


def spread_lambda_structured_methods(
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
) -> Tuple[str, ...]:
    """Alias for ``spread_lambda_methods`` (Structured uses λ_T=0, not swept)."""
    return spread_lambda_methods(lambda_values)


def build_spread_lambda_palette(
    methods: Tuple[str, ...],
) -> Dict[str, str]:
    """Blue/red baselines; viridis shades for Hard λ=* curves."""
    import matplotlib.cm as cm

    palette = dict(_DEFAULT_PALETTE)
    hard = [m for m in methods if m.startswith("Hard λ=")]
    cmap = cm.get_cmap("viridis")
    for i, m in enumerate(hard):
        palette[m] = cmap(i / max(len(hard) - 1, 1))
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


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def make_problem(
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float = 0.1,
    emission_spread: float = 2.0,
    seed: Optional[int] = None,
) -> Tuple[HMM, List[np.ndarray]]:
    """
    Generate a random HMM and the empirical JPTs from a length-m sample.

    Uses ``sample_hmm_fast`` for m >= 100k, ``sample_hmm`` otherwise.
    """
    rng = np.random.default_rng(seed)
    hmm = HMM.random(
        K=K, D=D, N=N,
        epsilon=epsilon,
        emission_spread=emission_spread,
        rng=rng,
    )
    sampler = sample_hmm_fast if m >= 100_000 else sample_hmm
    data = sampler(hmm, m=m, rng=rng)
    jpts = make_jpt(data, D=D)
    return hmm, jpts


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
    structured_alpha: float = 0.05,
    structured_align_signal: str = "T",
) -> Dict[str, "FitResult"]:
    """
    Fit Uncoupled, Coupled, HardCoupled, and StructuredHardCoupled CPDs.

    HardCoupled and StructuredHardCoupled always use **cold start** (no
    warm-start from the Coupled fit).

    ``perm_method`` controls internal (cross-channel) state alignment for
    Uncoupled, Coupled, and StructuredHardCoupled.  Brute-force K! search
    is exact but costs O(K! * K^2) per call, which becomes prohibitive at
    K >= 7.  When ``perm_method`` is None we default to 'brute' for K <= 6
    and 'hungarian' (O(K^3)) otherwise.

    ``structured_align_signal`` selects the cross-channel matching signal
    for StructuredHardCoupled: ``'T'`` (per-channel transition estimates,
    CoupledCPD-style) or ``'pi'`` (stationary distribution of each estimate).
    """
    if perm_method is None:
        perm_method = "brute" if K <= 6 else "hungarian"

    rng_u = np.random.default_rng(seed)
    rng_c = np.random.default_rng(seed)
    rng_h = np.random.default_rng(seed)
    rng_s = np.random.default_rng(seed)

    r_u = UncoupledCPD(
        K=K, max_iter=max_iter, tol=tol,
        perm_method=perm_method, rng=rng_u,
    ).fit(jpts)
    r_c = CoupledCPD(
        K=K, max_iter=max_iter, tol=tol,
        perm_method=perm_method, rng=rng_c,
    ).fit(jpts)
    hard_kw = dict(
        K=K, max_iter=max_iter, tol=tol,
        init=hard_init, init_epsilon=hard_init_epsilon,
    )
    r_h = HardCoupledCPD(
        rng=rng_h, **hard_kw,
        warm_start=None,
        lambda_T=hard_lambda_T,
    ).fit(jpts)
    r_s = StructuredHardCoupledCPD(
        rng=rng_s, **hard_kw,
        warm_start=None,
        lambda_T=0.0, alpha=structured_alpha,
        perm_method=perm_method,
        align_signal=structured_align_signal,
    ).fit(jpts)
    return {
        "Uncoupled": r_u,
        "Coupled": r_c,
        "HardCoupled": r_h,
        "StructuredHardCoupled": r_s,
    }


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
    structured_alpha: float = 0.05,
    structured_align_signal: str = "T",
) -> List[TrialResult]:
    """Fit all CP methods, GT-align, and return per-method error stats."""
    if perm_method is None:
        perm_method = "brute" if hmm.K <= 6 else "hungarian"

    results = fit_cp_methods(
        jpts, K=hmm.K, seed=seed,
        max_iter=max_iter, tol=tol,
        perm_method=perm_method,
        hard_lambda_T=hard_lambda_T,
        hard_init=hard_init,
        hard_init_epsilon=hard_init_epsilon,
        structured_alpha=structured_alpha,
        structured_align_signal=structured_align_signal,
    )
    out: List[TrialResult] = []
    for name in CP_METHODS:
        res = results[name]
        aligned = align_fit_result_to_ground_truth(
            res, hmm, method=perm_method,
        )
        err = hmm_error(hmm, aligned)
        out.append(TrialResult(
            method=name,
            total_err=err["total"],
            T_err=err["T"],
            O_err=err["O"],
            elapsed_s=res.elapsed_s,
            n_iter=res.n_iter,
        ))
    return out


# ---------------------------------------------------------------------------
# Plotting / IO helpers
# ---------------------------------------------------------------------------

def default_output_dir(category: str = "sweeps") -> str:
    """Return ``tests/output/<category>/``, creating it if needed."""
    root = os.path.dirname(os.path.dirname(__file__))
    out = os.path.join(root, "output", category)
    os.makedirs(out, exist_ok=True)
    return out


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
) -> Dict[str, "FitResult"]:
    """
    Fit Coupled (baseline) and four cold-start HardCoupled variants.

    All Hard* solvers use identity-perturbed init and **no warm-start**.
    """
    if perm_method is None:
        perm_method = "brute" if K <= 6 else "hungarian"

    rng_c = np.random.default_rng(seed)
    rng_h = np.random.default_rng(seed)
    rng_s = np.random.default_rng(seed)

    r_c = CoupledCPD(
        K=K, max_iter=max_iter, tol=tol,
        perm_method=perm_method, rng=rng_c,
    ).fit(jpts)

    base_kw = dict(
        K=K, max_iter=max_iter, tol=tol, rng=rng_h,
        init=init, init_epsilon=init_epsilon, warm_start=None,
    )
    r_hard = HardCoupledCPD(**base_kw, lambda_T=0.0).fit(jpts)
    r_lam = HardCoupledCPD(**base_kw, lambda_T=lambda_T).fit(jpts)
    r_nnls = HardCoupledNNLS(**base_kw, lambda_T=0.0).fit(jpts)
    r_mirror = HardCoupledMirrorCPD(**base_kw, lambda_T=0.0).fit(jpts)
    r_struct = StructuredHardCoupledCPD(
        K=K, max_iter=max_iter, tol=tol, rng=rng_s,
        init=init, init_epsilon=init_epsilon, warm_start=None,
        lambda_T=0.0, perm_method=perm_method,
    ).fit(jpts)

    return {
        "Coupled": r_c,
        "Hard": r_hard,
        "HardLambda": r_lam,
        "HardNNLS": r_nnls,
        "HardMirror": r_mirror,
        "Structured": r_struct,
    }


def trial_hard_variant_errors(
    hmm: HMM,
    jpts: List[np.ndarray],
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    lambda_T: float = 0.1,
    **kwargs,
) -> List[TrialResult]:
    """GT-align and score each hard variant."""
    if perm_method is None:
        perm_method = "brute" if hmm.K <= 6 else "hungarian"

    results = fit_hard_variants(
        jpts, K=hmm.K, seed=seed,
        max_iter=max_iter, tol=tol,
        perm_method=perm_method, lambda_T=lambda_T,
    )
    out: List[TrialResult] = []
    for name in HARD_VARIANT_METHODS:
        res = results[name]
        aligned = align_fit_result_to_ground_truth(res, hmm, method=perm_method)
        err = hmm_error(hmm, aligned)
        out.append(TrialResult(
            method=name,
            total_err=err["total"],
            T_err=err["T"],
            O_err=err["O"],
            elapsed_s=res.elapsed_s,
            n_iter=res.n_iter,
        ))
    return out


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
    structured_alpha: float = 0.05,
    structured_align_signal: str = "T",
) -> Dict[str, "FitResult"]:
    """
    Fit Uncoupled, Coupled, StructuredHardCoupled (λ_T=0), and HardCoupled
    at each λ_T (cold start, no warm-start).
    """
    if perm_method is None:
        perm_method = "brute" if K <= 6 else "hungarian"

    rng_u = np.random.default_rng(seed)
    rng_c = np.random.default_rng(seed)
    rng_h = np.random.default_rng(seed)
    rng_s = np.random.default_rng(seed)

    r_u = UncoupledCPD(
        K=K, max_iter=max_iter, tol=tol,
        perm_method=perm_method, rng=rng_u,
    ).fit(jpts)
    r_c = CoupledCPD(
        K=K, max_iter=max_iter, tol=tol,
        perm_method=perm_method, rng=rng_c,
    ).fit(jpts)

    base_kw = dict(
        K=K, max_iter=max_iter, tol=tol, rng=rng_h,
        init=init, init_epsilon=init_epsilon, warm_start=None,
    )
    struct_kw = dict(
        K=K, max_iter=max_iter, tol=tol, rng=rng_s,
        init=init, init_epsilon=init_epsilon, warm_start=None,
        lambda_T=0.0, alpha=structured_alpha,
        perm_method=perm_method, align_signal=structured_align_signal,
    )
    out: Dict[str, "FitResult"] = {
        "Uncoupled": r_u,
        "Coupled": r_c,
        "StructuredHardCoupled": StructuredHardCoupledCPD(**struct_kw).fit(jpts),
    }
    for lam in lambda_values:
        out[hard_lambda_method_name(lam)] = HardCoupledCPD(
            **base_kw, lambda_T=lam,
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
    alpha: float = 0.05,
    use_nnls_O: bool = False,
    structured_align_signal: str = "T",
    **kwargs,
) -> Dict[str, "FitResult"]:
    """Alias for ``fit_spread_lambda_comparison`` (Structured at λ_T=0)."""
    return fit_spread_lambda_comparison(
        jpts, K=K, seed=seed, max_iter=max_iter, tol=tol,
        perm_method=perm_method, lambda_values=lambda_values,
        init=init, init_epsilon=init_epsilon,
        structured_alpha=alpha,
        structured_align_signal=structured_align_signal,
    )


def trial_spread_lambda_errors(
    hmm: HMM,
    jpts: List[np.ndarray],
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
    structured_alpha: float = 0.05,
    **kwargs,
) -> List[TrialResult]:
    """GT-align and score Uncoupled, Coupled, HardCoupled at each λ_T."""
    if perm_method is None:
        perm_method = "brute" if hmm.K <= 6 else "hungarian"

    lam_tuple = tuple(lambda_values)
    methods = spread_lambda_methods(lam_tuple)
    results = fit_spread_lambda_comparison(
        jpts, K=hmm.K, seed=seed,
        max_iter=max_iter, tol=tol,
        perm_method=perm_method, lambda_values=lam_tuple,
        structured_alpha=structured_alpha,
        **{k: v for k, v in kwargs.items() if k in ("init", "init_epsilon")},
    )
    out: List[TrialResult] = []
    for name in methods:
        res = results[name]
        aligned = align_fit_result_to_ground_truth(res, hmm, method=perm_method)
        err = hmm_error(hmm, aligned)
        out.append(TrialResult(
            method=name,
            total_err=err["total"],
            T_err=err["T"],
            O_err=err["O"],
            elapsed_s=res.elapsed_s,
            n_iter=res.n_iter,
        ))
    return out


def trial_spread_lambda_structured_errors(
    hmm: HMM,
    jpts: List[np.ndarray],
    seed: Optional[int] = None,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: Optional[str] = None,
    lambda_values: Tuple[float, ...] = DEFAULT_LAMBDA_T_VALUES,
    alpha: float = 0.05,
    use_nnls_O: bool = False,
    **kwargs,
) -> List[TrialResult]:
    """GT-align and score spread×λ sweep methods (Structured at λ_T=0)."""
    return trial_spread_lambda_errors(
        hmm, jpts, seed=seed, max_iter=max_iter, tol=tol,
        perm_method=perm_method, lambda_values=lambda_values,
        structured_alpha=alpha,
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
        methods = CP_METHODS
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
        methods = CP_METHODS
    header = f"{param_name:>10s} | " + " | ".join(
        f"{m:>22s}" for m in methods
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
) -> Tuple[List, Dict[str, Dict[str, np.ndarray]]]:
    """
    For each value in ``sweep_values``, set ``base_config[override_param] = v``,
    run ``n_trials`` independent random HMMs and fit all CP methods, then
    aggregate the per-method totals.
    """
    if seeds is None:
        seeds = list(range(n_trials))
    assert len(seeds) >= n_trials, "Need at least n_trials seeds."

    raw: Dict[str, Dict[int, List[float]]] = {
        m: {i: [] for i in range(len(sweep_values))} for m in CP_METHODS
    }
    raw_time: Dict[str, Dict[int, List[float]]] = {
        m: {i: [] for i in range(len(sweep_values))} for m in CP_METHODS
    }

    total = len(sweep_values) * n_trials
    bar = tqdm(
        total=total,
        desc=f"sweep[{sweep_name}]",
        unit="trial",
        disable=not show_progress,
        leave=True,
    )
    for i, v in enumerate(sweep_values):
        cfg = dict(base_config)
        cfg[override_param] = v
        problem_cfg, solver_cfg = _split_config(cfg)
        for j in range(n_trials):
            hmm, jpts = make_problem(seed=seeds[j], **problem_cfg)
            trials = trial_errors(
                hmm, jpts, seed=seeds[j],
                max_iter=solver_cfg.get("max_iter", 500),
                tol=solver_cfg.get("tol", 1e-15),
                hard_lambda_T=solver_cfg.get("hard_lambda_T", 0.0),
            )
            for tr in trials:
                raw[tr.method][i].append(tr.total_err)
                raw_time[tr.method][i].append(tr.elapsed_s)
            running = {m: float(np.mean(raw[m][i])) for m in CP_METHODS}
            bar.set_postfix_str(
                f"{sweep_name}={v}  "
                + "  ".join(f"{m[0]}={running[m]:.3f}" for m in CP_METHODS),
                refresh=False,
            )
            bar.update(1)
    bar.close()

    if verbose:
        for i, v in enumerate(sweep_values):
            means = {m: float(np.mean(raw[m][i])) for m in CP_METHODS}
            print(
                f"  [{sweep_name}={v}]  "
                + "  ".join(f"{m}={means[m]:.4f}" for m in CP_METHODS)
            )

    summary = aggregate_sweep(sweep_values, raw)
    _attach_timing(summary, sweep_values, raw_time, CP_METHODS)
    return sweep_values, summary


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
) -> Tuple[List, Dict[str, Dict[str, np.ndarray]]]:
    """
    Generic sweep runner: ``trial_fn(hmm, jpts, **solver_cfg) -> List[TrialResult]``.
    """
    if seeds is None:
        seeds = list(range(n_trials))
    assert len(seeds) >= n_trials

    raw: Dict[str, Dict[int, List[float]]] = {
        m: {i: [] for i in range(len(sweep_values))} for m in methods
    }
    raw_time: Dict[str, Dict[int, List[float]]] = {
        m: {i: [] for i in range(len(sweep_values))} for m in methods
    }

    total = len(sweep_values) * n_trials
    bar = tqdm(
        total=total,
        desc=f"sweep[{sweep_name}]",
        unit="trial",
        disable=not show_progress,
        leave=True,
    )
    for i, v in enumerate(sweep_values):
        cfg = dict(base_config)
        cfg[override_param] = v
        problem_cfg, solver_cfg = _split_config(cfg)
        for j in range(n_trials):
            hmm, jpts = make_problem(seed=seeds[j], **problem_cfg)
            trials = trial_fn(
                hmm, jpts, seed=seeds[j], **solver_cfg,
            )
            for tr in trials:
                raw[tr.method][i].append(tr.total_err)
                raw_time[tr.method][i].append(tr.elapsed_s)
            running = {m: float(np.mean(raw[m][i])) for m in methods}
            bar.set_postfix_str(
                f"{sweep_name}={v}  "
                + "  ".join(f"{m[:4]}={running[m]:.3f}" for m in methods),
                refresh=False,
            )
            bar.update(1)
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
    return sweep_values, summary


_PALETTE = _DEFAULT_PALETTE


def _safe_lower(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Clip the lower band so it stays positive on log axes."""
    return np.maximum(arr, eps)


def _plot_band(
    ax, x, summary, *, log_y: bool, methods: Tuple[str, ...],
    palette: Optional[Dict[str, str]] = None,
) -> None:
    """
    GP-style band visualization, per method:
      - solid line at the median
      - one shaded band: 10th-90th percentile
      - individual trial points as faint dots (do not count as a band)
    """
    pal = palette or _PALETTE
    for m in methods:
        s = summary[m]
        color = pal.get(m, "#333333")
        med = s["median"]
        q10, q90 = s["q10"], s["q90"]
        if log_y:
            q10 = _safe_lower(q10)
            q90 = _safe_lower(q90)
            med = _safe_lower(med)
        ax.fill_between(x, q10, q90, color=color, alpha=0.20, linewidth=0)
        ax.plot(x, med, "-", color=color, lw=2.0, label=m)
        ax.plot(x, med, "o", color=color, ms=5, mec="white", mew=0.8)
        for xi, vals in zip(x, s["trials"]):
            if len(vals) <= 1:
                continue
            v = _safe_lower(vals) if log_y else vals
            ax.plot(np.full_like(v, xi, dtype=float), v,
                    ".", color=color, alpha=0.25, ms=3)


def _plot_box(
    ax, x, summary, *, log_y: bool, log_x: bool, methods: Tuple[str, ...],
    palette: Optional[Dict[str, str]] = None,
) -> None:
    """
    Box plots per (sweep value, method).  Boxes are placed at the sweep
    x positions and slightly offset per method so they don't overlap.
    """
    V = len(x)
    n_methods = len(methods)

    # Width = 18% of nearest x-gap (in linear or log space).
    if V >= 2:
        if log_x:
            log_x_arr = np.log10(np.maximum(x, 1e-12))
            gap = float(np.min(np.diff(log_x_arr)))
        else:
            gap = float(np.min(np.diff(x)))
    else:
        gap = 1.0
    box_w = 0.18 * abs(gap)
    # Per-method offset within [-3w, +3w] centred at the sweep value.
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * box_w * 1.6

    pal = palette or _PALETTE
    for k, m in enumerate(methods):
        color = pal.get(m, "#333333")
        positions = []
        data = []
        for i, xi in enumerate(x):
            vals = summary[m]["trials"][i]
            if log_y:
                vals = _safe_lower(vals)
            if log_x:
                xi_pos = 10.0 ** (np.log10(max(xi, 1e-12)) + offsets[k])
            else:
                xi_pos = xi + offsets[k]
            positions.append(xi_pos)
            data.append(vals)
        bp = ax.boxplot(
            data, positions=positions, widths=box_w,
            patch_artist=True, manage_ticks=False,
            showfliers=True, whis=(10, 90),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
            patch.set_edgecolor(color)
        for elt in ("whiskers", "caps", "medians"):
            for line in bp[elt]:
                line.set_color(color)
        for fly in bp["fliers"]:
            fly.set(marker=".", markerfacecolor=color,
                    markeredgecolor=color, alpha=0.5)
    # Legend proxy lines so the box plot still has a colour legend.
    for m in methods:
        ax.plot([], [], color=pal.get(m, "#333333"), lw=6, alpha=0.55, label=m)


def _plot_time(
    ax,
    x: np.ndarray,
    summary: Dict[str, Dict[str, np.ndarray]],
    *,
    methods: Tuple[str, ...],
    palette: Optional[Dict[str, str]] = None,
    log_x: bool = False,
) -> None:
    """Mean fit time per sweep x (averaged over trials), with trial scatter."""
    pal = palette or _PALETTE
    for m in methods:
        s = summary[m]
        if "time_mean" not in s:
            continue
        color = pal.get(m, "#333333")
        mean = s["time_mean"]
        q10, q90 = s["time_q10"], s["time_q90"]
        ax.fill_between(x, q10, q90, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, mean, "-o", color=color, lw=2.0, ms=5,
                mec="white", mew=0.8, label=m)
        for xi, vals in zip(x, s["time_trials"]):
            if len(vals) <= 1:
                continue
            ax.plot(
                np.full_like(vals, xi, dtype=float), vals,
                ".", color=color, alpha=0.25, ms=3,
            )
    ax.set_ylabel("Mean fit time (s)")
    ax.grid(True, alpha=0.3, which="both")
    if log_x:
        ax.set_xscale("log")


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
    style: str = "band",
    methods: Optional[Tuple[str, ...]] = None,
    palette: Optional[Dict[str, str]] = None,
) -> None:
    """
    Per-method visualisation of an error sweep.

    ``style`` selects the layout:
      - ``"band"`` (default): median line + a single 10-90 percentile band.
      - ``"box"``: box plots per method, jittered around each sweep x value.
      - ``"both"``: two side-by-side panels.

    On a log y-axis, lower band edges are clipped to a tiny positive epsilon
    so the shaded region renders cleanly instead of "falling off the bottom"
    when ``mean - std`` (or a low quantile) crosses zero.
    """
    import matplotlib.pyplot as plt

    style = style.lower()
    if style not in {"band", "box", "both"}:
        raise ValueError(f"unknown style {style!r}; use band/box/both")

    if methods is None:
        methods = CP_METHODS

    x = np.asarray(sweep_values, dtype=float)

    if palette is None and methods is not None:
        if any(m.startswith("Hard λ=") for m in methods):
            palette = build_spread_lambda_palette(methods)

    show_time = _has_timing(summary, methods)

    if style == "both":
        if show_time:
            fig = plt.figure(figsize=(15, 9))
            gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], hspace=0.38, wspace=0.25)
            ax_band = fig.add_subplot(gs[0, 0])
            ax_box = fig.add_subplot(gs[0, 1], sharey=ax_band)
            ax_time = fig.add_subplot(gs[1, :])
            axes = (ax_band, ax_box)
        else:
            fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
            ax_band, ax_box = axes
            ax_time = None
        _plot_band(ax_band, x, summary, log_y=log_y, methods=methods, palette=palette)
        ax_band.set_title("Median + 10-90% band",
                          fontsize=10, fontweight="bold")
        _plot_box(ax_box, x, summary, log_y=log_y, log_x=log_x,
                  methods=methods, palette=palette)
        ax_box.set_title("Box plots (whiskers = 10-90%)",
                          fontsize=10, fontweight="bold")
        for ax in axes:
            if log_x:
                ax.set_xscale("log")
            if log_y:
                ax.set_yscale("log")
            ax.grid(True, alpha=0.3, which="both")
            ax.legend(framealpha=0.9, fontsize=8, ncol=2)
        ax_band.set_xlabel("" if show_time else xlabel)
        ax_box.set_xlabel("" if show_time else xlabel)
        ax_band.set_ylabel(r"Total HMM error  $C(T,\hat T) + C(O,\hat O)$")
        if show_time and ax_time is not None:
            _plot_time(ax_time, x, summary, methods=methods,
                       palette=palette, log_x=log_x)
            ax_time.set_xlabel(xlabel)
            ax_time.legend(framealpha=0.9, fontsize=8, ncol=2)
        fig.suptitle(title, fontsize=12, fontweight="bold")
    else:
        if show_time:
            fig = plt.figure(figsize=(10, 8))
            gs = fig.add_gridspec(2, 1, height_ratios=[2, 1], hspace=0.28)
            ax = fig.add_subplot(gs[0])
            ax_time = fig.add_subplot(gs[1], sharex=ax)
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax_time = None
        if style == "band":
            _plot_band(ax, x, summary, log_y=log_y, methods=methods, palette=palette)
        else:
            _plot_box(ax, x, summary, log_y=log_y, log_x=log_x,
                      methods=methods, palette=palette)
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("" if show_time else xlabel)
        ax.set_ylabel(r"Total HMM error  $C(T,\hat T) + C(O,\hat O)$")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(framealpha=0.9, fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3, which="both")
        if show_time and ax_time is not None:
            _plot_time(ax_time, x, summary, methods=methods,
                       palette=palette, log_x=log_x)
            ax_time.set_xlabel(xlabel)
            ax_time.legend(framealpha=0.9, fontsize=8, ncol=2)
            plt.setp(ax.get_xticklabels(), visible=False)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)
