"""Registry: fit × coupling combo factories."""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Type

import numpy as np

from hmm_lib.solvers.coupled.coupling import (
    CombinedForm2Coupling,
    ConsensusCoupling,
    ManifoldPGCoupling,
    SoftProbeCoupling,
    StackedMirrorCoupling,
    StackedNNLSCoupling,
    StackedPinvCoupling,
)
from hmm_lib.solvers.coupled.driver import JPTSolver
from hmm_lib.solvers.coupled.fit import (
    BCDFit,
    CPDAlsDelayFit,
    CPDAlsExtrapFit,
    CPDAlsFit,
    CPDCyclicFit,
    Form2MMFit,
    HybridFit,
    JointFit,
)
from hmm_lib.solvers.coupled.state import SolverParams
from hmm_lib.utils.cpd.ops import DEFAULT_COUPLED_ALPHA


FIT_BLOCKS: Dict[str, Type] = {
    "cpd_als": CPDAlsFit,
    "cpd_als_delay": CPDAlsDelayFit,
    "cpd_als_extrap": CPDAlsExtrapFit,
    "cpd_cyclic": CPDCyclicFit,
    "bcd": BCDFit,
    "form2_mm": Form2MMFit,
    "hybrid": HybridFit,
    "joint": JointFit,
}

# Taxonomy 1–5 first; experimental fits appended (not in mild default panel).
FIT_BLOCK_ORDER = [
    "cpd_als", "cpd_als_delay", "bcd", "hybrid", "joint", "cpd_als_extrap",
]
FIT_BLOCK_EXPERIMENTAL = ["cpd_cyclic", "form2_mm"]

COUPLING_BLOCKS: Dict[str, Type] = {
    "soft_probe": SoftProbeCoupling,
    "stacked_nnls": StackedNNLSCoupling,
    "stacked_pinv": StackedPinvCoupling,
    "stacked_mirror": StackedMirrorCoupling,
    "manifold_pg": ManifoldPGCoupling,
    "combined_form2": CombinedForm2Coupling,
    "probe_consensus": ConsensusCoupling,
}

COUPLING_BLOCK_ORDER = [
    "soft_probe",
    "stacked_nnls",
    "stacked_pinv",
    "stacked_mirror",
    "manifold_pg",
    "combined_form2",
    "probe_consensus",
]

# Legacy named combos (+ taxonomy IDs as aliases)
NAMED_COMBOS: Dict[str, Tuple[str, str]] = {
    "coupled": ("cpd_als", "soft_probe"),
    "coupled_als_nnls": ("cpd_als", "stacked_nnls"),
    "pinv_bcd": ("bcd", "stacked_pinv"),
    "nnls_bcd": ("bcd", "stacked_nnls"),
    "mirror_bcd": ("bcd", "stacked_mirror"),
    "structured": ("hybrid", "stacked_nnls"),
    # Taxonomy IDs (preferred)
    "1a": ("cpd_als", "soft_probe"),
    "1b": ("cpd_als", "stacked_nnls"),
    "3b": ("bcd", "stacked_nnls"),
    "3c": ("bcd", "stacked_pinv"),
    "3d": ("bcd", "stacked_mirror"),
    "4b": ("hybrid", "stacked_nnls"),
    "4c": ("hybrid", "stacked_pinv"),
    "4d": ("hybrid", "stacked_mirror"),
    "4e": ("hybrid", "manifold_pg"),
    "4f": ("hybrid", "combined_form2"),
    "4g": ("hybrid", "probe_consensus"),
    "6a": ("cpd_als_extrap", "soft_probe"),
    "6b": ("cpd_als_extrap", "stacked_nnls"),
    "6c": ("cpd_als_extrap", "stacked_pinv"),
    "6d": ("cpd_als_extrap", "stacked_mirror"),
    "6e": ("cpd_als_extrap", "manifold_pg"),
    "6f": ("cpd_als_extrap", "combined_form2"),
    "6g": ("cpd_als_extrap", "probe_consensus"),
}


def make_solver(
    fit: str,
    coupling: str,
    *,
    K: int,
    alpha: float = DEFAULT_COUPLED_ALPHA,
    rho: float = 0.85,
    max_iter: int = 500,
    tol: float = 1e-15,
    perm_method: str = "brute",
    lambda_T: float = 0.0,
    momentum_beta: float = 0.0,
    ls_weight: float = 0.6,
    md_step_T: float = 0.3,
    md_step_O: float = 0.3,
    md_inner: int = 3,
    align_freq: int = 1,
    lambda_A: float = 1.0,
    use_nnls_O: bool = False,
    o_passes: int = 2,
    simplex_proj: str = "abs",
    min_col_sum: float = 1e-8,
    store_jpt_recon_history: bool = True,
    verbose: bool = False,
    rng: Optional[np.random.Generator] = None,
    warm_start=None,
    init: str = "random",
    init_epsilon: float = 0.1,
    align_reference: str = "prev_T",
    consensus_keep_frac: float = 0.75,
) -> JPTSolver:
    if fit not in FIT_BLOCKS:
        raise ValueError(f"unknown fit block {fit!r}; choose from {sorted(FIT_BLOCKS)}")
    if coupling not in COUPLING_BLOCKS:
        raise ValueError(
            f"unknown coupling block {coupling!r}; choose from {sorted(COUPLING_BLOCKS)}"
        )
    params = SolverParams(
        K=K,
        alpha=alpha,
        rho=rho,
        max_iter=max_iter,
        tol=tol,
        perm_method=perm_method,
        lambda_T=lambda_T,
        momentum_beta=momentum_beta,
        ls_weight=ls_weight,
        md_step_T=md_step_T,
        md_step_O=md_step_O,
        md_inner=md_inner,
        align_freq=align_freq,
        lambda_A=lambda_A,
        use_nnls_O=use_nnls_O,
        o_passes=o_passes,
        simplex_proj=simplex_proj,
        min_col_sum=min_col_sum,
        store_jpt_recon_history=store_jpt_recon_history,
        verbose=verbose,
        align_reference=align_reference,
        consensus_keep_frac=consensus_keep_frac,
    )
    return JPTSolver(
        fit_block=FIT_BLOCKS[fit](),
        coupling_block=COUPLING_BLOCKS[coupling](),
        params=params,
        rng=rng,
        warm_start=warm_start,
        init=init,
        init_epsilon=init_epsilon,
        desc=f"{fit}+{coupling}",
    )


def make_named_solver(name: str, **kwargs) -> JPTSolver:
    key = name.lower().replace("-", "_")
    # Accept taxonomy IDs case-sensitively via NAMED_COMBOS first.
    if name in NAMED_COMBOS:
        fit, coupling = NAMED_COMBOS[name]
        legacy = name
    elif key in NAMED_COMBOS:
        fit, coupling = NAMED_COMBOS[key]
        legacy = key
    else:
        raise ValueError(f"unknown combo {name!r}; choose from {sorted(NAMED_COMBOS)}")
    # Sensible defaults matching legacy classes
    if legacy in {"coupled", "1a"} and "rho" not in kwargs:
        kwargs.setdefault("rho", 0.85)
        kwargs.setdefault("max_iter", 2500)
    if legacy in {"coupled_als_nnls", "1b"} and "rho" not in kwargs:
        kwargs.setdefault("rho", 0.0)
    if legacy in {"mirror_bcd", "3d"}:
        kwargs.setdefault("init", "identity_perturbed")
    if legacy in {"6a", "6b", "6c", "6d", "6e", "6f", "6g"} or (
        isinstance(name, str) and name.startswith("6") and len(name) == 2
    ):
        kwargs.setdefault("momentum_beta", 0.1)
    if legacy in {"6a"} and "rho" not in kwargs:
        kwargs.setdefault("rho", 0.85)
    if legacy in {"4g", "6g", "1g"} and "rho" not in kwargs:
        kwargs.setdefault("rho", 0.85)
    return make_solver(fit, coupling, **kwargs)
