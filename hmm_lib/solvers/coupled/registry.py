"""Registry: fit × coupling combo factories."""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Type

import numpy as np

from hmm_lib.solvers.coupled.coupling import (
    CombinedForm2Coupling,
    ConsensusCoupling,
    EMBridgeCoupling,
    ManifoldPGCoupling,
    PermJointCoupling,
    SoftPermCoupling,
    SoftProbeCoupling,
    StackedMirrorCoupling,
    StackedNNLSCoupling,
    StackedPinvCoupling,
    StructTCoupling,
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
    MomentEMFit,
    SyncCPDFit,
)
from hmm_lib.solvers.coupled.state import SolverParams
from hmm_lib.utils.cpd.ops import DEFAULT_COUPLED_ALPHA


FIT_BLOCKS: Dict[str, Type] = {
    "cpd_als": CPDAlsFit,
    "hybrid": HybridFit,
    "cpd_als_extrap": CPDAlsExtrapFit,
    # Experimental (kept constructible; not in primary taxonomy 1–3)
    "cpd_als_delay": CPDAlsDelayFit,
    "bcd": BCDFit,
    "joint": JointFit,
    "moment_em": MomentEMFit,
    "cpd_cyclic": CPDCyclicFit,
    "form2_mm": Form2MMFit,
    "sync_cpd": SyncCPDFit,
}

# Competitive panel (taxonomy 1–4). ``cpd_als`` = 1 is frozen.
FIT_BLOCK_ORDER = [
    "cpd_als",
    "hybrid",
    "cpd_als_extrap",
    "sync_cpd",
]

# Tried on mild; not competitive until a major redesign.
FIT_BLOCK_EXPERIMENTAL = [
    "cpd_als_delay",
    "bcd",
    "joint",
    "moment_em",
    "cpd_cyclic",
    "form2_mm",
]

COUPLING_BLOCKS: Dict[str, Type] = {
    "soft_probe": SoftProbeCoupling,
    "stacked_nnls": StackedNNLSCoupling,
    "stacked_pinv": StackedPinvCoupling,
    "stacked_mirror": StackedMirrorCoupling,
    "manifold_pg": ManifoldPGCoupling,
    "combined_form2": CombinedForm2Coupling,
    "probe_consensus": ConsensusCoupling,
    "perm_joint": PermJointCoupling,
    # Experimental
    "soft_perm": SoftPermCoupling,
    "struct_T": StructTCoupling,
    "em_bridge": EMBridgeCoupling,
}

# Competitive panel (taxonomy a–h). ``soft_probe`` = a is frozen.
COUPLING_BLOCK_ORDER = [
    "soft_probe",
    "stacked_nnls",
    "stacked_pinv",
    "stacked_mirror",
    "manifold_pg",
    "combined_form2",
    "probe_consensus",
    "perm_joint",
]

COUPLING_BLOCK_EXPERIMENTAL = [
    "soft_perm",
    "struct_T",
    "em_bridge",
]

# Legacy named combos (+ taxonomy IDs as aliases)
NAMED_COMBOS: Dict[str, Tuple[str, str]] = {
    "coupled": ("cpd_als", "soft_probe"),
    "coupled_als_nnls": ("cpd_als", "stacked_nnls"),
    "pinv_bcd": ("bcd", "stacked_pinv"),
    "nnls_bcd": ("bcd", "stacked_nnls"),
    "mirror_bcd": ("bcd", "stacked_mirror"),
    "structured": ("hybrid", "stacked_nnls"),
    # Taxonomy v2 IDs (preferred)
    "1a": ("cpd_als", "soft_probe"),
    "1b": ("cpd_als", "stacked_nnls"),
    "1c": ("cpd_als", "stacked_pinv"),
    "1d": ("cpd_als", "stacked_mirror"),
    "1e": ("cpd_als", "manifold_pg"),
    "1f": ("cpd_als", "combined_form2"),
    "1g": ("cpd_als", "probe_consensus"),
    "1h": ("cpd_als", "perm_joint"),
    "2a": ("hybrid", "soft_probe"),
    "2b": ("hybrid", "stacked_nnls"),
    "2c": ("hybrid", "stacked_pinv"),
    "2d": ("hybrid", "stacked_mirror"),
    "2e": ("hybrid", "manifold_pg"),
    "2f": ("hybrid", "combined_form2"),
    "2g": ("hybrid", "probe_consensus"),
    "2h": ("hybrid", "perm_joint"),
    "3a": ("cpd_als_extrap", "soft_probe"),
    "3b": ("cpd_als_extrap", "stacked_nnls"),
    "3c": ("cpd_als_extrap", "stacked_pinv"),
    "3d": ("cpd_als_extrap", "stacked_mirror"),
    "3e": ("cpd_als_extrap", "manifold_pg"),
    "3f": ("cpd_als_extrap", "combined_form2"),
    "3g": ("cpd_als_extrap", "probe_consensus"),
    "3h": ("cpd_als_extrap", "perm_joint"),
    # Fit 4 — sync_cpd (pairwise same-time O sync)
    "4a": ("sync_cpd", "soft_probe"),
    "4b": ("sync_cpd", "stacked_nnls"),
    "4c": ("sync_cpd", "stacked_pinv"),
    "4d": ("sync_cpd", "stacked_mirror"),
    "4e": ("sync_cpd", "manifold_pg"),
    "4f": ("sync_cpd", "combined_form2"),
    "4g": ("sync_cpd", "probe_consensus"),
    "4h": ("sync_cpd", "perm_joint"),
    # v1 extrap aliases (old fit 6 → fit 3)
    "6a": ("cpd_als_extrap", "soft_probe"),
    "6b": ("cpd_als_extrap", "stacked_nnls"),
    "6c": ("cpd_als_extrap", "stacked_pinv"),
    "6d": ("cpd_als_extrap", "stacked_mirror"),
    "6e": ("cpd_als_extrap", "manifold_pg"),
    "6f": ("cpd_als_extrap", "combined_form2"),
    "6g": ("cpd_als_extrap", "probe_consensus"),
    "6h": ("cpd_als_extrap", "perm_joint"),
    "6l": ("cpd_als_extrap", "perm_joint"),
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
    o_passes: int = 2,
    simplex_proj: str = "abs",
    min_col_sum: float = 1e-8,
    store_jpt_recon_history: bool = True,
    track_perm_history: bool = True,
    verbose: bool = False,
    rng: Optional[np.random.Generator] = None,
    warm_start=None,
    init: str = "random",
    init_epsilon: float = 0.1,
    align_reference: str = "prev_T",
    consensus_keep_frac: float = 0.75,
    use_channel_weights: bool = False,
    sync_alpha: float = 0.95,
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
        o_passes=o_passes,
        simplex_proj=simplex_proj,
        min_col_sum=min_col_sum,
        store_jpt_recon_history=store_jpt_recon_history,
        track_perm_history=track_perm_history,
        verbose=verbose,
        align_reference=align_reference,
        consensus_keep_frac=consensus_keep_frac,
        use_channel_weights=use_channel_weights,
        sync_alpha=sync_alpha,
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
    from hmm_lib.solvers.coupled.naming import canonicalize_method

    raw = str(name).strip()
    key = raw.lower().replace("-", "_")
    canon = canonicalize_method(raw)

    fit = coupling = None
    legacy = None

    if raw in NAMED_COMBOS:
        fit, coupling = NAMED_COMBOS[raw]
        legacy = raw
    elif key in NAMED_COMBOS:
        fit, coupling = NAMED_COMBOS[key]
        legacy = key
    elif canon in NAMED_COMBOS:
        fit, coupling = NAMED_COMBOS[canon]
        legacy = canon
    elif "+" in canon:
        f, c = canon.split("+", 1)
        f, c = f.strip(), c.strip()
        if f in FIT_BLOCKS and c in COUPLING_BLOCKS:
            fit, coupling = f, c
            legacy = canon

    if fit is None or coupling is None:
        raise ValueError(
            f"unknown combo {name!r}; choose from {sorted(NAMED_COMBOS)} "
            f"or a registry key like 'bcd+stacked_pinv' / legacy class name"
        )

    # Sensible defaults matching legacy classes / taxonomy IDs
    if legacy in {"coupled", "1a", "Coupled", "CoupledCPD"} and "rho" not in kwargs:
        kwargs.setdefault("rho", 0.85)
        kwargs.setdefault("max_iter", 2500)
    if legacy in {"coupled_als_nnls", "1b", "ALS+NNLS"} and "rho" not in kwargs:
        kwargs.setdefault("rho", 0.0)
    if legacy in {"mirror_bcd", "bcd+stacked_mirror"}:
        kwargs.setdefault("init", "identity_perturbed")
    # Extrap (v2 fit 3 / v1 fit 6)
    if (
        legacy in {
            "3a", "3b", "3c", "3d", "3e", "3f", "3g", "3h",
            "6a", "6b", "6c", "6d", "6e", "6f", "6g", "6h", "6l",
        }
        or (isinstance(legacy, str) and len(legacy) == 2 and legacy[0] in "36"
            and legacy[1] in "abcdefgh")
        or fit == "cpd_als_extrap"
    ):
        # Only auto-enable γ when constructed via a named/extrap ID path,
        # not when the user already set momentum_beta.
        kwargs.setdefault("momentum_beta", 0.1)
    if legacy in {"3a", "6a"} and "rho" not in kwargs:
        kwargs.setdefault("rho", 0.85)
    if legacy in {"2g", "3g", "4g", "6g", "1g"} and "rho" not in kwargs:
        kwargs.setdefault("rho", 0.85)
    if coupling == "perm_joint":
        kwargs.setdefault("md_inner", 2)
    if fit == "sync_cpd":
        kwargs.setdefault("sync_alpha", 0.95)
    return make_solver(fit, coupling, **kwargs)
