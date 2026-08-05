"""SolverState, SolverContext, SolverParams for coupled JPT solvers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from hmm_lib.core.jpt import unfold
from hmm_lib.utils.cpd.ops import DEFAULT_COUPLED_ALPHA


@dataclass
class SolverParams:
    K: int
    alpha: float = DEFAULT_COUPLED_ALPHA
    rho: float = 0.85
    max_iter: int = 500
    tol: float = 1e-15
    perm_method: str = "brute"
    lambda_T: float = 0.0
    momentum_beta: float = 0.0
    ls_weight: float = 0.6
    md_step_T: float = 0.3
    md_step_O: float = 0.3
    md_inner: int = 3
    align_freq: int = 1
    lambda_A: float = 1.0
    o_passes: int = 2
    simplex_proj: str = "abs"
    min_col_sum: float = 1e-8
    store_jpt_recon_history: bool = True
    verbose: bool = False
    # Alignment reference among T-probes:
    #   "prev_T"  — match each probe to previous shared T (default)
    #   "medoid"  — orbit-distance medoid among probes
    #   "first"   — legacy channel-0 reference
    align_reference: str = "prev_T"
    # Fraction of channels kept as inliers for probe_consensus coupling.
    consensus_keep_frac: float = 0.75


@dataclass
class SolverContext:
    """Frozen problem data + params (set once at fit start)."""

    jpts: List[np.ndarray]
    P1: List[np.ndarray]
    P2: List[np.ndarray]
    P3: List[np.ndarray]
    K: int
    N: int
    D: int
    rng: np.random.Generator
    params: SolverParams

    @classmethod
    def from_jpts(
        cls,
        jpts: List[np.ndarray],
        params: SolverParams,
        rng: Optional[np.random.Generator] = None,
    ) -> "SolverContext":
        N = len(jpts)
        D = int(jpts[0].shape[0])
        return cls(
            jpts=jpts,
            P1=[unfold(P, 0) for P in jpts],
            P2=[unfold(P, 1) for P in jpts],
            P3=[unfold(P, 2) for P in jpts],
            K=params.K,
            N=N,
            D=D,
            rng=rng or np.random.default_rng(),
            params=params,
        )


@dataclass
class SolverState:
    """Coupled solver state. Fit writes A,O,C; coupling writes T,pi (+perms)."""

    A: List[np.ndarray]
    O: List[np.ndarray]
    C: List[np.ndarray]
    T: np.ndarray
    pi: np.ndarray
    iter: int = 0
    T_prev: Optional[np.ndarray] = None
    # Cumulative per-channel permutation matrices applied by the coupling
    # block since the last fit step consumed them (``F ← F @ Pi.T``).
    # Fit blocks with labelled caches (e.g. extrap) must apply the same map.
    channel_Pi: Optional[List[np.ndarray]] = None
