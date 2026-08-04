"""FitBlock / CouplingBlock protocols and thin orchestration helpers."""

from __future__ import annotations

from typing import List, Protocol, Sequence, Tuple

import numpy as np

from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.utils.matching.permutation import (
    align_channels_by_transition,
    apply_permutation,
    transition_alignment_Pi,
)
from hmm_lib.utils.math import proj_col_simplex, proj_col_stochastic


class FitBlock(Protocol):
    def step(self, state: SolverState, ctx: SolverContext) -> SolverState: ...


class CouplingBlock(Protocol):
    def step(self, state: SolverState, ctx: SolverContext) -> SolverState: ...


def project_cols(M: np.ndarray, ctx: SolverContext) -> np.ndarray:
    if ctx.params.simplex_proj == "exact":
        return proj_col_simplex(M)
    return proj_col_stochastic(M)


def stack_OC(
    O: Sequence[np.ndarray],
    C: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    return np.vstack(O), np.vstack(C)


def apply_lambda_T(T: np.ndarray, lambda_T: float, K: int) -> np.ndarray:
    if lambda_T <= 0.0:
        return T
    w = lambda_T / (1.0 + lambda_T)
    return (1.0 - w) * T + w * np.eye(K)


def align_AOC_to_shared_T(
    state: SolverState,
    T_probes: List[np.ndarray],
    shared_T: np.ndarray,
    *,
    method: str,
) -> Tuple[List[np.ndarray], SolverState]:
    """
    Align each channel by matching its T-probe onto a **shared** T
    (typically ``T_prev`` from the previous outer iteration).

    Each channel still gets its own permutation ``P_n``; the reference is
    the shared iterate, not another channel's probe.  Emissions are never
    used as a matching signal.
    """
    T_aligned: List[np.ndarray] = []
    for n, probe in enumerate(T_probes):
        Pi = transition_alignment_Pi(shared_T, probe, method=method)
        T_n, factors = apply_permutation(
            Pi, probe, [state.A[n], state.O[n], state.C[n]],
        )
        state.A[n], state.O[n], state.C[n] = factors[0], factors[1], factors[2]
        T_aligned.append(T_n)
    return T_aligned, state


def align_AOC_by_T_probes(
    state: SolverState,
    T_probes: List[np.ndarray],
    *,
    method: str,
    channel_weights: List[np.ndarray] | None = None,
    reference: str | int | None = None,
) -> Tuple[List[np.ndarray], SolverState]:
    """
    Align A,O,C via transition probes; return (aligned probes, state).

    Matching uses **T probes only** (never emissions).  ``reference``:
    - ``\"prev_T\"`` (default): match each probe to ``T_prev`` / shared ``T``
    - ``\"medoid\"``: orbit-distance medoid among probes
    - ``\"first\"`` / ``0``: legacy channel-0 reference
    - ``int``: explicit channel index
    """
    if reference is None:
        reference = "prev_T"

    if reference in ("prev_T", "shared_T", "previous"):
        shared = state.T_prev if state.T_prev is not None else state.T
        return align_AOC_to_shared_T(
            state, T_probes, shared, method=method,
        )

    groups = [[state.A[n], state.O[n], state.C[n]] for n in range(len(state.O))]
    T_aligned, groups = align_channels_by_transition(
        T_probes,
        groups,
        method=method,
        reference_channel=reference,
        channel_weights=channel_weights,
    )
    N = len(groups)
    state.A = [groups[n][0] for n in range(N)]
    state.O = [groups[n][1] for n in range(N)]
    state.C = [groups[n][2] for n in range(N)]
    return T_aligned, state


def align_AOC_by_T_probes_ctx(
    state: SolverState,
    T_probes: List[np.ndarray],
    ctx: SolverContext,
    *,
    channel_weights: List[np.ndarray] | None = None,
) -> Tuple[List[np.ndarray], SolverState]:
    """Align using ``ctx.params.perm_method`` and ``align_reference``."""
    return align_AOC_by_T_probes(
        state,
        T_probes,
        method=ctx.params.perm_method,
        channel_weights=channel_weights,
        reference=getattr(ctx.params, "align_reference", "prev_T"),
    )


def revive_cols(M: np.ndarray, n_rows: int, min_col_sum: float) -> np.ndarray:
    if min_col_sum <= 0.0:
        return M
    bad = M.sum(axis=0) < min_col_sum
    if not bad.any():
        return M
    M = M.copy()
    M[:, bad] = 1.0 / n_rows
    return M
