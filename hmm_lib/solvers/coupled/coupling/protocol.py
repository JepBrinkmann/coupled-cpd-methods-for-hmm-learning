"""FitBlock / CouplingBlock protocols and thin orchestration helpers."""

from __future__ import annotations

from typing import List, Protocol, Sequence, Tuple

import numpy as np

from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.utils.matching.permutation import (
    apply_permutation,
    pick_medoid_transition_index,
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


def _ensure_channel_Pi(state: SolverState, N: int, K: int) -> List[np.ndarray]:
    if state.channel_Pi is None or len(state.channel_Pi) != N:
        state.channel_Pi = [np.eye(K) for _ in range(N)]
    return state.channel_Pi


def record_channel_Pi(state: SolverState, n: int, Pi: np.ndarray) -> None:
    """Accumulate a factor-column permutation ``F ← F @ Pi.T`` on channel ``n``."""
    K = int(Pi.shape[0])
    N = len(state.O)
    pis = _ensure_channel_Pi(state, N, K)
    # Composition: apply previous map first, then Pi → F @ (Pi @ Pi_prev).T
    pis[n] = Pi @ pis[n]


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
        record_channel_Pi(state, n, Pi)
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

    # Medoid / explicit reference: apply perms here so channel_Pi is recorded.
    N = len(T_probes)
    if reference == "medoid":
        ref_idx = pick_medoid_transition_index(T_probes, method=method)
    elif reference in ("first",):
        ref_idx = 0
    else:
        ref_idx = int(reference)

    T_ref = T_probes[ref_idx]
    T_aligned: List[np.ndarray] = list(T_probes)
    for n in range(N):
        if n == ref_idx:
            continue
        Pi = transition_alignment_Pi(T_ref, T_probes[n], method=method)
        T_aligned[n], factors = apply_permutation(
            Pi, T_probes[n], [state.A[n], state.O[n], state.C[n]],
        )
        state.A[n], state.O[n], state.C[n] = factors[0], factors[1], factors[2]
        record_channel_Pi(state, n, Pi)
        if channel_weights is not None:
            channel_weights[n] = Pi @ channel_weights[n]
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
