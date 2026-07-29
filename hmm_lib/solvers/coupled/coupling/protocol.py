"""FitBlock / CouplingBlock protocols and thin orchestration helpers."""

from __future__ import annotations

from typing import List, Protocol, Sequence, Tuple

import numpy as np

from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.utils.matching.permutation import align_channels_by_transition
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


def align_AOC_by_T_probes(
    state: SolverState,
    T_probes: List[np.ndarray],
    *,
    method: str,
    channel_weights: List[np.ndarray] | None = None,
) -> Tuple[List[np.ndarray], SolverState]:
    """Align A,O,C via transition probes; return (aligned probes, state)."""
    N = len(state.O)
    groups = [[state.A[n], state.O[n], state.C[n]] for n in range(N)]
    T_aligned, groups = align_channels_by_transition(
        T_probes,
        groups,
        method=method,
        reference_channel=0,
        channel_weights=channel_weights,
    )
    state.A = [groups[n][0] for n in range(N)]
    state.O = [groups[n][1] for n in range(N)]
    state.C = [groups[n][2] for n in range(N)]
    return T_aligned, state


def revive_cols(M: np.ndarray, n_rows: int, min_col_sum: float) -> np.ndarray:
    if min_col_sum <= 0.0:
        return M
    bad = M.sum(axis=0) < min_col_sum
    if not bad.any():
        return M
    M = M.copy()
    M[:, bad] = 1.0 / n_rows
    return M
