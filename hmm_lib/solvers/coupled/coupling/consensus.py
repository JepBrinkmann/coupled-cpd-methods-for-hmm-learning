"""Consensus / cluster coupling — robust central T from T-probes.

Skips a single stacked LS. Instead:
  1. form per-channel probes T^{(n)} = ψ(pinv(O^{(n)}) C^{(n)})
  2. medoid-align probes in orbit distance (shared-T geometry only)
  3. trim outlier channels
  4. average inlier probes (optional ρ toward T_prev)
"""

from __future__ import annotations

import numpy as np

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    align_AOC_by_T_probes,
    apply_lambda_T,
    project_cols,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverState


def _inlier_mask(distances: np.ndarray, keep_frac: float) -> np.ndarray:
    """
    Keep the closest ``keep_frac`` fraction of channels to the medoid.

    Always keeps at least 2 channels when N >= 2 (otherwise consensus is
    meaningless).  Falls back to all channels if trimming would leave < 2.
    """
    N = int(distances.shape[0])
    if N <= 2:
        return np.ones(N, dtype=bool)
    keep_frac = float(np.clip(keep_frac, 0.0, 1.0))
    n_keep = max(2, int(np.ceil(keep_frac * N)))
    if n_keep >= N:
        return np.ones(N, dtype=bool)
    order = np.argsort(distances)
    mask = np.zeros(N, dtype=bool)
    mask[order[:n_keep]] = True
    return mask


class ConsensusCoupling:
    """
    Robust probe consensus coupling (taxonomy **g**).

    Aligns on **T probes only** (emissions differ per channel and are never
    used as a matching signal).  Uses the medoid probe as reference, drops
    outlier channels, and averages the inliers.  Optional ``rho`` blends
    toward ``T_prev`` like soft_probe.
    """

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        params = ctx.params
        K = ctx.K

        T_probes = [
            project_cols(np.linalg.pinv(state.O[n]) @ state.C[n], ctx)
            for n in range(ctx.N)
        ]
        # Always medoid-align for consensus (independent of SolverParams).
        T_aligned, state = align_AOC_by_T_probes(
            state,
            T_probes,
            method=params.perm_method,
            reference="medoid",
        )

        # Distances to medoid in the shared labelling (plain Frobenius).
        # Medoid is the probe with minimum sum of orbit distances; after
        # alignment it is the one equal to the reference labelling.
        # Use the coordinate-wise median as a robust centre for trimming.
        stacked = np.stack(T_aligned, axis=0)  # (N, K, K)
        centre = np.median(stacked, axis=0)
        distances = np.asarray([
            float(np.linalg.norm(Tn - centre, "fro")) for Tn in T_aligned
        ])
        keep_frac = float(getattr(params, "consensus_keep_frac", 0.75))
        mask = _inlier_mask(distances, keep_frac)
        inliers = [T_aligned[i] for i in range(ctx.N) if mask[i]]
        T_avg = np.mean(inliers, axis=0)

        rho = float(params.rho)
        T_prev = state.T_prev if state.T_prev is not None else state.T
        if rho > 0.0:
            T = project_cols(rho * T_prev + (1.0 - rho) * T_avg, ctx)
        else:
            T = project_cols(T_avg, ctx)

        T = apply_lambda_T(T, params.lambda_T, K)
        T = project_cols(T, ctx)

        state.T = T
        state.pi = _stationary(T)
        return state
