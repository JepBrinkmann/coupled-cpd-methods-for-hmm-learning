"""Outer-loop driver for coupled JPT solvers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from tqdm import tqdm

from hmm_lib.core.hmm import _stationary
from hmm_lib.solvers.coupled.coupling.protocol import (
    CouplingBlock,
    FitBlock,
    begin_perm_tracking,
    perm_channels_changed,
)
from hmm_lib.solvers.coupled.init import build_initial_state
from hmm_lib.solvers.coupled.state import SolverContext, SolverParams, SolverState
from hmm_lib.utils.jpt.hmm_jpt import reconstruct_jpt_from_OTpi
from hmm_lib.utils.math import proj_col_stochastic
from hmm_lib.utils.metrics import FitResult


@dataclass
class IterationHistory:
    loss: List[float] = field(default_factory=list)
    jpt_recon: List[List[np.ndarray]] = field(default_factory=list)
    dT: List[float] = field(default_factory=list)
    dO: List[float] = field(default_factory=list)
    n_perm: List[int] = field(default_factory=list)
    sync_applied: List[bool] = field(default_factory=list)


class JPTSolver:
    """Composable coupled solver: fit_block.step → coupling_block.step."""

    def __init__(
        self,
        fit_block: FitBlock,
        coupling_block: CouplingBlock,
        params: SolverParams,
        *,
        rng: Optional[np.random.Generator] = None,
        warm_start=None,
        init: str = "random",
        init_epsilon: float = 0.1,
        desc: str = "JPTSolver",
    ):
        self.fit_block = fit_block
        self.coupling_block = coupling_block
        self.params = params
        self.rng = rng or np.random.default_rng()
        self.warm_start = warm_start
        self.init = init
        self.init_epsilon = init_epsilon
        self.desc = desc

    def fit(
        self,
        jpts: List[np.ndarray],
        *,
        cross_pairs: Optional[np.ndarray] = None,
    ) -> FitResult:
        t0 = time.time()
        ctx = SolverContext.from_jpts(
            jpts, self.params, rng=self.rng, cross_pairs=cross_pairs,
        )
        state = build_initial_state(
            ctx,
            warm_start=self.warm_start,
            init=self.init,
            init_epsilon=self.init_epsilon,
        )
        history = IterationHistory()
        p = self.params
        it = 0

        for it in tqdm(range(p.max_iter), desc=self.desc, disable=not p.verbose):
            O_prev = [O.copy() for O in state.O]
            state.T_prev = state.T.copy()

            state.last_sync_applied = None
            state = self.fit_block.step(state, ctx)
            if state.last_sync_applied is not None:
                history.sync_applied.append(state.last_sync_applied)
            begin_perm_tracking(state)
            state = self.coupling_block.step(state, ctx)
            state.iter = it + 1
            n_perm = perm_channels_changed(state)
            state.last_n_perm = n_perm
            if p.track_perm_history:
                history.n_perm.append(n_perm)

            # Keep pi consistent if coupling forgot (should always set)
            if state.pi is None or state.pi.shape[0] != ctx.K:
                from hmm_lib.core.hmm import _stationary
                state.pi = _stationary(state.T)

            dT = float(np.linalg.norm(state.T - state.T_prev, "fro"))
            dO = float(sum(np.linalg.norm(state.O[n] - O_prev[n], "fro") for n in range(ctx.N)))
            history.dT.append(dT)
            history.dO.append(dO)

            total_loss = 0.0
            recon: List[np.ndarray] = []
            for n in range(ctx.N):
                O_n = proj_col_stochastic(state.O[n])
                P_hat = reconstruct_jpt_from_OTpi(O_n, state.T, state.pi)
                recon.append(P_hat)
                total_loss += float(np.linalg.norm((jpts[n] - P_hat).ravel()))
            history.loss.append(total_loss)
            if p.store_jpt_recon_history:
                history.jpt_recon.append(recon)

            rel = dT / max(np.linalg.norm(state.T_prev, "fro"), 1e-15)
            if p.verbose and (it % 50 == 0 or it < 3):
                print(f"  iter {it:4d}: ||dT||={dT:.2e}, ||dO||={dO:.2e}, loss={total_loss:.6e}")
            if rel < p.tol:
                break

        return FitResult(
            T=state.T,
            O=[proj_col_stochastic(state.O[n]) for n in range(ctx.N)],
            pi=state.pi,
            loss_history=history.loss,
            jpt_recon_history=history.jpt_recon if p.store_jpt_recon_history else None,
            jpt_recon_history_cpd=history.jpt_recon if p.store_jpt_recon_history else None,
            T_delta_history=history.dT,
            O_delta_history=history.dO,
            perm_count_history=history.n_perm if p.track_perm_history else None,
            sync_apply_history=history.sync_applied or None,
            n_iter=it + 1,
            converged=(it + 1 < p.max_iter),
            elapsed_s=time.time() - t0,
        )
