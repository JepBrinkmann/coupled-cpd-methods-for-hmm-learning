"""JointFit (experimental): proximal ALS toward Form-2 / OT structure.

Replaces the earlier ADMM-lite dualisation (which clipped and stalled) with
the closed-form ridge / proximal ALS already in ``hmm_lib.utils.cpd.ops``:

    min_X  || P_unfold − X (V ⊙ W)ᵀ ||_F²  +  λ || X − X_target ||_F²

with ``X_target = Form2`` for A and ``X_target = O T`` for C.  This keeps
CP uniqueness from the data term while honestly pulling toward HMM
structure in the normal equations (not a post-hoc convex mix of the
unconstrained ALS solution).
"""

from __future__ import annotations

from hmm_lib.solvers.coupled.coupling.protocol import project_cols
from hmm_lib.solvers.coupled.state import SolverContext, SolverState
from hmm_lib.solvers.cpd.cpd import form2_A
from hmm_lib.utils.cpd.ops import als_update, proximal_als_update


class JointFit:
    """Proximal ALS toward Form-2 / OT (structured ridge on A and C)."""

    def step(self, state: SolverState, ctx: SolverContext) -> SolverState:
        alpha = ctx.params.alpha
        # Proximal strength equivalent to soft-blend weight:
        #   λ = ((1-α)/α) * λ_A
        # With defaults α=0.95, λ_A=1 → λ≈0.053 (light structural pull).
        lam_A = max(float(ctx.params.lambda_A), 0.0)
        lam = ((1.0 - alpha) / max(alpha, 1e-12)) * lam_A
        T, pi = state.T, state.pi

        for n in range(ctx.N):
            A_n, O_n, C_n = state.A[n], state.O[n], state.C[n]

            A0 = form2_A(O_n, T, pi)
            A_n = project_cols(
                proximal_als_update(ctx.P1[n], O_n, C_n, A0, lam), ctx,
            )

            O_n = project_cols(als_update(ctx.P2[n], A_n, C_n), ctx)

            C0 = O_n @ T
            C_n = project_cols(
                proximal_als_update(ctx.P3[n], A_n, O_n, C0, lam), ctx,
            )

            state.A[n], state.O[n], state.C[n] = A_n, O_n, C_n

        return state
