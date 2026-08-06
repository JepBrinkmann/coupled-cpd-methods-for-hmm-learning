"""Per-iteration non-identity permutation counts in FitResult."""

from __future__ import annotations

import os
import runpy

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib.core.jpt import JPTBuilder
from hmm_lib.solvers.coupled.registry import make_solver
from hmm_lib.utils.matching.permutation import is_identity_perm, perm_to_matrix


def test_is_identity_perm():
    assert is_identity_perm(np.eye(4))
    assert not is_identity_perm(perm_to_matrix(np.array([1, 0, 2, 3])))


def test_perm_count_history_populated():
    rng = np.random.default_rng(0)
    K, D, N = 3, 8, 4
    from hmm_lib import HMM

    hmm = HMM.random(K=K, D=D, N=N, epsilon=0.15, rng=rng)
    builder = JPTBuilder(m=5000, rng=rng)
    jpts = [builder.build(hmm, n) for n in range(N)]

    solver = make_solver(
        "cpd_als",
        "stacked_nnls",
        K=K,
        max_iter=12,
        verbose=False,
        store_jpt_recon_history=False,
    )
    result = solver.fit(jpts)

    assert result.perm_count_history is not None
    assert len(result.perm_count_history) == result.n_iter
    assert all(0 <= c <= N for c in result.perm_count_history)
    # Early iterations typically permute more channels than late ones.
    assert max(result.perm_count_history[:3]) >= min(result.perm_count_history[-3:])


def test_perm_count_history_disabled():
    rng = np.random.default_rng(1)
    K, D, N = 3, 8, 2
    from hmm_lib import HMM

    hmm = HMM.random(K=K, D=D, N=N, epsilon=0.15, rng=rng)
    builder = JPTBuilder(m=2000, rng=rng)
    jpts = [builder.build(hmm, n) for n in range(N)]

    solver = make_solver(
        "cpd_als",
        "stacked_nnls",
        K=K,
        max_iter=3,
        verbose=False,
        track_perm_history=False,
    )
    result = solver.fit(jpts)
    assert result.perm_count_history is None
