"""Unit tests for dense same-time D^N joint + order-N CP-ALS."""

from __future__ import annotations

import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np

from hmm_lib import HMM, sample_hmm
from hmm_lib.core.jpt import (
    analytical_same_time_joint,
    sample_same_time_joint,
    same_time_budget,
)
from hmm_lib.utils.cpd import fit_same_time_cpd
from hmm_lib.utils.matching.permutation import (
    find_best_permutation_joint_emission_brute,
)


def test_same_time_budget_cancels_large():
    b_ok = same_time_budget(D=5, N=3, K=3, max_entries=1000)
    assert b_ok.ok and b_ok.n_entries == 125
    assert b_ok.n_cp_params == 3 * 5 * 3 + 3
    b_bad = same_time_budget(D=30, N=5, K=4, max_entries=2_000_000)
    assert not b_bad.ok
    assert b_bad.n_entries == 30**5


def test_sample_same_time_joint_refuses_huge():
    rng = np.random.default_rng(0)
    hmm = HMM.random(K=2, D=4, N=2, rng=rng)
    obs = sample_hmm(hmm, 100, rng=rng)
    try:
        sample_same_time_joint(obs, D=4, max_entries=10)
        raise AssertionError("expected MemoryError")
    except MemoryError:
        pass


def test_analytical_and_fit_recover_O():
    rng = np.random.default_rng(1)
    K, D, N, m = 3, 6, 3, 80_000
    hmm = HMM.random(
        K=K, D=D, N=N, epsilon=0.15, emission_spread=2.5, rng=rng,
    )
    pop = analytical_same_time_joint(hmm.O, hmm.pi, max_entries=10_000)
    assert pop.M.shape == (D,) * N
    assert abs(pop.M.sum() - 1.0) < 1e-10

    # Fit on population tensor (oracle) — should nearly recover O
    fit = fit_same_time_cpd(
        pop.M, K, max_iter=60, n_inits=4, rng=rng, tol=1e-10,
    )
    perm = find_best_permutation_joint_emission_brute(hmm.O, fit.O)
    errs = []
    for n in range(N):
        On = fit.O[n][:, perm]
        errs.append(
            float(np.linalg.norm(hmm.O[n] - On) / np.linalg.norm(hmm.O[n]))
        )
    assert float(np.mean(errs)) < 0.05, errs
    assert fit.rec_error < 1e-4

    # Empirical at large m should also be decent
    obs = sample_hmm(hmm, m, rng=rng)
    emp = sample_same_time_joint(obs, D=D, max_entries=10_000)
    fit_e = fit_same_time_cpd(
        emp.M, K, max_iter=60, n_inits=3, rng=rng,
    )
    perm_e = find_best_permutation_joint_emission_brute(hmm.O, fit_e.O)
    errs_e = [
        float(
            np.linalg.norm(hmm.O[n] - fit_e.O[n][:, perm_e])
            / np.linalg.norm(hmm.O[n])
        )
        for n in range(N)
    ]
    assert float(np.mean(errs_e)) < 0.15, errs_e


if __name__ == "__main__":
    test_same_time_budget_cancels_large()
    test_sample_same_time_joint_refuses_huge()
    test_analytical_and_fit_recover_O()
    print("ALL PASSED")
