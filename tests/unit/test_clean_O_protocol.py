"""
Regression: additive-noise experiments must score against the **clean**
emission law, never against O(σ_eff).

Bug history: building ground-truth O / P_true from √(σ_sig²+σ_n²) makes
noise “invisible” to the metric (error tracks 1/√m forever with no floor).
"""

from __future__ import annotations

import os
import runpy

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib import HMM
from hmm_lib.core.jpt import JPTBuilder

from tests.analysis.jpt_vs_samples import (
    SCORE_TARGET,
    _run_one_condition,
    bin_edges,
    continuous_means,
    sample_states,
)
from tests.sweeps.sweep_noise import make_noise_problem


def test_score_target_constant():
    assert SCORE_TARGET == "clean_O"


def test_make_noise_problem_O_independent_of_noise_std():
    """Same seed ⇒ same clean O for any σ_n (only observations change)."""
    kw = dict(K=4, D=20, N=3, m=5_000, epsilon=0.1, signal_std=0.125, seed=7)
    hmm0, _, data0 = make_noise_problem(**kw, noise_std=0.0)
    hmm1, _, data1 = make_noise_problem(**kw, noise_std=1.0)

    assert len(hmm0.O) == len(hmm1.O) == 3
    for O0, O1 in zip(hmm0.O, hmm1.O):
        np.testing.assert_allclose(O0, O1, rtol=0, atol=0)
    np.testing.assert_allclose(hmm0.T, hmm1.T)
    np.testing.assert_allclose(hmm0.pi, hmm1.pi)

    # Observations must differ when noise is present.
    assert any(not np.array_equal(a, b) for a, b in zip(data0, data1))


def test_jpt_run_one_condition_floors_under_noise():
    """Noisy emp vs clean P_true should not keep falling like σ_n=0."""
    rng = np.random.default_rng(0)
    K, D = 4, 30
    hmm = HMM.random(
        K=K, D=D, N=1, epsilon=0.1, emission_spread=1.0, rng=rng,
    )
    mus = continuous_means(K)
    sig = 0.125
    edges = bin_edges(mus, sig, D=D)
    m_max = 80_000
    states = sample_states(hmm.T, hmm.pi, m_max, rng)
    m_grid = np.array([2_000, 10_000, 80_000])

    _, rel0, _ = _run_one_condition(
        hmm.T, hmm.pi, states, mus, edges, D, sig, 0.0, m_grid, rng,
    )
    _, rel_noisy, _ = _run_one_condition(
        hmm.T, hmm.pi, states, mus, edges, D, sig, 1.0, m_grid, rng,
    )

    # Clean: last point clearly below the first (sampling rate).
    assert rel0[-1] < 0.5 * rel0[0]
    # Noisy: late improvement is small vs early (bias floor).
    assert rel_noisy[-1] > 0.7 * rel_noisy[1]
    assert rel_noisy[-1] > 3.0 * rel0[-1]


def test_make_noise_problem_jpt_mismatch_grows_with_noise():
    """Empirical JPTs drift farther from clean O as σ_n increases."""
    seed = 11
    base = dict(K=4, D=24, N=2, m=40_000, epsilon=0.1, signal_std=0.125, seed=seed)
    hmm0, jpts0, _ = make_noise_problem(**base, noise_std=0.0)
    hmm1, jpts1, _ = make_noise_problem(**base, noise_std=1.5)

    # Same clean parameters.
    for O0, O1 in zip(hmm0.O, hmm1.O):
        np.testing.assert_allclose(O0, O1)

    P_true = [JPTBuilder.from_OTpi(O, hmm0.T, hmm0.pi).P for O in hmm0.O]
    err0 = sum(
        float(np.linalg.norm(Pe - Pt)) for Pe, Pt in zip(jpts0, P_true)
    )
    err1 = sum(
        float(np.linalg.norm(Pe - Pt)) for Pe, Pt in zip(jpts1, P_true)
    )
    assert err1 > 1.5 * err0


if __name__ == "__main__":
    test_score_target_constant()
    test_make_noise_problem_O_independent_of_noise_std()
    test_jpt_run_one_condition_floors_under_noise()
    test_make_noise_problem_jpt_mismatch_grows_with_noise()
    print("ok")
