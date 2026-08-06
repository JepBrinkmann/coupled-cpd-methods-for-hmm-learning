"""Smoke tests for channel weights, cross-channel pairs, and sync_cpd."""

from __future__ import annotations

import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np

from hmm_lib import HMM, JPTBuilder, sample_hmm
from hmm_lib.solvers.coupled.coupling.protocol import (
    channel_weights_from_emissions,
    stack_OC,
)
from hmm_lib.solvers.coupled.registry import make_solver


def test_cross_channel_pairs_transpose_and_shape():
    rng = np.random.default_rng(0)
    hmm = HMM.random(K=3, D=12, N=3, epsilon=0.15, emission_spread=2.0, rng=rng)
    obs = sample_hmm(hmm, 20_000, rng=rng)
    pairs = JPTBuilder.cross_channel_pairs(obs, D=12, normalise=True)
    assert pairs.M.shape == (3, 3, 12, 12)
    assert len(pairs.unique_upper()) == 3
    for i in range(3):
        assert np.allclose(pairs.M[i, i], 0.0)
    assert np.allclose(pairs.M[0, 1], pairs.M[1, 0].T)
    pop = JPTBuilder.analytical_cross_channel_pairs(hmm.O, hmm.pi)
    assert pop.M.shape == pairs.M.shape
    # Empirical should be close-ish at m=20k
    gap = float(np.linalg.norm(pairs.M[0, 1] - pop.M[0, 1]))
    assert gap < 0.15


def test_channel_weights_prefer_low_overlap():
    rng = np.random.default_rng(1)
    # Orthogonal-ish columns vs identical columns
    O_good = np.eye(4, 3)
    O_good = O_good / O_good.sum(axis=0, keepdims=True)
    O_bad = np.ones((4, 3)) / 4.0
    w = channel_weights_from_emissions([O_good, O_bad])
    assert w.shape == (2,)
    assert w[0] > w[1]
    Os = [O_good, O_bad]
    Cs = [O_good @ np.eye(3), O_bad @ np.eye(3)]
    O_s, C_s = stack_OC(Os, Cs, w)
    assert O_s.shape == (8, 3)
    assert C_s.shape == (8, 3)


def test_sync_cpd_requires_cross_pairs():
    rng = np.random.default_rng(4)
    hmm = HMM.random(K=3, D=12, N=3, epsilon=0.1, emission_spread=2.0, rng=rng)
    obs = sample_hmm(hmm, 5000, rng=rng)
    jpts = JPTBuilder.empirical_set(obs, D=12).arrays()
    solver = make_solver(
        "sync_cpd", "stacked_nnls",
        K=3, max_iter=5, verbose=False, rng=rng,
    )
    try:
        solver.fit(jpts)
        raise AssertionError("expected ValueError without cross_pairs")
    except ValueError as e:
        assert "cross_pairs" in str(e)


def test_sync_cpd_fit_with_pairs():
    rng = np.random.default_rng(2)
    hmm = HMM.random(K=3, D=16, N=3, epsilon=0.1, emission_spread=2.5, rng=rng)
    obs = sample_hmm(hmm, 40_000, rng=rng)
    jpts = JPTBuilder.empirical_set(obs, D=16).arrays()
    pairs = JPTBuilder.cross_channel_pairs(obs, D=16)
    solver = make_solver(
        "sync_cpd", "stacked_nnls",
        K=3, max_iter=40, rho=0.0, verbose=False, rng=rng,
    )
    result = solver.fit(jpts, cross_pairs=pairs.M)
    assert result.T.shape == (3, 3)
    assert len(result.O) == 3
    assert result.n_iter >= 1


def test_use_channel_weights_soft_probe_runs():
    rng = np.random.default_rng(3)
    hmm = HMM.random(K=3, D=14, N=3, epsilon=0.1, emission_spread=2.0, rng=rng)
    obs = sample_hmm(hmm, 15_000, rng=rng)
    jpts = JPTBuilder.empirical_set(obs, D=14).arrays()
    solver = make_solver(
        "cpd_als", "soft_probe",
        K=3, max_iter=25, use_channel_weights=True, verbose=False, rng=rng,
    )
    result = solver.fit(jpts)
    assert result.T.shape == (3, 3)


if __name__ == "__main__":
    test_cross_channel_pairs_transpose_and_shape()
    test_channel_weights_prefer_low_overlap()
    test_sync_cpd_requires_cross_pairs()
    test_sync_cpd_fit_with_pairs()
    test_use_channel_weights_soft_probe_runs()
    print("ok")
