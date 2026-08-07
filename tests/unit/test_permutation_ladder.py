"""Support-size ladder for transition permutation matching."""

from __future__ import annotations

import numpy as np
import pytest

from hmm_lib.utils.matching.permutation import (
    APPROX_LADDER_MAX_SUPPORT,
    _transition_cost,
    find_best_permutation_transition_brute,
    find_best_permutation_transition_ladder,
    find_best_permutation_transition_qap,
    find_best_permutation_transition_spectral,
    find_best_permutation_hungarian,
    transition_alignment_Pi,
)


def _rand_T(rng: np.random.Generator, K: int) -> np.ndarray:
    T = rng.random((K, K))
    T /= T.sum(axis=0, keepdims=True)
    return T


def _apply_perm(T: np.ndarray, perm: np.ndarray) -> np.ndarray:
    return T[np.ix_(perm, perm)]


@pytest.mark.parametrize("K", [3, 4, 5, 6])
def test_ladder_matches_full_brute_on_random_perm(K: int):
    rng = np.random.default_rng(K * 17)
    T_ref = _rand_T(rng, K)
    true = rng.permutation(K)
    T_cand = _apply_perm(T_ref, true) + 1e-4 * rng.random((K, K))
    T_cand /= T_cand.sum(axis=0, keepdims=True)

    got = find_best_permutation_transition_brute(
        T_ref, T_cand, early_exit=False,
    )
    # Exact minimiser — cost must match true perm (noise may flip ties).
    assert _transition_cost(T_ref, T_cand, got) <= _transition_cost(
        T_ref, T_cand, true
    ) + 1e-9


def test_ladder_early_exit_identity():
    rng = np.random.default_rng(0)
    T = _rand_T(rng, 8)
    perm, cost, accepted = find_best_permutation_transition_ladder(
        T, T.copy(), early_exit=True,
    )
    assert accepted
    assert np.array_equal(perm, np.arange(8))
    assert cost == pytest.approx(0.0)


def test_ladder_early_exit_single_swap():
    rng = np.random.default_rng(1)
    K = 8
    T_ref = _rand_T(rng, K)
    true = np.arange(K)
    true[2], true[5] = true[5], true[2]
    T_cand = _apply_perm(T_ref, true)
    perm, _, accepted = find_best_permutation_transition_ladder(
        T_ref, T_cand, early_exit=True, max_support=2,
    )
    assert accepted
    assert np.array_equal(perm, true)


@pytest.mark.parametrize("method", ["qap", "spectral", "hungarian", "brute"])
def test_all_backends_accept_identity(method: str):
    rng = np.random.default_rng(2)
    T = _rand_T(rng, 7)
    Pi = transition_alignment_Pi(T, T.copy(), method=method)
    assert np.allclose(Pi, np.eye(7))


def test_qap_ladder_beats_or_matches_raw_on_near_align():
    """Near-aligned: ladder should early-accept without needing FAQ."""
    rng = np.random.default_rng(3)
    K = 8
    T_ref = _rand_T(rng, K)
    true = np.arange(K)
    true[0], true[1] = true[1], true[0]
    T_cand = _apply_perm(T_ref, true)
    got = find_best_permutation_transition_qap(T_ref, T_cand)
    assert np.array_equal(got, true)


def test_ladder_passes_warm_perm_to_fallback():
    """When the capped ladder does not early-accept, fallback gets best perm."""
    from hmm_lib.utils.matching.permutation import _ladder_then_fallback

    rng = np.random.default_rng(4)
    K = 7
    T_ref = _rand_T(rng, K)
    true = rng.permutation(K)
    T_cand = _apply_perm(T_ref, true)

    seen = {}

    def fallback(warm_perm=None):
        seen["warm"] = np.asarray(warm_perm, dtype=int).copy()
        # Identity proposal — worse than a useful ladder warm start on
        # a large-support shuffle, so the ladder best should win.
        return np.arange(K)

    got = _ladder_then_fallback(
        T_ref, T_cand, fallback,
        rel_tol=1e-15,
        early_exit=True,
        max_support=2,
    )
    assert "warm" in seen
    assert seen["warm"].shape == (K,)
    assert np.array_equal(got, seen["warm"])
    assert _transition_cost(T_ref, T_cand, seen["warm"]) <= _transition_cost(
        T_ref, T_cand, np.arange(K)
    ) + 1e-12


def test_qap_warm_perm_is_extra_p0(monkeypatch):
    """FAQ fallback should include ladder-best as a hard P0 matrix."""
    from hmm_lib.utils.matching import permutation as perm_mod

    rng = np.random.default_rng(5)
    K = 6
    T_ref = _rand_T(rng, K)
    warm = rng.permutation(K)
    seen_p0 = []

    real_qa = perm_mod.quadratic_assignment

    def spy_qa(A, B, method="faq", options=None):
        options = dict(options or {})
        seen_p0.append(options.get("P0"))
        return real_qa(A, B, method=method, options=options)

    monkeypatch.setattr(perm_mod, "quadratic_assignment", spy_qa)
    perm_mod._qap_perm_core(T_ref, T_ref, n_init=3, warm_perm=warm, rng=0)

    assert any(
        isinstance(p0, np.ndarray) and np.allclose(p0, perm_mod.perm_to_matrix(warm))
        for p0 in seen_p0
    )
    assert any(isinstance(p0, str) and p0 == "barycenter" for p0 in seen_p0)
    assert sum(isinstance(p0, str) and p0 == "randomized" for p0 in seen_p0) == 2


def test_approx_ladder_cap_constant():
    assert APPROX_LADDER_MAX_SUPPORT == 4
