"""
hmm_lib.utils.matching.permutation
-------------------------
Utilities for resolving permutation ambiguity in CPD factor matrices.

Full algorithm notes, benchmarks, and recommended sweeps:
``docs/solvers/permutation_matching.md``.

CPD is unique only up to permutation of rank-1 components.  Which signal
to use depends on context:

* **Internal / cross-channel reconciliation** — always match on transition
  matrices ``T``.  A single state permutation ``perm`` (length ``K``) is
  applied to **rows and columns of ``T`` jointly**:
  ``T_aligned[i, j] = T[perm[i], perm[j]]``  (equivalently ``P T P^T``).
  Emissions / ``pi`` are only column-/entry-permuted to follow that same
  labelling.  Do **not** align on ``pi`` alone — it ignores the joint
  row/column structure of ``T``.

  Backends (``TRANSITION_PERM_METHODS``): ``brute``, ``hungarian`` (LAP
  heuristic), ``qap`` (FAQ), ``spectral``.
  Default in sweeps: brute for ``K <= DEFAULT_PERM_BRUTE_MAX_K`` (8),
  qap beyond (see ``tests.common.sweep_common.default_perm_method``).

  All backends share a **support-size ladder** fast path before any
  expensive search: identity → all 2-point perms (swaps) → all 3-point
  → … .  Early-accept when the Frobenius cost is below an adaptive
  tolerance (typical late ALS: identity).  ``brute`` continues the
  ladder through support ``K`` (exact).  Approximate backends cap the
  ladder at ``APPROX_LADDER_MAX_SUPPORT`` then run FAQ / LAP / spectral
  and keep whichever cost is better.  FAQ is **warm-started** from the
  ladder's best perm (extra ``P0``) in addition to barycenter / random
  restarts.

* **Hard-coupled cross-channel sync (Structured_BCD / PINV_BCD)** — recover
  per-channel ``T^(n) ≈ pinv(O^(n)) C_hat^(n)`` after the O block, then
  match channels on those ``T^(n)`` before the shared T update.

* **Ground-truth comparison / error checking** — use joint emission matching
  to find one shared permutation applied to T, all O[n], and pi.
  T is permuted on both axes; O and pi only on the state axis (columns).
"""

from __future__ import annotations

import numpy as np
from itertools import combinations, permutations
from typing import Iterator, List, Tuple, Optional, Union, Sequence
from scipy.optimize import linear_sum_assignment, quadratic_assignment


# Supported transition-alignment backends for ``align_channels_by_transition``.
TRANSITION_PERM_METHODS = ("brute", "hungarian", "qap", "spectral")

# Approximate backends (qap / hungarian / spectral) run the support-size
# ladder only up to this many moved labels, then fall back.  Brute always
# climbs to support K (exact).  Support 4 ⇒ C(K,4)·(4!-1) candidates
# before FAQ — still tiny vs K! for K ≥ 7.
APPROX_LADDER_MAX_SUPPORT = 4


# ---------------------------------------------------------------------------
# Cost helpers
# ---------------------------------------------------------------------------

def _transition_cost(T_ref: np.ndarray, T_cand: np.ndarray, perm: np.ndarray) -> float:
    """
    Frobenius cost of a **joint** row/column relabelling.

    ``perm`` is a length-K integer vector (0-based).  Example for K=5::

        perm = [2, 4, 1, 3, 0]   # 0-based form of 1-based [3, 5, 2, 4, 1]

    means aligned state ``i`` reads candidate state ``perm[i]``, and is
    applied to **both axes at once**::

        T_aligned[i, j] = T_cand[perm[i], perm[j]]

    Cost is ``||T_ref - T_aligned||_F``.
    """
    return float(np.linalg.norm(T_ref - T_cand[np.ix_(perm, perm)], "fro"))


def _transition_fro_scale(T_ref: np.ndarray, T_cand: np.ndarray) -> float:
    """Adaptive magnitude of two transition matrices (for early-accept tol)."""
    return 0.5 * (
        float(np.linalg.norm(T_ref, "fro"))
        + float(np.linalg.norm(T_cand, "fro"))
    )


def _transition_accept_tol(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    rel_tol: float,
) -> float:
    """
    Adaptive cost threshold for accepting a cheap perm proposal.

    Scales with ``||T_ref||_F`` / ``||T_cand||_F``, so the bar shrinks as
    the two matrices agree (late ALS/BCD iterations).
    """
    return max(float(rel_tol) * _transition_fro_scale(T_ref, T_cand), 1e-15)


def _swap_perm(base: np.ndarray, i: int, j: int) -> np.ndarray:
    """Copy of ``base`` with states ``i`` and ``j`` swapped."""
    perm = base.copy()
    perm[i], perm[j] = perm[j], perm[i]
    return perm


def _emission_cost(
    O_ref: np.ndarray,
    O_cand: np.ndarray,
    perm: np.ndarray,
) -> float:
    """||O_ref - O_cand[:, perm]||_F (state axis / columns only)."""
    return float(np.linalg.norm(O_ref - O_cand[:, perm], "fro"))


def _joint_emission_cost(
    O_refs: List[np.ndarray],
    O_cands: List[np.ndarray],
    perm: np.ndarray,
) -> float:
    """Sum of emission Frobenius errors over channels for one shared perm."""
    return float(sum(
        _emission_cost(O_refs[n], O_cands[n], perm)
        for n in range(len(O_refs))
    ))


def _iter_support_perms(K: int, support_size: int) -> Iterator[np.ndarray]:
    """
    Length-``K`` permutations that move exactly ``support_size`` labels.

    Support 0/1 yields only the identity.  Support ``s ≥ 2`` yields every
    non-identity permutation of every ``s``-subset (rest fixed): pairs,
    triples, quadruples, … .
    """
    identity = np.arange(K, dtype=int)
    if support_size <= 1:
        yield identity.copy()
        return
    for subset in combinations(range(K), support_size):
        for image in permutations(subset):
            if image == subset:
                continue
            # Exact support: every index in the subset must move.
            # (Avoid re-testing a transposition when climbing to triples+.)
            if any(src == dst for src, dst in zip(subset, image)):
                continue
            perm = identity.copy()
            for src, dst in zip(subset, image):
                perm[src] = dst
            yield perm


def find_best_permutation_transition_ladder(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    *,
    rel_tol: float = 1e-3,
    early_exit: bool = True,
    max_support: Optional[int] = None,
) -> Tuple[np.ndarray, float, bool]:
    """
    Support-size ladder for joint ``T`` alignment.

    Stages: identity (support 0) → pairs (2) → triples (3) → … →
    ``max_support`` (default: ``K``, i.e. exact enumeration ordered by
    how many labels move).

    When ``early_exit`` is True, return as soon as the best cost so far
    is ``≤ rel_tol · ½(‖T_ref‖_F + ‖T_cand‖_F)``.

    Returns
    -------
    perm : (K,) int
    cost : float
    accepted : bool
        True if early-exit fired (cost under tolerance).
    """
    T_ref = np.asarray(T_ref, dtype=float)
    T_cand = np.asarray(T_cand, dtype=float)
    K = int(T_ref.shape[0])
    if max_support is None:
        max_support = K
    max_support = int(max(0, min(max_support, K)))

    tol = _transition_accept_tol(T_ref, T_cand, rel_tol)
    best_perm = np.arange(K, dtype=int)
    best_cost = _transition_cost(T_ref, T_cand, best_perm)
    if early_exit and best_cost <= tol:
        return best_perm, best_cost, True

    # Support 2, 3, …, max_support (support 1 ≡ identity, already done).
    for support in range(2, max_support + 1):
        for perm in _iter_support_perms(K, support):
            cost = _transition_cost(T_ref, T_cand, perm)
            if cost < best_cost:
                best_cost = cost
                best_perm = perm
                if early_exit and best_cost <= tol:
                    return best_perm, best_cost, True

    accepted = bool(early_exit and best_cost <= tol)
    return best_perm, best_cost, accepted


def _ladder_then_fallback(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    fallback_perm_fn,
    *,
    rel_tol: float = 1e-3,
    early_exit: bool = True,
    max_support: Optional[int] = None,
) -> np.ndarray:
    """
    Shared front-end for approximate backends.

    Run the support ladder (capped); return immediately on early-accept.
    Otherwise call ``fallback_perm_fn(warm_perm=ladder_best)`` and keep
    the lower Frobenius cost.  FAQ uses ``warm_perm`` as an extra ``P0``;
    LAP / spectral may ignore it.

    For ``K <= 6`` the ladder is exact (cap raised to ``K``) so the
    fallback is only used when early_exit is False or the cap is tighter.
    """
    T_ref = np.asarray(T_ref, dtype=float)
    T_cand = np.asarray(T_cand, dtype=float)
    K = int(T_ref.shape[0])
    if max_support is None:
        # Small K: finish the ladder (exact, cheap).  Large K: pairs…
        # quadruples then FAQ / LAP / spectral.
        max_support = K if K <= 6 else APPROX_LADDER_MAX_SUPPORT

    perm, cost, accepted = find_best_permutation_transition_ladder(
        T_ref, T_cand,
        rel_tol=rel_tol,
        early_exit=early_exit,
        max_support=max_support,
    )
    if accepted or max_support >= K:
        return perm

    alt = np.asarray(fallback_perm_fn(warm_perm=perm), dtype=int)
    if alt.ndim == 2:
        # Hungarian returns a permutation matrix.
        alt = np.argmax(alt, axis=1)
    alt_cost = _transition_cost(T_ref, T_cand, alt)
    if alt_cost < cost:
        return alt
    return perm


# ---------------------------------------------------------------------------
# Brute-force search
# ---------------------------------------------------------------------------

def find_best_permutation_transition_brute(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    *,
    rel_tol: float = 1e-3,
    early_exit: bool = True,
) -> np.ndarray:
    """
    Exact joint ``T`` alignment via the support-size ladder through ``K``.

    Minimises ``||T_ref - T_cand[perm][:, perm]||_F`` (same ``perm`` on
    rows and columns).  Search order::

        identity → all swaps → all 3-point perms → … → all of S_K

    When ``early_exit`` is True (default), stop once the best cost is
    ``≤ rel_tol * ½(‖T_ref‖_F + ‖T_cand‖_F)``.  Late outer iterations
    usually accept identity or a single swap and skip ``K!``.

    Returns
    -------
    perm : (K,) int — aligned state ``j`` uses candidate state ``perm[j]``
    """
    perm, _, _ = find_best_permutation_transition_ladder(
        T_ref, T_cand,
        rel_tol=rel_tol,
        early_exit=early_exit,
        max_support=None,
    )
    return perm


def find_best_permutation_joint_emission_brute(
    O_refs: Union[List[np.ndarray], np.ndarray],
    O_cands: Union[List[np.ndarray], np.ndarray],
) -> np.ndarray:
    """
    One shared perm for all channels minimising sum of emission errors.
    Used when comparing a fit result to ground truth (error checking).
    """
    if isinstance(O_refs, np.ndarray):
        O_refs = [O_refs]
        O_cands = [O_cands]
    K = O_refs[0].shape[1]
    best_cost = np.inf
    best_perm = np.arange(K)
    for perm in permutations(range(K)):
        perm = np.array(perm)
        cost = _joint_emission_cost(O_refs, O_cands, perm)
        if cost < best_cost:
            best_cost = cost
            best_perm = perm
    return best_perm


# ---------------------------------------------------------------------------
# Hungarian-algorithm search (O(K^3))
# ---------------------------------------------------------------------------

def _hungarian_perm_core(T_ref: np.ndarray, T_cand: np.ndarray) -> np.ndarray:
    """Raw LAP heuristic → length-K perm (no ladder)."""
    K = T_ref.shape[0]
    cost = np.array([
        [np.linalg.norm(T_ref[:, i] - T_cand[:, j])
         + np.linalg.norm(T_ref[i, :] - T_cand[j, :])
         for j in range(K)]
        for i in range(K)
    ])
    _row_ind, col_ind = linear_sum_assignment(cost)
    return np.asarray(col_ind, dtype=int)


def find_best_permutation_hungarian(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    *,
    rel_tol: float = 1e-3,
    early_exit: bool = True,
    ladder_max_support: Optional[int] = None,
) -> np.ndarray:
    """
    LAP heuristic for joint ``T`` alignment (not exact QAP).

    Ladder first (identity → pairs → …); on early-accept return that
    perm as a matrix.  Otherwise run Hungarian and keep the lower cost.

    Returns
    -------
    Pi : (K, K) permutation matrix
    """
    perm = _ladder_then_fallback(
        T_ref, T_cand,
        lambda warm_perm=None: _hungarian_perm_core(T_ref, T_cand),
        rel_tol=rel_tol,
        early_exit=early_exit,
        max_support=ladder_max_support,
    )
    return perm_to_matrix(perm)


def _qap_perm_core(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    *,
    n_init: int = 16,
    rng: Optional[Union[int, np.random.Generator]] = None,
    warm_perm: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Raw multi-start FAQ (no ladder).

    ``warm_perm``, when given, is converted to a hard permutation matrix
    and used as an *extra* ``P0`` alongside barycenter + ``n_init-1``
    randomized starts (keeps multi-start diversity).
    """
    if rng is not None and not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)

    n_init = max(1, int(n_init))
    inits: list = []
    if warm_perm is not None:
        inits.append(perm_to_matrix(np.asarray(warm_perm, dtype=int)))
    inits.append("barycenter")
    inits.extend(["randomized"] * (n_init - 1))

    best_perm: Optional[np.ndarray] = None
    best_cost = np.inf
    for P0 in inits:
        options: dict = {"maximize": True, "P0": P0}
        if rng is not None:
            options["rng"] = rng
        res = quadratic_assignment(T_ref, T_cand, method="faq", options=options)
        perm = np.asarray(res.col_ind, dtype=int)
        cost = _transition_cost(T_ref, T_cand, perm)
        if cost < best_cost:
            best_cost = cost
            best_perm = perm
    assert best_perm is not None
    return best_perm


def find_best_permutation_transition_qap(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    *,
    n_init: int = 16,
    rng: Optional[Union[int, np.random.Generator]] = None,
    rel_tol: float = 1e-3,
    early_exit: bool = True,
    ladder_max_support: Optional[int] = None,
) -> np.ndarray:
    """
    Align ``T_cand`` to ``T_ref`` by Fast Approximate QAP (FAQ / Vogelstein).

    Tries the support-size ladder first (early-accept on identity / small
    support).  If that fails, runs multi-start FAQ **warm-started from the
    ladder's best perm** (plus barycenter and randomized ``P0``s) and keeps
    the better Frobenius cost.

    FAQ maximises ``trace(T_ref.T @ P @ T_cand @ P.T)`` (joint row/column
    perm).  ``n_init`` counts barycenter + randomized restarts; the ladder
    warm-start is one additional FAQ run when the fallback fires.
    """
    T_ref = np.asarray(T_ref, dtype=float)
    T_cand = np.asarray(T_cand, dtype=float)
    return _ladder_then_fallback(
        T_ref, T_cand,
        lambda warm_perm=None: _qap_perm_core(
            T_ref, T_cand, n_init=n_init, rng=rng, warm_perm=warm_perm,
        ),
        rel_tol=rel_tol,
        early_exit=early_exit,
        max_support=ladder_max_support,
    )


def _eigvecs_sorted_for_matching(T: np.ndarray) -> np.ndarray:
    """
    Right eigenvectors as columns, ordered by eigenvalue ``(Re, Im)``.

    Rounding absorbs tiny numerical noise so two similar matrices share the
    same eigenvalue sort order (including conjugate pairs).
    """
    w, V = np.linalg.eig(np.asarray(T, dtype=float))
    key_real = np.round(np.real(w), decimals=10)
    key_imag = np.round(np.imag(w), decimals=10)
    order = np.lexsort((key_imag, key_real))
    return V[:, order]


def _spectral_perm_core(T_ref: np.ndarray, T_cand: np.ndarray) -> np.ndarray:
    """Raw Umeyama-style spectral match → length-K perm (no ladder)."""
    V_ref = np.abs(_eigvecs_sorted_for_matching(T_ref))
    V_cand = np.abs(_eigvecs_sorted_for_matching(T_cand))
    K = T_ref.shape[0]

    cost = np.empty((K, K), dtype=float)
    for i in range(K):
        for j in range(K):
            cost[i, j] = float(np.linalg.norm(V_ref[i, :] - V_cand[j, :]))

    row_ind, col_ind = linear_sum_assignment(cost)
    perm = np.empty(K, dtype=int)
    perm[row_ind] = col_ind
    return perm


def find_best_permutation_transition_spectral(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    *,
    rel_tol: float = 1e-3,
    early_exit: bool = True,
    ladder_max_support: Optional[int] = None,
) -> np.ndarray:
    """
    Spectral matching on ``T`` for ``T_ref ≈ P T_cand P^T`` (Umeyama-style).

    Ladder first; if not early-accepted, eigendecompose both matrices
    (``O(K^3)``), sort eigenvectors by eigenvalue, take ``|V|``, Hungarian
    on rows.  Keep the lower Frobenius cost.

    Returns
    -------
    perm : (K,) int — aligned state ``j`` uses candidate state ``perm[j]``
    """
    T_ref = np.asarray(T_ref, dtype=float)
    T_cand = np.asarray(T_cand, dtype=float)
    return _ladder_then_fallback(
        T_ref, T_cand,
        lambda warm_perm=None: _spectral_perm_core(T_ref, T_cand),
        rel_tol=rel_tol,
        early_exit=early_exit,
        max_support=ladder_max_support,
    )


def transition_orbit_distance(
    T_a: np.ndarray,
    T_b: np.ndarray,
    method: str = "brute",
) -> float:
    """
    Distance between two transition matrices up to joint relabelling:

    .. math::

        d(T_a, T_b)
        =
        \\min_P
        \\| T_a - P T_b P^{\\mathsf T} \\|_F

    where ``P`` runs over permutation matrices (same perm on rows and
    columns).  This is the metric on the **orbit space** of labellings —
    the only geometry that makes sense for comparing per-channel ``T``
    probes when emissions differ across channels.

    All backends share the support-size ladder fast path (see module docs).
    """
    T_a = np.asarray(T_a, dtype=float)
    T_b = np.asarray(T_b, dtype=float)
    if method == "brute":
        perm = find_best_permutation_transition_brute(T_a, T_b)
    elif method == "qap":
        perm = find_best_permutation_transition_qap(T_a, T_b)
    elif method == "spectral":
        perm = find_best_permutation_transition_spectral(T_a, T_b)
    elif method == "hungarian":
        Pi = find_best_permutation_hungarian(T_a, T_b)
        perm = np.argmax(Pi, axis=1)
    else:
        raise ValueError(
            f"method must be one of {TRANSITION_PERM_METHODS}, got {method!r}"
        )
    return _transition_cost(T_a, T_b, perm)


def pick_medoid_transition_index(
    Ts: Sequence[np.ndarray],
    method: str = "brute",
) -> int:
    """
    Medoid index among transition matrices in orbit distance.

    .. math::

        r^\\star
        =
        \\arg\\min_r
        \\sum_{n \\neq r}
        d(T^{(r)}, T^{(n)})

    where ``d`` is :func:`transition_orbit_distance`.  Choosing the medoid
    as the alignment reference avoids a single bad channel 0 poisoning
    every other channel's labelling.
    """
    Ts = list(Ts)
    N = len(Ts)
    if N <= 1:
        return 0
    best_r = 0
    best_sum = np.inf
    for r in range(N):
        total = 0.0
        for n in range(N):
            if n == r:
                continue
            total += transition_orbit_distance(Ts[r], Ts[n], method=method)
        if total < best_sum:
            best_sum = total
            best_r = r
    return int(best_r)


def transition_alignment_Pi(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    method: str = "brute",
) -> np.ndarray:
    """
    Permutation matrix aligning ``T_cand`` onto ``T_ref`` labelling.

    Always matches on ``T`` (never ``pi``).  Apply as ``Pi @ T @ Pi.T`` so
    the same state relabelling hits rows and columns together.
    """
    if method == "brute":
        return perm_to_matrix(find_best_permutation_transition_brute(T_ref, T_cand))
    if method == "hungarian":
        return find_best_permutation_hungarian(T_ref, T_cand)
    if method == "qap":
        return perm_to_matrix(find_best_permutation_transition_qap(T_ref, T_cand))
    if method == "spectral":
        return perm_to_matrix(find_best_permutation_transition_spectral(T_ref, T_cand))
    raise ValueError(
        f"method must be one of {TRANSITION_PERM_METHODS}, got {method!r}"
    )


# ---------------------------------------------------------------------------
# Apply permutation
# ---------------------------------------------------------------------------

def perm_to_matrix(perm: np.ndarray) -> np.ndarray:
    """
    Convert perm vector to permutation matrix ``P`` with ``P[i, perm[i]] = 1``.

    Then ``(P T P.T)[i, j] = T[perm[i], perm[j]]`` — one joint row/column
    relabelling.
    """
    return np.eye(len(perm), dtype=float)[perm]


def is_identity_perm(Pi: np.ndarray, *, atol: float = 1e-12) -> bool:
    """True when ``Pi`` is (numerically) the ``K×K`` identity."""
    K = int(Pi.shape[0])
    return Pi.shape == (K, K) and bool(np.allclose(Pi, np.eye(K), atol=atol))


def apply_perm_to_params(
    perm: np.ndarray,
    T: np.ndarray,
    O_list: List[np.ndarray],
    pi: np.ndarray,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """
    Relabel hidden states with one shared ``perm``.

    ``T`` gets the joint row+column map ``T[perm][:, perm]``;
    ``O`` columns and ``pi`` entries follow the same state order only.
    """
    T_new = T[np.ix_(perm, perm)]
    O_new = [O[:, perm] for O in O_list]
    pi_new = pi[perm]
    return T_new, O_new, pi_new


def apply_permutation(
    Pi: np.ndarray,
    T: np.ndarray,
    factor_matrices: list,
) -> Tuple[np.ndarray, list]:
    """
    Apply permutation matrix ``Pi`` jointly to rows and columns of ``T``.

    ``T_new = Pi @ T @ Pi.T``  (same state swap on both axes at once).
    Factor matrices (emissions) are column-permuted: ``F_new = F @ Pi.T``.
    """
    T_perm = Pi @ T @ Pi.T
    factors_perm = [F @ Pi.T for F in factor_matrices]
    return T_perm, factors_perm


# ---------------------------------------------------------------------------
# Internal / cross-channel alignment (transition-based, CoupledCPD)
# ---------------------------------------------------------------------------

def align_channels_by_transition(
    Ts: list,
    factor_groups: list,
    method: str = "brute",
    reference_channel: Optional[Union[int, str]] = None,
    channel_weights: Optional[list] = None,
) -> Tuple[list, list]:
    """
    Align each channel to a reference via **transition-matrix** matching.

    Matching is always on ``T`` (never emissions).  Each channel may get its
    own ``perm``, applied jointly to that channel's ``T`` rows and columns
    (``P T P^T``).  Factor matrices are column-permuted to match.

    ``method`` ∈ ``TRANSITION_PERM_METHODS``:
    ``brute``, ``hungarian``, ``qap``, ``spectral``.

    ``reference_channel`` may be an integer index, ``None`` (same as ``0``),
    or ``\"medoid\"`` to pick the orbit-distance medoid among ``Ts``
    (robust when channel 0 is an outlier).

    If ``channel_weights`` is supplied (one length-K vector per channel, e.g.
    ALS ``λ``), entries are permuted in place with the same ``Pi``.
    """
    N = len(Ts)
    if reference_channel is None or reference_channel == "first":
        reference_channel = 0
    elif reference_channel == "medoid":
        reference_channel = pick_medoid_transition_index(Ts, method=method)
    else:
        reference_channel = int(reference_channel)

    T_ref = Ts[reference_channel]
    Ts_aligned = list(Ts)
    factors_aligned = list(factor_groups)

    for n in range(N):
        if n == reference_channel:
            continue
        Pi = transition_alignment_Pi(T_ref, Ts[n], method=method)

        Ts_aligned[n], factors_aligned[n] = apply_permutation(
            Pi, Ts[n], factor_groups[n]
        )
        if channel_weights is not None:
            channel_weights[n] = Pi @ channel_weights[n]

    return Ts_aligned, factors_aligned


def _pi_cost(pi_ref: np.ndarray, pi_cand: np.ndarray, perm: np.ndarray) -> float:
    """||pi_ref - pi_cand[perm]||_2."""
    return float(np.linalg.norm(pi_ref - pi_cand[perm]))


def find_best_permutation_pi_brute(
    pi_ref: np.ndarray,
    pi_cand: np.ndarray,
) -> np.ndarray:
    """
    Deprecated: do not use for channel alignment — match on ``T`` instead.

    Kept only for niche diagnostics of stationary distributions.
    """
    K = pi_ref.shape[0]
    best_cost = np.inf
    best_perm = np.arange(K)
    for perm in permutations(range(K)):
        perm = np.array(perm)
        cost = _pi_cost(pi_ref, pi_cand, perm)
        if cost < best_cost:
            best_cost = cost
            best_perm = perm
    return best_perm


def find_best_permutation_pi_hungarian(
    pi_ref: np.ndarray,
    pi_cand: np.ndarray,
) -> np.ndarray:
    """
    Deprecated: do not use for channel alignment — match on ``T`` instead.
    """
    K = pi_ref.shape[0]
    cost = np.array([
        [abs(pi_ref[i] - pi_cand[j]) for j in range(K)]
        for i in range(K)
    ])
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = np.zeros(K, dtype=int)
    perm[row_ind] = col_ind
    return perm


def align_channels_by_pi(
    pis: list,
    factor_groups: list,
    method: str = "brute",
    reference_channel: Optional[int] = None,
) -> Tuple[list, list]:
    """
    Deprecated.  Cross-channel alignment must use ``align_channels_by_transition``
    on ``T`` (joint row/column perm).  Raising so callers cannot silently
    fall back to ``pi``.
    """
    raise RuntimeError(
        "pi-based channel alignment is disabled.  Pass per-channel transition "
        "matrices to align_channels_by_transition(...): a single perm is "
        "applied jointly to rows and columns of T (T[i,j] <- T[perm[i], perm[j]])."
    )


# Backward-compatible alias
def reconcile_uncoupled_channels(
    Ts: List[np.ndarray],
    Os: List[np.ndarray],
    method: str = "brute",
    reference_channel: int = 0,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """
    Post-fit uncoupled CPD: align per-channel T estimates, apply to O, average T.

    Uses transition matching only (not emissions).  Returns
    ``T_final = mean(Ts_aligned)`` after per-channel T alignment.
    """
    from hmm_lib.utils.math import proj_col_stochastic
    from hmm_lib.core.hmm import _stationary

    factor_groups = [[Os[n]] for n in range(len(Os))]
    Ts_aligned, factors_aligned = align_channels_by_transition(
        Ts, factor_groups, method=method, reference_channel=reference_channel,
    )
    Os_aligned = [factors_aligned[n][0] for n in range(len(Os))]
    T_final = proj_col_stochastic(np.mean(Ts_aligned, axis=0))
    pi_final = _stationary(T_final)
    return T_final, Os_aligned, pi_final


# ---------------------------------------------------------------------------
# Hard-coupled cross-channel alignment (C_hat-based, no per-channel T)
# ---------------------------------------------------------------------------

def align_channels_by_C(
    O: List[np.ndarray],
    P3: List[np.ndarray],
    T: np.ndarray,
    pi: np.ndarray,
    method: str = "hungarian",
    reference_channel: int = 0,
) -> List[np.ndarray]:
    """
    Align all channels' O matrices to a reference channel using mode-3 ALS
    targets C_hat^(n) = als_update(P3^(n), A^(n), O^(n)) ≈ O^(n) T.

    This solves the cross-channel permutation problem for hard-coupled solvers
    where there is only one shared T (so per-channel T alignment is impossible).

    Rationale
    ---------
    C_hat^(n) ≈ O^(n) T: its column k encodes "emission distribution one step
    ahead of state k".  If two channels have columns k and j swapped, their
    C_hat columns are also swapped — independently of T's diagonal structure.
    Aligning all C_hat^(n) to C_hat^(0) keeps all channels' O consistent with
    the same state labelling.

    Parameters
    ----------
    O    : list of N (D, K) emission matrices (current iterate)
    P3   : list of N (D, D²) mode-3 unfoldings of the JPTs
    T    : (K, K) shared transition matrix (used to compute A only)
    pi   : (K,) stationary distribution
    method : 'hungarian' or 'brute'
    reference_channel : channel 0's labelling is the reference

    Returns
    -------
    O_aligned : list of N (D, K) emission matrices with consistent labelling
    """
    from hmm_lib.utils.cpd.ops import als_update

    N = len(O)
    K = O[0].shape[1]

    # Compute normalised C_hat per channel
    C_hats = []
    for n in range(N):
        Tpi = T @ pi
        A_n = O[n] @ np.diag(pi) @ T.T @ np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
        C_hat = als_update(P3[n], A_n, O[n])          # (D, K) ≈ O^(n) T
        norms = np.linalg.norm(C_hat, axis=0)
        norms = np.where(norms > 1e-15, norms, 1.0)
        C_hats.append(C_hat / norms)

    C_ref = C_hats[reference_channel]
    O_aligned = list(O)

    for n in range(N):
        if n == reference_channel:
            continue
        cost = np.array([
            [np.linalg.norm(C_ref[:, i] - C_hats[n][:, j])
             for j in range(K)]
            for i in range(K)
        ])
        if method == "brute":
            best_cost, best_perm = np.inf, np.arange(K)
            for perm in permutations(range(K)):
                p = np.array(perm)
                c = float(sum(cost[i, p[i]] for i in range(K)))
                if c < best_cost:
                    best_cost, best_perm = c, p
            Pi = perm_to_matrix(best_perm)
        else:
            row_ind, col_ind = linear_sum_assignment(cost)
            Pi = np.zeros((K, K))
            Pi[row_ind, col_ind] = 1.0
        O_aligned[n] = O[n] @ Pi.T

    return O_aligned


def align_T_to_O_consensus(
    T: np.ndarray,
    O: List[np.ndarray],
    pi: np.ndarray,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """
    After fitting, find the majority-vote permutation that makes T's column
    labelling consistent with the O matrices' column ordering.

    Strategy: for each channel n, compute normalised C_hat^(n) = O^(n) T,
    then find which permutation of T's columns best maps C_hat^(0) to
    C_hat^(n).  Take a majority vote across N-1 channel pairs to get a
    robust global permutation, then apply it to T (both axes) and all O.

    Note: this resolves the *internal* global ambiguity (T consistent with O)
    but cannot resolve the ambiguity relative to an external ground truth.

    Returns (T_aligned, O_aligned_list, pi_aligned).
    """
    from hmm_lib.core.hmm import _stationary as _stat

    N = len(O)
    K = T.shape[0]

    C_hats = []
    for n in range(N):
        C = O[n] @ T
        norms = np.linalg.norm(C, axis=0, keepdims=True)
        norms = np.where(norms > 1e-15, norms, 1.0)
        C_hats.append(C / norms)

    # Majority vote: compare every channel to channel 0
    votes = np.zeros((K, K))
    for n in range(1, N):
        cost = np.array([
            [np.linalg.norm(C_hats[0][:, i] - C_hats[n][:, j])
             for j in range(K)]
            for i in range(K)
        ])
        row_ind, col_ind = linear_sum_assignment(cost)
        for r_i, c_i in zip(row_ind, col_ind):
            votes[r_i, c_i] += 1

    row_ind, col_ind = linear_sum_assignment(-votes)
    Pi = np.zeros((K, K))
    Pi[row_ind, col_ind] = 1.0

    T_aligned = Pi @ T @ Pi.T
    T_aligned = np.maximum(T_aligned, 0)
    col_sums = T_aligned.sum(axis=0, keepdims=True)
    T_aligned /= np.where(col_sums > 1e-15, col_sums, 1.0)

    O_aligned = [O[n] @ Pi.T for n in range(N)]
    pi_aligned = _stat(T_aligned)

    return T_aligned, O_aligned, pi_aligned


# Backward-compatible alias
# ---------------------------------------------------------------------------
# Ground-truth comparison (emission-based, one shared perm)
# ---------------------------------------------------------------------------

def find_canonical_permutation_across_channels(
    O_list: List[np.ndarray],
    reference_channel: int = 0,
) -> np.ndarray:
    """
    Pick one global state relabeling without ground truth.

    Minimises sum_n ||O_ref - O_list[n][:, perm]||_F with O_ref = O_list[ref].
    Use this when state labels are arbitrary (real data, no reference HMM).
    """
    O_ref = O_list[reference_channel]
    return find_best_permutation_joint_emission_brute(
        [O_ref] * len(O_list),
        O_list,
    )


def align_fit_result(
    result,
    reference=None,
    method: str = "brute",
    *,
    O_reference: Optional[List[np.ndarray]] = None,
):
    """
    Apply one shared state permutation for evaluation / plotting.

    With ground truth: pass ``reference`` (HMM) or ``O_reference`` and minimise
    sum_n ||O_ref[n] - O_hat[n][:, perm]||_F.

    Without ground truth: pass only ``result`` and set ``reference=None`` to
    canonicalize across channels via find_canonical_permutation_across_channels.

    T is permuted on both axes; O columns and pi on the state axis only.
    """
    from hmm_lib.utils.metrics import FitResult

    O_cand = result.O

    if O_reference is not None:
        O_ref = O_reference
    elif reference is not None:
        O_ref = reference.O if hasattr(reference, "O") else [reference]
    else:
        perm = find_canonical_permutation_across_channels(O_cand)
        T_aligned, O_aligned, pi_aligned = apply_perm_to_params(
            perm, result.T, result.O, result.pi
        )
        return FitResult(
            T=T_aligned,
            O=O_aligned,
            pi=pi_aligned,
            loss_history=result.loss_history,
            jpt_recon_history=result.jpt_recon_history,
            jpt_recon_history_cpd=result.jpt_recon_history_cpd,
            T_delta_history=result.T_delta_history,
            O_delta_history=result.O_delta_history,
            n_iter=result.n_iter,
            converged=result.converged,
            elapsed_s=result.elapsed_s,
        )

    if method == "brute":
        perm = find_best_permutation_joint_emission_brute(O_ref, O_cand)
    else:
        K = O_ref[0].shape[1]
        cost = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                cost[i, j] = float(sum(
                    np.linalg.norm(O_ref[n][:, i] - O_cand[n][:, j])
                    for n in range(len(O_ref))
                ))
        _, col_ind = linear_sum_assignment(cost)
        perm = col_ind

    T_aligned, O_aligned, pi_aligned = apply_perm_to_params(
        perm, result.T, result.O, result.pi
    )
    return FitResult(
        T=T_aligned,
        O=O_aligned,
        pi=pi_aligned,
        loss_history=result.loss_history,
        jpt_recon_history=result.jpt_recon_history,
        jpt_recon_history_cpd=result.jpt_recon_history_cpd,
        T_delta_history=result.T_delta_history,
        O_delta_history=result.O_delta_history,
        n_iter=result.n_iter,
        converged=result.converged,
        elapsed_s=result.elapsed_s,
    )


def find_perm_O_to_T(O, T, pi, method="emission"):
    """
    Deprecated: use align_channels_by_C for hard-coupled solvers or
    align_fit_result for ground-truth comparison.  Kept for compatibility.
    """
    K = T.shape[0]
    C_O = O @ T
    C_T = T
    norms = np.linalg.norm(C_O, axis=0)
    norms = np.where(norms > 1e-15, norms, 1.0)
    C_O_norm = C_O / norms
    cost = np.array([
        [np.linalg.norm(C_O_norm[:, i] - C_O_norm[:, j])
         for j in range(K)]
        for i in range(K)
    ])
    row_ind, col_ind = linear_sum_assignment(cost)
    Pi = np.zeros((K, K))
    Pi[row_ind, col_ind] = 1.0
    return Pi


def align_O_to_T(O_list, T, pi, method="T_column"):
    """
    Deprecated: use align_channels_by_C which uses mode-3 ALS targets
    and requires access to P3.  Kept for compatibility — falls back to
    align_T_to_O_consensus without P3.
    """
    T_new, O_new, pi_new = align_T_to_O_consensus(T, O_list, pi)
    return O_new