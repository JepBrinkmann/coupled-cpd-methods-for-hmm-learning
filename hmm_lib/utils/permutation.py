"""
hmm_lib.utils.permutation
-------------------------
Utilities for resolving permutation ambiguity in CPD factor matrices.

CPD is unique only up to permutation of rank-1 components.  Which signal
to use depends on context:

* **Internal / cross-channel reconciliation** — use transition matrices T
  (per-channel permutations allowed).  Emissions are unreliable here because
  channels may carry independent random state permutations in the generative model.

* **Hard-coupled cross-channel sync (StructuredHardCoupled)** — recover
  per-channel T^(n) ≈ pinv(O^(n)) C_hat^(n) after the O block, then match
  channels via transition matrices (``align_signal='T'``) or their
  stationary distributions (``align_signal='pi'``) before the shared T update.
  C_hat-based post-T sync is disabled for this solver (near-diagonal T).

* **Hard-coupled cross-channel sync (legacy HardCoupled)** — use mode-3 ALS
  targets C_hat^(n) ≈ O^(n) T when per-channel T estimates are unavailable.

* **Ground-truth comparison / error checking** — use joint emission matching
  to find one shared permutation applied to T, all O[n], and pi.
  T is permuted on both axes; O and pi only on the state axis (columns).
"""

from __future__ import annotations

import numpy as np
from itertools import permutations
from typing import List, Tuple, Optional, Union
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Cost helpers
# ---------------------------------------------------------------------------

def _transition_cost(T_ref: np.ndarray, T_cand: np.ndarray, perm: np.ndarray) -> float:
    """||T_ref - T_cand[perm, perm]||_F (both axes permuted)."""
    return float(np.linalg.norm(T_ref - T_cand[np.ix_(perm, perm)], "fro"))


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


# ---------------------------------------------------------------------------
# Brute-force search
# ---------------------------------------------------------------------------

def find_best_permutation_transition_brute(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
) -> np.ndarray:
    """
    Find perm minimising ||T_ref - T_cand[perm, perm]||_F  (exact K! search).

    Returns
    -------
    perm : (K,) int — aligned state j uses candidate state perm[j]
    """
    K = T_ref.shape[0]
    best_cost = np.inf
    best_perm = np.arange(K)
    for perm in permutations(range(K)):
        perm = np.array(perm)
        cost = _transition_cost(T_ref, T_cand, perm)
        if cost < best_cost:
            best_cost = cost
            best_perm = perm
    return best_perm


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


# Backward-compatible aliases
find_best_permutation_brute = find_best_permutation_transition_brute


# ---------------------------------------------------------------------------
# Hungarian-algorithm search (O(K^3))
# ---------------------------------------------------------------------------

def find_best_permutation_hungarian(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
) -> np.ndarray:
    """
    Find Pi (permutation matrix) minimising ||T_ref - Pi T_cand Pi^T||_F
    via Hungarian algorithm on column distances.  O(K^3).

    Returns
    -------
    Pi : (K, K) permutation matrix  (use perm_to_matrix / argmax to get vector)
    """
    K = T_ref.shape[0]
    cost = np.array([
        [np.linalg.norm(T_ref[:, i] - T_cand[:, j])
         + np.linalg.norm(T_ref[i, :] - T_cand[j, :])
         for j in range(K)]
        for i in range(K)
    ])
    row_ind, col_ind = linear_sum_assignment(cost)
    Pi = np.zeros((K, K))
    Pi[row_ind, col_ind] = 1.0
    return Pi


# ---------------------------------------------------------------------------
# Apply permutation
# ---------------------------------------------------------------------------

def perm_to_matrix(perm: np.ndarray) -> np.ndarray:
    """Convert perm vector (aligned j <- cand perm[j]) to permutation matrix."""
    return np.eye(len(perm), dtype=float)[perm]


def apply_perm_to_params(
    perm: np.ndarray,
    T: np.ndarray,
    O_list: List[np.ndarray],
    pi: np.ndarray,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """
    Relabel hidden states with perm.
    T is permuted on both axes; O columns and pi entries on the state axis.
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
    Apply permutation matrix Pi to T and column-stochastic factor matrices.
    T_new = Pi T Pi^T,  F_new = F Pi^T
    """
    T_perm = Pi @ T @ Pi.T
    factors_perm = [F @ Pi.T for F in factor_matrices]
    return T_perm, factors_perm


def apply_permutation_to_O(O: np.ndarray, Pi: np.ndarray) -> np.ndarray:
    """Reorder columns of O: O_new = O @ Pi^T."""
    return O @ Pi.T


# ---------------------------------------------------------------------------
# Internal / cross-channel alignment (transition-based, CoupledCPD)
# ---------------------------------------------------------------------------

def align_channels_by_transition(
    Ts: list,
    factor_groups: list,
    method: str = "brute",
    reference_channel: Optional[int] = None,
) -> Tuple[list, list]:
    """
    Align each channel to a reference via transition-matrix matching.

    Each channel may receive a **different** permutation.  Factor matrices
    (emissions A/B/C or O) are permuted on the state column axis accordingly.

    Parameters
    ----------
    Ts : list of N (K, K) transition matrix estimates
    factor_groups : list of N factor lists ([O] or [A, B, C])
    method : 'brute' (default) or 'hungarian'
    """
    N = len(Ts)
    if reference_channel is None:
        reference_channel = 0
    T_ref = Ts[reference_channel]
    Ts_aligned = list(Ts)
    factors_aligned = list(factor_groups)

    for n in range(N):
        if n == reference_channel:
            continue
        if method == "brute":
            perm = find_best_permutation_transition_brute(T_ref, Ts[n])
            Pi = perm_to_matrix(perm)
        else:
            Pi = find_best_permutation_hungarian(T_ref, Ts[n])

        Ts_aligned[n], factors_aligned[n] = apply_permutation(
            Pi, Ts[n], factor_groups[n]
        )

    return Ts_aligned, factors_aligned


def _pi_cost(pi_ref: np.ndarray, pi_cand: np.ndarray, perm: np.ndarray) -> float:
    """||pi_ref - pi_cand[perm]||_2."""
    return float(np.linalg.norm(pi_ref - pi_cand[perm]))


def find_best_permutation_pi_brute(
    pi_ref: np.ndarray,
    pi_cand: np.ndarray,
) -> np.ndarray:
    """Find perm minimising ||pi_ref - pi_cand[perm]||_2 (exact K! search)."""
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
    """Hungarian match on entry-wise pi distances.  O(K^3)."""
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
    Align each channel to a reference via stationary-distribution matching.

    Each channel may receive a **different** permutation.  Factor matrices
    are permuted on the state column axis accordingly.
    """
    N = len(pis)
    if reference_channel is None:
        reference_channel = 0
    pi_ref = pis[reference_channel]
    pis_aligned = list(pis)
    factors_aligned = list(factor_groups)

    for n in range(N):
        if n == reference_channel:
            continue
        if method == "brute":
            perm = find_best_permutation_pi_brute(pi_ref, pis[n])
            Pi = perm_to_matrix(perm)
        else:
            perm = find_best_permutation_pi_hungarian(pi_ref, pis[n])
            Pi = perm_to_matrix(perm)

        pis_aligned[n] = pis[n][perm]
        _, factors_aligned[n] = apply_permutation(
            Pi, np.eye(len(perm)), factor_groups[n]
        )

    return pis_aligned, factors_aligned


# Backward-compatible alias
align_all_channels = align_channels_by_transition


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
    from hmm_lib.utils.linalg import proj_col_stochastic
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
    from hmm_lib.utils.linalg import als_update, build_A_from_OTpi

    N = len(O)
    K = O[0].shape[1]

    # Compute normalised C_hat per channel
    C_hats = []
    for n in range(N):
        A_n = build_A_from_OTpi(O[n], T, pi)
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
align_T_to_O0 = align_T_to_O_consensus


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
        T_delta_history=result.T_delta_history,
        O_delta_history=result.O_delta_history,
        n_iter=result.n_iter,
        converged=result.converged,
        elapsed_s=result.elapsed_s,
    )


def align_fit_result_to_ground_truth(result, reference, method: str = "brute"):
    """Alias: one shared emission-based perm vs ground-truth HMM (error checking only)."""
    return align_fit_result(result, reference=reference, method=method)


# ---------------------------------------------------------------------------
# Legacy aliases (kept for backward compatibility)
# ---------------------------------------------------------------------------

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