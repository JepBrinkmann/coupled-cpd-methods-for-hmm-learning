"""
hmm_lib.utils.permutation
-------------------------
Utilities for resolving permutation ambiguity in CPD factor matrices.

CPD is unique only up to permutation of rank-1 components.  Which signal
to use depends on context:

* **Internal / cross-channel reconciliation** — use transition matrices T
  (per-channel permutations allowed).  Emissions are unreliable here because
  channels may carry independent random state permutations in the generative model.

* **Ground-truth comparison / error checking** — use joint emission matching
  to find one shared permutation applied to T, all O[n], and pi.
  T is permuted on both axes; O and pi only on the state axis (columns).
"""

from __future__ import annotations

import numpy as np
from itertools import permutations
from typing import List, Tuple, Optional, Union


# ---------------------------------------------------------------------------
# Cost and search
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


def find_best_permutation_transition_brute(
    T_ref: np.ndarray,
    T_cand: np.ndarray,
) -> np.ndarray:
    """
    Find perm minimising ||T_ref - T_cand[perm, perm]||_F (exact K! search).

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


# Backward-compatible alias
find_best_permutation_brute = find_best_permutation_transition_brute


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


# ---------------------------------------------------------------------------
# Internal / cross-channel alignment (transition-based)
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
            from scipy.optimize import linear_sum_assignment
            K = T_ref.shape[0]
            cost = np.zeros((K, K))
            for i in range(K):
                for j in range(K):
                    cost[i, j] = (
                        np.linalg.norm(T_ref[:, i] - Ts[n][:, j])
                        + np.linalg.norm(T_ref[i, :] - Ts[n][j, :])
                    )
            _, col_ind = linear_sum_assignment(cost)
            Pi = np.zeros((K, K))
            Pi[np.arange(K), col_ind] = 1.0

        Ts_aligned[n], factors_aligned[n] = apply_permutation(
            Pi, Ts[n], factor_groups[n]
        )

    return Ts_aligned, factors_aligned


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
    canonicalize across channels via ``find_canonical_permutation_across_channels``.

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
        from scipy.optimize import linear_sum_assignment
        O_ref_avg = np.mean(O_ref, axis=0)
        O_cand_avg = np.mean(O_cand, axis=0)
        K = O_ref_avg.shape[1]
        cost = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                cost[i, j] = np.linalg.norm(O_ref_avg[:, i] - O_cand_avg[:, j])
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
