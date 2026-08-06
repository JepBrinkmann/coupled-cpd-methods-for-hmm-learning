"""
hmm_lib.utils.metrics
---------------------
Error metrics, statistical characterisation of HMMs and JPTs,
and theoretical lower bounds on JPT estimation error.
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class FitResult:
    """
    Container for the output of any HMM solver.

    Attributes
    ----------
    T   : (K, K)  estimated transition matrix
    O   : list of N (D, K) estimated emission matrices
    pi  : (K,)   estimated initial distribution
    loss_history : optional JPT reconstruction loss per iteration (legacy)
    jpt_recon_history : per-iteration fitted JPTs via ``reconstruct_jpt_from_OTpi``
    jpt_recon_history_cpd : legacy alias; identical to ``jpt_recon_history``
    T_delta_history : ||T - T_prev||_F per outer iteration (HMM parameter convergence)
    O_delta_history : sum_n ||O[n] - O_prev[n]||_F per iteration (stored, not plotted)
    perm_count_history : per-iteration count of channels with non-identity alignment
    sync_apply_history : per-iteration bool for sync_cpd (pairwise sync active)
    n_iter       : number of iterations run
    converged    : whether early stopping was triggered
    elapsed_s    : wall-clock time in seconds
    """
    T:            np.ndarray
    O:            List[np.ndarray]
    pi:           np.ndarray
    loss_history: Optional[List[float]] = None
    jpt_recon_history: Optional[List[List[np.ndarray]]] = None
    jpt_recon_history_cpd: Optional[List[List[np.ndarray]]] = None
    T_delta_history: Optional[List[float]] = None
    O_delta_history: Optional[List[float]] = None
    perm_count_history: Optional[List[int]] = None
    sync_apply_history: Optional[List[bool]] = None
    n_iter:       int = 0
    converged:    bool = False
    elapsed_s:    float = 0.0

    def to_hmm(self):
        """Wrap result in an HMM object."""
        from hmm_lib.core.hmm import HMM
        return HMM.from_matrices(self.T, self.O, self.pi)


# ---------------------------------------------------------------------------
# Frobenius norm errors (paper notation)
# ---------------------------------------------------------------------------

def frob_rel(A: np.ndarray, B: np.ndarray) -> float:
    """
    Normalised Frobenius norm difference:
        ||A - B||_F / ||A||_F
    """
    denom = np.linalg.norm(A.ravel())
    if denom < 1e-15:
        return float(np.linalg.norm((A - B).ravel()))
    return float(np.linalg.norm((A - B).ravel()) / denom)


def hmm_error(
    true_hmm,
    result,
    include_pi: bool = False,
) -> Dict[str, float]:
    """
    Compute HMM parameter estimation errors as per Equation (1) of the paper.

        C(T, T_hat)         = ||T - T_hat||_F / ||T||_F
        C(O, O_hat)         = (1/N) sum_n ||O_n - O_hat_n||_F / ||O_n||_F
        C(T, T_hat, O, O_hat) = C(T, T_hat) + C(O, O_hat)

    Does **not** align state labels.  Call ``align_fit_result`` first when
    comparing to a ground-truth HMM.

    Parameters
    ----------
    true_hmm : HMM
    result   : FitResult or HMM

    Returns
    -------
    dict with keys: 'T', 'O', 'total', and optionally 'pi'
    """
    if hasattr(result, 'T'):
        T_hat = result.T
        O_hat = result.O
        pi_hat = result.pi
    else:
        raise TypeError("result must have .T, .O, .pi attributes")

    err_T = frob_rel(true_hmm.T, T_hat)
    err_O = float(np.mean([
        frob_rel(true_hmm.O[n], O_hat[n])
        for n in range(true_hmm.N)
    ]))

    out = {
        'T': err_T,
        'O': err_O,
        'total': err_T + err_O,
    }

    if include_pi:
        out['pi'] = frob_rel(true_hmm.pi, pi_hat)

    return out


def jpt_error(
    P_true: np.ndarray,
    P_est: np.ndarray,
    relative: bool = True,
) -> float:
    """
    Frobenius norm error between two JPTs.

    Parameters
    ----------
    P_true   : (D, D, D) true JPT
    P_est    : (D, D, D) estimated JPT
    relative : if True, normalise by ||P_true||_F
    """
    if relative:
        return frob_rel(P_true, P_est)
    return float(np.linalg.norm((P_true - P_est).ravel()))


# ---------------------------------------------------------------------------
# Spectral properties of the transition matrix
# ---------------------------------------------------------------------------

def spectral_gap(T: np.ndarray) -> float:
    """
    Spectral gap of T: gap = 1 - |lambda_2|, where lambda_2 is the
    second-largest eigenvalue in absolute value.
    """
    eigs = np.sort(np.abs(np.linalg.eigvals(T)))[::-1]
    if len(eigs) < 2:
        return 1.0
    return float(1.0 - eigs[1])


def mixing_time(T: np.ndarray, epsilon: float = 0.01) -> float:
    """
    Approximate mixing time: tau_mix ≈ log(1/epsilon) / gap.
    """
    gap = spectral_gap(T)
    if gap < 1e-15:
        return np.inf
    return np.log(1.0 / epsilon) / gap


def effective_sample_size(m: int, T: np.ndarray) -> float:
    """
    Effective sample size accounting for Markov chain autocorrelation:
        m_eff = m * gap(T)

    This is the LPW/Paulin estimate; the true m_eff depends on the
    observable function, but gap(T) gives the worst-case scaling.
    """
    return m * spectral_gap(T)


def autocorrelation_time(T: np.ndarray) -> float:
    """
    Integrated autocorrelation time (worst-case):
        tau_int ≈ 1 / gap(T)
    """
    gap = spectral_gap(T)
    if gap < 1e-15:
        return np.inf
    return 1.0 / gap


# ---------------------------------------------------------------------------
# Theoretical JPT estimation error bounds (Section 1 of supplementary notes)
# ---------------------------------------------------------------------------

def jpt_error_bound_expected(
    m: int,
    D: int,
    T: np.ndarray,
) -> float:
    """
    Absolute Frobenius scale for JPT estimation error::

        E[||P^m - P^inf||_F]  ≲  sqrt(2 / (m * gap(T)))

    (no spurious ``D^3`` from worst-case per-cell union bounds).  Relative
    error scales as ``D^{3/2}`` times larger because ``||P||_F ∼ D^{-3/2}``;
    see ``factor_jpt_noise`` and ``docs/theory/jpt.md``.  This is an
    *upper* scale, typically loose by ~1 order of magnitude.
    """
    gap = spectral_gap(T)
    if gap < 1e-15:
        return np.inf
    return float(np.sqrt(2.0 / (m * gap)))


def jpt_error_bound_highprob(
    m: int,
    D: int,
    T: np.ndarray,
    confidence: float = 0.95,
) -> float:
    """
    High-probability Frobenius error bound (Paulin, 2015):

        ||P^m - P^inf||_F <= D^{3/2} sqrt(2 / (m * gap) * log(2 D^3 / (1-conf)))

    with probability >= confidence.

    Parameters
    ----------
    m          : sequence length
    D          : alphabet size
    T          : (K, K) transition matrix
    confidence : desired probability (e.g. 0.95)

    Returns
    -------
    bound : float
    """
    gap = spectral_gap(T)
    eta = 1.0 - confidence
    if gap < 1e-15 or eta <= 0:
        return np.inf
    log_term = np.log(2.0 * D**3 / eta)
    return float(D**1.5 * np.sqrt(2.0 * log_term / (m * gap)))


def required_samples(
    D: int,
    T: np.ndarray,
    target_error: float,
    method: str = "expected",
    confidence: float = 0.95,
) -> float:
    """
    Invert the error bound to find the required number of samples m
    to achieve a given absolute Frobenius error on the JPT.

    Parameters
    ----------
    D            : alphabet size
    T            : transition matrix (for spectral gap)
    target_error : desired ||P^m - P^inf||_F
    method       : 'expected' or 'highprob'
    confidence   : confidence level (only used for 'highprob')

    Returns
    -------
    m_required : float  (round up for practical use)
    """
    gap = spectral_gap(T)
    if gap < 1e-15:
        return np.inf

    if method == "expected":
        # target ≈ sqrt(2 / (m gap))  =>  m = 2 / (gap * target^2)
        return 2.0 / (gap * target_error**2)
    elif method == "highprob":
        eta = 1.0 - confidence
        log_term = np.log(2.0 * D**3 / eta)
        # target = D^{3/2} sqrt(2 log_term / (m gap))
        # => m = 2 D^3 log_term / (gap target^2)
        return 2.0 * D**3 * log_term / (gap * target_error**2)
    else:
        raise ValueError(f"Unknown method '{method}'")


# ---------------------------------------------------------------------------
# HMM identifiability / conditioning measures
# ---------------------------------------------------------------------------

def emission_kruskal_rank(O: np.ndarray) -> int:
    """
    Kruskal rank of the emission matrix O: the largest r such that
    every set of r columns of O is linearly independent.
    Approximated here as the numerical rank.
    """
    return int(np.linalg.matrix_rank(O))


def cpd_condition_number(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
) -> float:
    """
    Condition number of the Khatri-Rao product (B ⊙ A), which appears
    in the ALS normal equations.  A large value indicates ill-conditioning
    and sensitivity to noise.
    """
    from hmm_lib.utils.math import khatri_rao
    KR = khatri_rao(B, A)
    return float(np.linalg.cond(KR))


def emission_overlap(O: np.ndarray) -> float:
    """
    Average off-diagonal cosine similarity of emission columns.

    Equivalent to ``emission_overlap_score`` /
    ``emission_overlap_metric``::

        (sum(G) - K) / (K*(K-1)) ∈ [0, 1]

    High values (near 1) mean states share similar emissions and CPD
    identifiability degrades.
    """
    K = O.shape[1]
    if K < 2:
        return 0.0
    norms = np.linalg.norm(O, axis=0)
    norms = np.where(norms < 1e-15, 1.0, norms)
    O_norm = O / norms[np.newaxis, :]
    gram = O_norm.T @ O_norm
    # Average off-diagonal cosine similarity
    mask = ~np.eye(K, dtype=bool)
    return float(np.abs(gram[mask]).mean())


def summary_stats(hmm, jpts: list = None) -> Dict:
    """
    Print a summary of HMM and JPT properties useful for diagnosing
    CPD performance.

    Returns a dict of all computed quantities.
    """
    stats = {}
    stats['K'] = hmm.K
    stats['D'] = hmm.D
    stats['N'] = hmm.N
    stats['spectral_gap'] = spectral_gap(hmm.T)
    stats['mixing_time_eps01'] = mixing_time(hmm.T, epsilon=0.01)
    stats['emission_overlap_mean'] = float(np.mean([
        emission_overlap(hmm.O[n]) for n in range(hmm.N)
    ]))
    stats['emission_kruskal_rank_mean'] = float(np.mean([
        emission_kruskal_rank(hmm.O[n]) for n in range(hmm.N)
    ]))

    if jpts is not None:
        for n, P in enumerate(jpts):
            stats[f'jpt_{n}_frob_norm'] = float(np.linalg.norm(P, 'fro'))
            stats[f'jpt_{n}_sum'] = float(P.sum())

    return stats
