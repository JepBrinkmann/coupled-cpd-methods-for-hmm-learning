"""
Same-time CP-ALS + consensus decode → HMM parameters.

Pipeline
--------
1. Dense same-time joint ``M`` (from observations, or caller-supplied).
2. Order-``N`` weighted CP-ALS → ``{O^{(n)}}``, ``π``.
3. Consensus MAP decode of the observation path + transition counts → ``T``.

Returns a standard :class:`~hmm_lib.utils.metrics.FitResult` — same fields as
Uncoupled / coupled / Baum–Welch.  Extra diagnostics (``rec_error``,
``n_tied``, optional ``M``) are stored on the solver after ``fit``.
"""

from __future__ import annotations

import time
from typing import List, Optional, Sequence, Union

import numpy as np

from hmm_lib.core.jpt.same_time import sample_same_time_joint, same_time_budget
from hmm_lib.utils.cpd import fit_same_time_cpd
from hmm_lib.utils.decode import decode_and_count_T
from hmm_lib.utils.metrics import FitResult


class STDecode:
    """
    Same-time CPD + consensus decode-and-count solver.

    Parameters
    ----------
    K : int
        Number of hidden states (CP rank).
    max_iter : int
        CP-ALS iterations per random init.
    n_inits : int
        Random restarts for CP-ALS.
    tol : float
        Relative reconstruction-error tolerance for ALS early stop.
    project : {'exact', 'abs'}
        Column projection for emission factors (see ``fit_same_time_cpd``).
    transition_prior : float
        Additive prior on transition counts before column-normalisation.
    max_entries : int
        Dense ``D^N`` budget gate when building ``M`` from data.
    return_states : bool
        If True, keep the decoded path on ``self.states_hat`` (not in
        ``FitResult``).
    verbose : bool
    rng : np.random.Generator, optional
    """

    def __init__(
        self,
        K: int,
        max_iter: int = 80,
        n_inits: int = 4,
        tol: float = 1e-8,
        project: str = "exact",
        transition_prior: float = 0.0,
        max_entries: int = 2_000_000,
        return_states: bool = False,
        verbose: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        self.K = int(K)
        self.max_iter = int(max_iter)
        self.n_inits = int(n_inits)
        self.tol = float(tol)
        self.project = project
        self.transition_prior = float(transition_prior)
        self.max_entries = int(max_entries)
        self.return_states = bool(return_states)
        self.verbose = bool(verbose)
        self.rng = rng or np.random.default_rng()

        # Populated by fit
        self.rec_error_: Optional[float] = None
        self.n_tied_: Optional[int] = None
        self.M_: Optional[np.ndarray] = None
        self.states_hat_: Optional[np.ndarray] = None

    def fit(
        self,
        data: Sequence[np.ndarray],
        *,
        D: Optional[int] = None,
        M: Optional[np.ndarray] = None,
    ) -> FitResult:
        """
        Fit ``(T, O, π)`` from multichannel observation sequences.

        Parameters
        ----------
        data : list of length-N arrays, each shape ``(m,)``
        D : int, optional
            Alphabet size.  Inferred from ``M`` or ``max(data)+1`` if omitted.
        M : ndarray, optional
            Precomputed same-time joint of shape ``(D,)*N``.  When given,
            histogram construction is skipped (still needs ``data`` for decode).
        """
        t0 = time.perf_counter()
        obs = [np.asarray(o) for o in data]
        N = len(obs)
        if N < 2:
            raise ValueError("STDecode needs at least 2 channels")

        if M is not None:
            M_arr = np.asarray(M, dtype=np.float64)
            if D is None:
                D = int(M_arr.shape[0])
            if M_arr.shape != (D,) * N:
                raise ValueError(
                    f"M shape {M_arr.shape} != expected {(D,) * N}"
                )
        else:
            if D is None:
                D = int(max(int(o.max()) for o in obs) + 1)
            budget = same_time_budget(D, N, self.K, max_entries=self.max_entries)
            if not budget.ok:
                raise MemoryError(str(budget))
            if self.verbose:
                print(f"  STDecode: building same-time M ({budget})")
            emp = sample_same_time_joint(
                obs, D=D, max_entries=self.max_entries,
            )
            M_arr = emp.M

        self.M_ = M_arr

        if self.verbose:
            print(
                f"  STDecode: CP-ALS on M shape {M_arr.shape} "
                f"(K={self.K}, n_inits={self.n_inits})"
            )
        cpd = fit_same_time_cpd(
            M_arr,
            self.K,
            max_iter=self.max_iter,
            tol=self.tol,
            n_inits=self.n_inits,
            rng=self.rng,
            project=self.project,
        )
        self.rec_error_ = float(cpd.rec_error)

        if self.verbose:
            print(
                f"  STDecode: consensus decode→T "
                f"(rec={self.rec_error_:.3e}, CPD iters={cpd.n_iter})"
            )
        dec = decode_and_count_T(
            obs,
            cpd.O,
            cpd.pi,
            return_states=self.return_states,
            transition_prior=self.transition_prior,
        )
        self.n_tied_ = int(dec.n_tied)
        self.states_hat_ = dec.states_hat

        return FitResult(
            T=dec.T,
            O=list(cpd.O),
            pi=np.asarray(cpd.pi, dtype=np.float64),
            loss_history=list(cpd.history) if cpd.history else None,
            n_iter=int(cpd.n_iter),
            converged=True,
            elapsed_s=time.perf_counter() - t0,
        )


# Alias matching the demo / style method id
ST_Decode = STDecode

__all__ = ["STDecode", "ST_Decode"]
