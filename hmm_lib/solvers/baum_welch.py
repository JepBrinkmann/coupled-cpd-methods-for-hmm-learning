"""
hmm_lib.solvers.baum_welch
--------------------------
Discrete Baum-Welch (EM) for multivariate HMM learning.

Wraps hmmlearn.hmm.CategoricalHMM, which implements the standard
Baum-Welch algorithm with the forward-backward pass.

For multivariate HMMs we concatenate channels into a single observation
vector, treating each (d_1, d_2, ..., d_N) tuple as one compound symbol.
Alternatively, we fit N independent univariate HMMs and average T.
Both modes are supported via the `mode` parameter.

References
----------
Baggenstoss (2001) — modified Baum-Welch for multiple observation spaces.
hmmlearn 0.3.x — https://hmmlearn.readthedocs.io
"""

from __future__ import annotations

import time
import warnings
import numpy as np
from typing import List, Optional

from hmm_lib.utils.metrics import FitResult
from hmm_lib.utils.linalg import proj_col_stochastic
from hmm_lib.utils.permutation import align_channels_by_transition
from hmm_lib.core.hmm import _stationary


class BaumWelch:
    """
    Discrete Baum-Welch for multivariate HMM learning.

    Two modes:

    'independent'  (default)
        Fit a separate CategoricalHMM to each channel.
        Transition matrices are aligned and averaged.
        Fast, and matches the structure of Uncoupled CPD.

    'joint'
        Encode all N channels jointly as a single compound symbol
        (d_1 * D^0 + d_2 * D^1 + ... + d_N * D^{N-1}) and fit one
        CategoricalHMM to the compound sequence.
        The emission matrix is then decoded back to per-channel matrices.
        Respects the shared-T structure but scales as D^N symbols.

    Parameters
    ----------
    K           : number of hidden states
    max_iter    : maximum EM iterations
    tol         : convergence tolerance on log-likelihood
    n_init      : number of random restarts (best log-likelihood kept)
    mode        : 'independent' or 'joint'
    perm_method : 'brute' (default) or 'hungarian'  (for independent mode)
    verbose     : print hmmlearn convergence info
    rng         : random number generator for initialisation
    """

    def __init__(
        self,
        K: int,
        max_iter: int = 500,
        tol: float = 1e-4,
        n_init: int = 1,
        mode: str = "independent",
        perm_method: str = "brute",
        verbose: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.mode = mode
        self.perm_method = perm_method
        self.verbose = verbose
        self.rng = rng or np.random.default_rng()

    def fit(
        self,
        data: List[np.ndarray],
        D: int,
        max_samples: Optional[int] = None,
    ) -> FitResult:
        """
        Fit the model to raw observation sequences (not JPTs).

        Parameters
        ----------
        data : list of N arrays, each shape (m,) with integers in [0, D-1]
        D    : alphabet size
        max_samples : if set, use at most this many contiguous time steps
            (random start index). Useful when m is large, since EM scales
            linearly with sequence length.

        Returns
        -------
        FitResult
        """
        if max_samples is not None:
            data = self._limit_samples(data, max_samples)

        if self.mode == "independent":
            return self._fit_independent(data, D)
        elif self.mode == "joint":
            return self._fit_joint(data, D)
        else:
            raise ValueError(f"Unknown mode '{self.mode}'. Use 'independent' or 'joint'.")

    # ------------------------------------------------------------------
    # Independent mode
    # ------------------------------------------------------------------

    def _fit_independent(self, data: List[np.ndarray], D: int) -> FitResult:
        t0 = time.time()
        N = len(data)
        K = self.K

        Ts, Os, log_likelihoods = [], [], []

        for n, obs in enumerate(data):
            T_n, O_n, ll = self._fit_single(obs, D)
            Ts.append(T_n)
            Os.append(O_n)
            log_likelihoods.append(ll)
            if self.verbose:
                print(f"  Channel {n}: final log-likelihood = {ll:.4f}")

        # Align all channels to channel 0
        factor_groups = [[Os[n]] for n in range(N)]
        Ts_aligned, factors_aligned = align_channels_by_transition(
            Ts, factor_groups,
            method=self.perm_method,
            reference_channel=0,
        )

        T_final = proj_col_stochastic(np.mean(Ts_aligned, axis=0))
        O_final = [proj_col_stochastic(factors_aligned[n][0]) for n in range(N)]
        pi_final = _stationary(T_final)

        return FitResult(
            T=T_final,
            O=O_final,
            pi=pi_final,
            loss_history=[-ll for ll in log_likelihoods],   # store as positive
            n_iter=self.max_iter,
            converged=True,
            elapsed_s=time.time() - t0,
        )

    def _fit_single(self, obs: np.ndarray, D: int):
        """
        Fit a single CategoricalHMM to one channel.
        Runs n_init restarts and returns the best result.
        """
        from hmmlearn.hmm import CategoricalHMM

        m = len(obs)
        X = obs.reshape(-1, 1)   # hmmlearn expects (m, 1)

        best_ll = -np.inf
        best_T = None
        best_O = None

        for _ in range(self.n_init):
            model = CategoricalHMM(
                n_components=self.K,
                n_iter=self.max_iter,
                tol=self.tol,
                n_features=D,
                verbose=False,
                params="ste",
                init_params="ste",
            )
            # Random initialisation
            model.startprob_ = self._rand_simplex(self.K)
            model.transmat_  = np.row_stack([
                self._rand_simplex(self.K) for _ in range(self.K)
            ])
            model.emissionprob_ = np.row_stack([
                self._rand_simplex(D) for _ in range(self.K)
            ])

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X)

            try:
                ll = model.score(X)
            except Exception:
                ll = -np.inf

            if ll > best_ll:
                best_ll = ll
                # hmmlearn stores transmat_ as row-stochastic: T[i,j] = P(j|i)
                # Our convention is column-stochastic: T[i,j] = P(i|j)
                best_T = model.transmat_.T.copy()
                # emissionprob_[k] = P(obs | state=k), shape (K, D)
                # Our convention: O[d, k] = P(obs=d | state=k)
                best_O = model.emissionprob_.T.copy()   # (D, K)

        return (
            proj_col_stochastic(best_T),
            proj_col_stochastic(best_O),
            best_ll,
        )

    # ------------------------------------------------------------------
    # Joint mode
    # ------------------------------------------------------------------

    def _fit_joint(self, data: List[np.ndarray], D: int) -> FitResult:
        """
        Encode N channels as a single compound symbol and fit one HMM.
        Only practical for small N*log2(D).
        """
        t0 = time.time()
        N = len(data)
        K = self.K
        m = len(data[0])
        D_compound = D ** N

        if D_compound > 10_000:
            warnings.warn(
                f"Joint mode: compound alphabet size D^N = {D_compound}. "
                "This may be very slow or run out of memory. "
                "Consider using mode='independent'.",
                RuntimeWarning,
            )

        # Encode: obs_compound[t] = sum_n data[n][t] * D^n
        compound = np.zeros(m, dtype=np.int64)
        for n in range(N):
            compound += data[n].astype(np.int64) * (D ** n)

        from hmmlearn.hmm import CategoricalHMM

        best_ll = -np.inf
        best_model = None

        for _ in range(self.n_init):
            model = CategoricalHMM(
                n_components=K,
                n_iter=self.max_iter,
                tol=self.tol,
                n_features=D_compound,
                verbose=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(compound.reshape(-1, 1))

            try:
                ll = model.score(compound.reshape(-1, 1))
            except Exception:
                ll = -np.inf

            if ll > best_ll:
                best_ll = ll
                best_model = model

        T_final = proj_col_stochastic(best_model.transmat_.T)
        pi_final = _stationary(T_final)

        # Decode compound emission probabilities back to per-channel
        # emissionprob_[k, compound_idx] -> marginalise over other channels
        ep = best_model.emissionprob_   # (K, D^N)
        O_final = []
        for n in range(N):
            O_n = np.zeros((D, K))
            for d in range(D):
                # Sum over all compound symbols where channel n = d
                for idx in range(D_compound):
                    if (idx // (D ** n)) % D == d:
                        O_n[d, :] += ep[:, idx]
            O_final.append(proj_col_stochastic(O_n.T).T)   # normalise cols

        # Fix shape: O_n should be (D, K)
        O_final_fixed = []
        for O_n in O_final:
            if O_n.shape != (D, K):
                O_n = O_n.T
            O_final_fixed.append(proj_col_stochastic(O_n))

        return FitResult(
            T=T_final,
            O=O_final_fixed,
            pi=pi_final,
            loss_history=[-best_ll],
            n_iter=self.max_iter,
            converged=True,
            elapsed_s=time.time() - t0,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _limit_samples(
        self,
        data: List[np.ndarray],
        max_samples: int,
    ) -> List[np.ndarray]:
        """Take a contiguous subsequence to preserve Markov structure."""
        if max_samples <= 0:
            raise ValueError("max_samples must be positive.")
        m = len(data[0])
        if max_samples >= m:
            return data
        start = int(self.rng.integers(0, m - max_samples + 1))
        return [ch[start:start + max_samples] for ch in data]

    def _rand_simplex(self, n: int) -> np.ndarray:
        v = self.rng.exponential(1.0, n)
        return v / v.sum()
