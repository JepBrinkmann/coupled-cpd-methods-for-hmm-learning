"""
Discrete Baum–Welch for multivariate HMMs.

Modes
-----
independent
    Separate univariate HMM per channel, then align/average T.
joint
    Compound alphabet of size D^N (shared T; expensive).
multistream
    Shared T / π with factorised emissions
    P(y_t | x_t) = ∏_n O^(n)(y_t^(n) | x_t).  One forward–backward for
    all channels (true coupled EM).  Pure NumPy — no external HMM backend.

Backends (independent / joint only)
-----------------------------------
hmmlearn     (default) — CategoricalHMM
pomegranate  (optional) — DenseHMM + Categorical; ``pip install pomegranate``

References
----------
Multi-stream / product-emission EM (Idiap / speech ASR literature).
hmmlearn — https://hmmlearn.readthedocs.io
pomegranate — https://pomegranate.readthedocs.io
"""

from __future__ import annotations

import time
import warnings
from typing import List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from hmm_lib.core.hmm import _stationary
from hmm_lib.utils.math import proj_col_stochastic
from hmm_lib.utils.metrics import FitResult
from hmm_lib.utils.matching.permutation import align_channels_by_transition


class BaumWelch:
    """
    Discrete Baum–Welch for multivariate HMM learning.

    Parameters
    ----------
    K : int
        Number of hidden states.
    max_iter : int
        Max EM iterations (default 100).
    tol : float
        Relative log-likelihood change for early stop.
    n_init : int
        Random restarts; best likelihood kept.
    mode : {'independent', 'joint', 'multistream'}
        See module docstring.  Default ``multistream``.
    backend : {'hmmlearn', 'pomegranate'}
        Engine for ``independent`` / ``joint`` only.  Multistream is always
        NumPy.  Default ``hmmlearn``.
    perm_method : {'brute', 'hungarian'}
        Cross-channel alignment in independent mode.
    verbose : bool
    rng : np.random.Generator, optional
    """

    def __init__(
        self,
        K: int,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_init: int = 1,
        mode: str = "multistream",
        backend: str = "hmmlearn",
        perm_method: str = "brute",
        verbose: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        if mode not in {"independent", "joint", "multistream"}:
            raise ValueError(
                f"mode must be 'independent', 'joint', or 'multistream', got {mode!r}"
            )
        if backend not in {"hmmlearn", "pomegranate"}:
            raise ValueError(
                f"backend must be 'hmmlearn' or 'pomegranate', got {backend!r}"
            )

        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.mode = mode
        self.backend = backend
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
        Fit from raw observation sequences (not JPTs).

        data : list of N arrays, each shape (m,), integers in [0, D-1]
        """
        if max_samples is not None:
            data = self._limit_samples(data, max_samples)

        if self.mode == "independent":
            return self._fit_independent(data, D)
        if self.mode == "joint":
            return self._fit_joint(data, D)
        return self._fit_multistream(data, D)

    # ------------------------------------------------------------------
    # Multistream (shared T, product emissions) — NumPy EM
    # ------------------------------------------------------------------

    def _fit_multistream(self, data: List[np.ndarray], D: int) -> FitResult:
        t0 = time.time()
        N = len(data)
        m = len(data[0])
        K = self.K
        Y = np.stack([np.asarray(ch, dtype=np.int64) for ch in data], axis=0)  # (N, m)

        best = None
        best_ll = -np.inf
        best_hist: List[float] = []
        best_n_iter = 0

        for restart in range(self.n_init):
            T = self._rand_col_stochastic(K, K)
            O = [self._rand_col_stochastic(D, K) for _ in range(N)]
            pi = self._rand_simplex(K)
            hist: List[float] = []
            prev_ll = -np.inf
            n_iter = 0

            for it in tqdm(
                range(self.max_iter),
                desc=f"BaumWelch multistream [{restart + 1}/{self.n_init}]",
            ):
                n_iter = it + 1
                emit = self._multistream_emit(O, Y)  # (m, K)
                ll, gamma, xi = self._forward_backward(emit, T, pi)
                hist.append(-ll)

                T, O, pi = self._m_step_multistream(gamma, xi, Y, D)

                rel = abs(ll - prev_ll) / max(abs(prev_ll), 1.0)
                if self.verbose and (it < 3 or it % 20 == 0):
                    print(f"  multistream iter {it}: ll={ll:.6f} rel={rel:.2e}")
                if it > 0 and rel < self.tol:
                    break
                prev_ll = ll

            if ll > best_ll:
                best_ll = ll
                best = (T, O, pi)
                best_hist = hist
                best_n_iter = n_iter

        T, O, pi = best
        pi = _stationary(T)
        return FitResult(
            T=proj_col_stochastic(T),
            O=[proj_col_stochastic(On) for On in O],
            pi=pi / pi.sum(),
            loss_history=best_hist,
            n_iter=best_n_iter,
            converged=(best_n_iter < self.max_iter),
            elapsed_s=time.time() - t0,
        )

    @staticmethod
    def _multistream_emit(O: List[np.ndarray], Y: np.ndarray) -> np.ndarray:
        """emit[t, k] = ∏_n O[n][y_n[t], k]."""
        N, m = Y.shape
        K = O[0].shape[1]
        emit = np.ones((m, K), dtype=np.float64)
        for n in range(N):
            emit *= O[n][Y[n], :]
        return np.maximum(emit, 1e-300)

    def _forward_backward(
        self,
        emit: np.ndarray,
        T: np.ndarray,
        pi: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Scaled FB with column-stochastic T (T[to, from] = P(to|from)).

        Returns
        -------
        ll : log P(Y)
        gamma : (m, K)  P(x_t | Y)
        xi : (m-1, K, K)  P(x_{t+1}=to, x_t=from | Y)  [to, from]
        """
        m, K = emit.shape
        alpha = np.zeros((m, K))
        beta = np.zeros((m, K))
        c = np.zeros(m)

        alpha[0] = pi * emit[0]
        c[0] = alpha[0].sum()
        if c[0] < 1e-300:
            c[0] = 1e-300
        alpha[0] /= c[0]

        for t in range(1, m):
            # pred[to] = sum_from T[to, from] alpha[from]
            alpha[t] = (T @ alpha[t - 1]) * emit[t]
            c[t] = alpha[t].sum()
            if c[t] < 1e-300:
                c[t] = 1e-300
            alpha[t] /= c[t]

        beta[-1] = 1.0
        for t in range(m - 2, -1, -1):
            # beta[from] = sum_to T[to, from] emit[t+1, to] beta[t+1, to]
            beta[t] = T.T @ (emit[t + 1] * beta[t + 1])
            beta[t] /= c[t + 1]

        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

        xi = np.zeros((m - 1, K, K))
        for t in range(m - 1):
            # xi[t, to, from] ∝ alpha[t, from] * T[to, from] * emit[t+1, to] * beta[t+1, to]
            outer = np.outer(emit[t + 1] * beta[t + 1], alpha[t])  # (to, from)
            xi[t] = outer * T
            s = xi[t].sum()
            if s > 1e-300:
                xi[t] /= s

        ll = float(np.sum(np.log(c)))
        return ll, gamma, xi

    def _m_step_multistream(
        self,
        gamma: np.ndarray,
        xi: np.ndarray,
        Y: np.ndarray,
        D: int,
    ) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
        N, m = Y.shape
        K = gamma.shape[1]

        # T[to, from] ∝ sum_t xi[t, to, from]
        T = xi.sum(axis=0)
        T = proj_col_stochastic(T)

        pi = gamma[0].copy()
        pi = np.maximum(pi, 0.0)
        s = pi.sum()
        pi = pi / s if s > 1e-300 else np.ones(K) / K

        O = []
        for n in range(N):
            On = np.zeros((D, K))
            for k in range(K):
                On[:, k] = np.bincount(Y[n], weights=gamma[:, k], minlength=D)
            O.append(proj_col_stochastic(On))
        return T, O, pi

    # ------------------------------------------------------------------
    # Independent mode
    # ------------------------------------------------------------------

    def _fit_independent(self, data: List[np.ndarray], D: int) -> FitResult:
        t0 = time.time()
        N = len(data)
        Ts, Os, lls = [], [], []

        for n, obs in enumerate(tqdm(data, desc="BaumWelch channels")):
            T_n, O_n, ll = self._fit_single_channel(obs, D)
            Ts.append(T_n)
            Os.append(O_n)
            lls.append(ll)
            if self.verbose:
                print(f"  Channel {n}: ll={ll:.4f}")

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
            loss_history=[-ll for ll in lls],
            n_iter=self.max_iter,
            converged=True,
            elapsed_s=time.time() - t0,
        )

    def _fit_single_channel(self, obs: np.ndarray, D: int):
        if self.backend == "hmmlearn":
            return self._fit_single_hmmlearn(obs, D)
        return self._fit_single_pomegranate(obs, D)

    def _fit_single_hmmlearn(self, obs: np.ndarray, D: int):
        from hmmlearn.hmm import CategoricalHMM

        X = np.asarray(obs, dtype=np.int64).reshape(-1, 1)
        best_ll, best_T, best_O = -np.inf, None, None

        for _ in range(self.n_init):
            model = CategoricalHMM(
                n_components=self.K,
                n_iter=self.max_iter,
                tol=self.tol,
                n_features=D,
                verbose=False,
                params="ste",
                init_params="",
            )
            model.startprob_ = self._rand_simplex(self.K)
            model.transmat_ = np.row_stack(
                [self._rand_simplex(self.K) for _ in range(self.K)]
            )
            model.emissionprob_ = np.row_stack(
                [self._rand_simplex(D) for _ in range(self.K)]
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X)
            try:
                ll = model.score(X)
            except Exception:
                ll = -np.inf
            if ll > best_ll:
                best_ll = ll
                best_T = model.transmat_.T.copy()
                best_O = model.emissionprob_.T.copy()

        return proj_col_stochastic(best_T), proj_col_stochastic(best_O), best_ll

    def _fit_single_pomegranate(self, obs: np.ndarray, D: int):
        DenseHMM, Categorical = self._import_pomegranate()

        X = np.asarray(obs, dtype=np.int64).reshape(1, -1, 1)  # (n_seq, length, dims)
        best_ll, best_T, best_O = -np.inf, None, None

        for _ in range(self.n_init):
            dists = [
                Categorical(
                    probs=np.asarray(self._rand_simplex(D), dtype=np.float32)[None, :]
                )
                for _ in range(self.K)
            ]
            starts = np.asarray(self._rand_simplex(self.K), dtype=np.float32)
            # pomegranate uses ends optionally; dense edges as row-stochastic
            edges = np.row_stack(
                [self._rand_simplex(self.K) for _ in range(self.K)]
            ).astype(np.float32)

            model = DenseHMM(
                distributions=dists,
                edges=edges,
                starts=starts,
                max_iter=self.max_iter,
                tol=self.tol,
                verbose=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X)

            try:
                ll = float(model.log_probability(X).sum())
            except Exception:
                ll = -np.inf

            if ll > best_ll:
                best_ll = ll
                # edges: row-stochastic P(to|from) in pomegranate → our T = edges.T
                edges_np = np.asarray(model.edges.detach().cpu().numpy()
                                      if hasattr(model.edges, "detach")
                                      else model.edges, dtype=np.float64)
                best_T = edges_np.T.copy()
                best_O = np.column_stack([
                    np.asarray(
                        d.probs.detach().cpu().numpy()
                        if hasattr(d.probs, "detach") else d.probs,
                        dtype=np.float64,
                    ).ravel()
                    for d in model.distributions
                ])

        return proj_col_stochastic(best_T), proj_col_stochastic(best_O), best_ll

    # ------------------------------------------------------------------
    # Joint mode
    # ------------------------------------------------------------------

    def _fit_joint(self, data: List[np.ndarray], D: int) -> FitResult:
        t0 = time.time()
        N = len(data)
        m = len(data[0])
        D_compound = D ** N
        if D_compound > 10_000:
            warnings.warn(
                f"Joint mode: compound alphabet D^N = {D_compound}. "
                "Prefer mode='multistream'.",
                RuntimeWarning,
            )

        compound = np.zeros(m, dtype=np.int64)
        for n in range(N):
            compound += data[n].astype(np.int64) * (D ** n)

        if self.backend == "pomegranate":
            T, O_compound, ll, n_iter = self._fit_joint_pomegranate(compound, D_compound)
        else:
            T, O_compound, ll, n_iter = self._fit_joint_hmmlearn(compound, D_compound)

        O_final = self._decode_compound_emissions(O_compound, D, N)
        return FitResult(
            T=T,
            O=O_final,
            pi=_stationary(T),
            loss_history=[-ll],
            n_iter=n_iter,
            converged=True,
            elapsed_s=time.time() - t0,
        )

    def _fit_joint_hmmlearn(self, compound: np.ndarray, D_compound: int):
        from hmmlearn.hmm import CategoricalHMM

        X = compound.reshape(-1, 1)
        best_ll, best_model = -np.inf, None
        for _ in range(self.n_init):
            model = CategoricalHMM(
                n_components=self.K,
                n_iter=self.max_iter,
                tol=self.tol,
                n_features=D_compound,
                verbose=False,
                params="ste",
                init_params="",
            )
            model.startprob_ = self._rand_simplex(self.K)
            model.transmat_ = np.row_stack(
                [self._rand_simplex(self.K) for _ in range(self.K)]
            )
            model.emissionprob_ = np.row_stack(
                [self._rand_simplex(D_compound) for _ in range(self.K)]
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X)
            try:
                ll = model.score(X)
            except Exception:
                ll = -np.inf
            if ll > best_ll:
                best_ll = ll
                best_model = model

        T = proj_col_stochastic(best_model.transmat_.T)
        O_comp = best_model.emissionprob_.T.copy()  # (D_compound, K)
        return T, proj_col_stochastic(O_comp), best_ll, self.max_iter

    def _fit_joint_pomegranate(self, compound: np.ndarray, D_compound: int):
        DenseHMM, Categorical = self._import_pomegranate()
        X = compound.reshape(1, -1, 1)
        best_ll, best_T, best_O = -np.inf, None, None

        for _ in range(self.n_init):
            dists = [
                Categorical(
                    probs=np.asarray(
                        self._rand_simplex(D_compound), dtype=np.float32
                    )[None, :]
                )
                for _ in range(self.K)
            ]
            starts = np.asarray(self._rand_simplex(self.K), dtype=np.float32)
            edges = np.row_stack(
                [self._rand_simplex(self.K) for _ in range(self.K)]
            ).astype(np.float32)
            model = DenseHMM(
                distributions=dists,
                edges=edges,
                starts=starts,
                max_iter=self.max_iter,
                tol=self.tol,
                verbose=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X)
            try:
                ll = float(model.log_probability(X).sum())
            except Exception:
                ll = -np.inf
            if ll > best_ll:
                best_ll = ll
                edges_np = np.asarray(
                    model.edges.detach().cpu().numpy()
                    if hasattr(model.edges, "detach") else model.edges,
                    dtype=np.float64,
                )
                best_T = edges_np.T.copy()
                best_O = np.column_stack([
                    np.asarray(
                        d.probs.detach().cpu().numpy()
                        if hasattr(d.probs, "detach") else d.probs,
                        dtype=np.float64,
                    ).ravel()
                    for d in model.distributions
                ])

        return (
            proj_col_stochastic(best_T),
            proj_col_stochastic(best_O),
            best_ll,
            self.max_iter,
        )

    @staticmethod
    def _decode_compound_emissions(
        O_compound: np.ndarray,
        D: int,
        N: int,
    ) -> List[np.ndarray]:
        """Marginalise compound (D^N, K) emissions to per-channel (D, K)."""
        K = O_compound.shape[1]
        D_compound = D ** N
        O_final = []
        for n in range(N):
            On = np.zeros((D, K))
            for d in range(D):
                for idx in range(D_compound):
                    if (idx // (D ** n)) % D == d:
                        On[d, :] += O_compound[idx, :]
            O_final.append(proj_col_stochastic(On))
        return O_final

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _import_pomegranate():
        try:
            from pomegranate.distributions import Categorical
            from pomegranate.hmm import DenseHMM
        except ImportError as exc:
            raise ImportError(
                "backend='pomegranate' requires pomegranate "
                "(pip install 'pomegranate>=1.0')."
            ) from exc
        return DenseHMM, Categorical

    def _limit_samples(
        self,
        data: List[np.ndarray],
        max_samples: int,
    ) -> List[np.ndarray]:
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

    def _rand_col_stochastic(self, rows: int, cols: int) -> np.ndarray:
        M = self.rng.exponential(1.0, (rows, cols))
        return M / M.sum(axis=0, keepdims=True)
