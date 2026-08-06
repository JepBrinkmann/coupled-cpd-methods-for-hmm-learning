"""
hmm_lib.core.hmm
----------------
HMM dataclass, random generation, and sequence sampling.

A multivariate discrete HMM is defined by:
    T  : (K, K)        column-stochastic transition matrix
    O  : list of N     (D, K) column-stochastic emission matrices
    pi : (K,)          stochastic initial distribution

The model assumes a single hidden state sequence shared across all N
data channels, with independent emissions per channel given the state.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from tqdm import tqdm
from typing import List, Optional


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _col_stochastic(M: np.ndarray) -> np.ndarray:
    """Normalise each column of M to sum to 1 (L1 projection per column)."""
    col_sums = M.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums == 0, 1.0, col_sums)
    return M / col_sums


def _row_stochastic(v: np.ndarray) -> np.ndarray:
    """Normalise a vector to sum to 1."""
    s = v.sum()
    return v / s if s > 0 else np.ones_like(v) / len(v)


def _stationary(T: np.ndarray) -> np.ndarray:
    """
    Stationary distribution pi for column-stochastic T with dynamics pi = T @ pi.

    Solves the linear system [T - I; 1^T] pi = [0; 1] in the least-squares sense.
    """
    K = T.shape[0]
    A = np.vstack([T - np.eye(K), np.ones((1, K))])
    b = np.zeros(K + 1)
    b[-1] = 1.0
    pi, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    pi = np.maximum(pi, 0.0)
    s = pi.sum()
    if s < 1e-12:
        return np.ones(K) / K
    return pi / s


# ---------------------------------------------------------------------------
# HMM dataclass
# ---------------------------------------------------------------------------

@dataclass
class HMM:
    """
    Multivariate discrete Hidden Markov Model.

    Attributes
    ----------
    T  : np.ndarray, shape (K, K)
        Column-stochastic transition matrix.  T[i, j] = P(x_{t+1}=i | x_t=j).
    O  : list of np.ndarray, each (D, K)
        Emission matrices, one per channel.  O[n][d, k] = P(y_t=d | x_t=k).
    pi : np.ndarray, shape (K,)
        Initial state distribution.
    """

    T:  np.ndarray
    O:  List[np.ndarray]
    pi: np.ndarray

    # Derived / cached
    _K: int = field(init=False, repr=False)
    _D: int = field(init=False, repr=False)
    _N: int = field(init=False, repr=False)

    def __post_init__(self):
        self._K = self.T.shape[0]
        self._D = self.O[0].shape[0]
        self._N = len(self.O)
        self._validate()

    def _validate(self):
        assert self.T.shape == (self._K, self._K), "T must be K×K"
        assert np.allclose(self.T.sum(axis=0), 1, atol=1e-6), \
            "T must be column-stochastic"
        for n, On in enumerate(self.O):
            assert On.shape == (self._D, self._K), \
                f"O[{n}] must be D×K = {self._D}×{self._K}"
            assert np.allclose(On.sum(axis=0), 1, atol=1e-6), \
                f"O[{n}] must be column-stochastic"
        assert self.pi.shape == (self._K,), "pi must be length K"
        assert np.isclose(self.pi.sum(), 1, atol=1e-6), "pi must sum to 1"

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def K(self) -> int:
        return self._K

    @property
    def D(self) -> int:
        return self._D

    @property
    def N(self) -> int:
        return self._N

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def random(
        cls,
        K: int,
        D: int,
        N: int,
        epsilon: float = 0.1,
        emission_spread: float = 2.0,
        rng: Optional[np.random.Generator | int] = None,
    ) -> "HMM":
        """
        Generate a random multivariate HMM.

        Parameters
        ----------
        K : int
            Number of hidden states.
        D : int
            Number of discrete emission symbols.
        N : int
            Number of observation channels.
        epsilon : float
            Controls diagonal dominance of ``T``.  Constructed as
            ``T = ψ(I + ε · |Z|)`` with ``Z_ij ~ N(0,1)`` i.i.d. (half-normal
            noise), then column-stochastic projection ``ψ``.  Larger ``ε`` →
            more off-diagonal mass / faster mixing; half-normal noise gives
            more heterogeneous self-loops than ``U[0,1]``.
        emission_spread : float
            Inverse width dial for discrete Gaussian-bump emissions (legacy
            name). Centers are **evenly spaced** with mean spacing
            ``Δ ≈ D/K``; the bump width is
            ``σ ≈ D / (K · emission_spread)`` (plus mild per-state /
            per-channel mean and width jitter). Larger ``emission_spread`` →
            **narrower** bumps (smaller state emission width / easier
            overlap), not a larger mean gap. Each channel also gets a
            distinct state↔center permutation; bumps stay clean Gaussians
            (no additive shape noise).
        rng : np.random.Generator or int, optional
            Random number generator (or integer seed) for reproducibility.
        """
        if rng is None:
            rng = np.random.default_rng()
        elif isinstance(rng, (int, np.integer)):
            rng = np.random.default_rng(int(rng))
        elif not isinstance(rng, np.random.Generator):
            raise TypeError(
                f"rng must be None, int, or np.random.Generator; got {type(rng)!r}"
            )

        # Transition matrix: diagonally dominant with half-normal noise.
        # |N(0,1)| has heavier tails than U[0,1], so self-loops differ more
        # across columns after normalisation.
        T_raw = np.eye(K) + epsilon * np.abs(rng.normal(size=(K, K)))
        T = _col_stochastic(T_raw)

        # Initial distribution: stationary of T
        pi = _stationary(T)

        # Emission matrices: discrete Gaussian bumps (normal PDFs on the
        # symbol axis). Mean spacing Δ ≈ D/K; width σ ≈ D/(K·emission_spread).
        # Each channel gets a distinct state↔center permutation plus mild
        # per-state / per-channel mean and width jitter (no shape noise).
        import math

        x = np.arange(D, dtype=float)
        base_centers = (np.arange(K, dtype=float) + 0.5) * (D / K)
        width0 = max(1.0, D / (K * emission_spread))
        delta = D / K

        O_list = []
        used_perms: set[tuple[int, ...]] = set()
        max_unique = math.factorial(K) if K <= 10 else N + 1
        for _ in range(N):
            for _try in range(64):
                perm = tuple(int(i) for i in rng.permutation(K))
                if perm not in used_perms or len(used_perms) >= max_unique:
                    break
            used_perms.add(perm)

            O_raw = np.zeros((D, K))
            for k in range(K):
                slot = perm[k]
                center = float(base_centers[slot]) + 0.12 * delta * float(
                    rng.uniform(-1.0, 1.0)
                )
                width = max(
                    1.0,
                    width0 * (1.0 + 0.28 * float(rng.uniform(-1.0, 1.0))),
                )
                # Clean Gaussian bump on the discrete alphabet.
                O_raw[:, k] = np.exp(-0.5 * ((x - center) / width) ** 2)
            O_list.append(_col_stochastic(O_raw))

        return cls(T=T, O=O_list, pi=pi)

    @classmethod
    def from_matrices(
        cls,
        T: np.ndarray,
        O: List[np.ndarray],
        pi: Optional[np.ndarray] = None,
    ) -> "HMM":
        """
        Construct an HMM from raw matrices, projecting to stochastic constraints.

        If pi is None, it is computed as the stationary distribution of T.
        """
        T = _col_stochastic(np.abs(T))
        O = [_col_stochastic(np.abs(On)) for On in O]
        if pi is None:
            pi = _stationary(T)
        else:
            pi = _row_stochastic(np.abs(pi))
        return cls(T=T, O=O, pi=pi)

    # ------------------------------------------------------------------
    # Analytical JPT
    # ------------------------------------------------------------------

    def true_jpt(self, n: int = 0) -> np.ndarray:
        """
        Analytical joint probability tensor for channel n.

        Returns the actual joint distribution with ``X_{t-1} ∼ π``::

            P[a, b, c] = sum_k (Tπ)[k] * P(y_{t-1}=a | x_t=k)
                                       * O[n][b, k]
                                       * P(y_{t+1}=c | x_t=k)

        Under stationarity ``Tπ = π``.  ``P.sum() == 1`` (up to floating-point)
        and the tensor is directly comparable to an empirical JPT from
        :meth:`~hmm_lib.core.jpt.JPTBuilder.from_observations`.

        Decomposed as ``[[lam; A, B, C]]`` with ``lam = Tπ`` and

            A = O diag(pi) T^T diag(T pi)^{-1}
            B = O,  C = O T.
        """
        from hmm_lib.core.jpt import JPTBuilder
        return JPTBuilder.from_hmm(self, n).P

    def __repr__(self) -> str:
        return (
            f"HMM(K={self.K}, D={self.D}, N={self.N}, "
            f"gap={1 - np.sort(np.abs(np.linalg.eigvals(self.T)))[-2]:.4f})"
        )


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_hmm(
    hmm: HMM,
    m: int,
    rng: Optional[np.random.Generator] = None,
    *,
    return_states: bool = False,
):
    """
    Sample a length-m observation sequence from a multivariate HMM.

    Parameters
    ----------
    hmm : HMM
    m   : int
        Sequence length.
    rng : np.random.Generator, optional
    return_states : bool
        If True, also return the shared hidden path of length ``m``.

    Returns
    -------
    data : list of N np.ndarray, each shape (m,)
        data[n][t] is the discrete observation (integer in [0, D-1])
        at time t for channel n.
    states : np.ndarray, shape (m,), optional
        Only if ``return_states`` is True.
    """
    if rng is None:
        rng = np.random.default_rng()

    K, D, N = hmm.K, hmm.D, hmm.N

    # Sample hidden state sequence
    states = np.empty(m, dtype=int)
    states[0] = rng.choice(K, p=hmm.pi)
    for t in tqdm(range(1, m), desc="sample_hmm states"):
        states[t] = rng.choice(K, p=hmm.T[:, states[t - 1]])

    # Sample observations per channel
    data = []
    for n in range(N):
        obs = np.empty(m, dtype=int)
        for t in tqdm(range(m), desc=f"sample_hmm obs ch{n}", leave=False):
            obs[t] = rng.choice(D, p=hmm.O[n][:, states[t]])
        data.append(obs)

    if return_states:
        return data, states
    return data


def sample_hmm_fast(
    hmm: HMM,
    m: int,
    rng: Optional[np.random.Generator] = None,
    *,
    return_states: bool = False,
):
    """
    Faster sampler for large ``m``.

    State transitions remain sequential; emissions are vectorised given the
    state path (no per-timestep Python loop over observations).

    If ``return_states`` is True, also return the shared hidden path.
    """
    if rng is None:
        rng = np.random.default_rng()

    K, D, N = hmm.K, hmm.D, hmm.N

    T_cum = np.cumsum(hmm.T, axis=0)       # (K, K)
    pi_cum = np.cumsum(hmm.pi)              # (K,)

    states = np.empty(m, dtype=np.int32)
    u = rng.random(m)
    states[0] = np.searchsorted(pi_cum, u[0])
    for t in tqdm(range(1, m), desc="sample_hmm_fast states"):
        states[t] = np.searchsorted(T_cum[:, states[t - 1]], u[t])

    data = []
    chunk = 2_000_000
    for n in range(N):
        O_cum = np.cumsum(hmm.O[n], axis=0)  # (D, K)
        obs = np.empty(m, dtype=np.int32)
        for start in range(0, m, chunk):
            stop = min(start + chunk, m)
            sl = states[start:stop]
            cdf = O_cum[:, sl]  # (D, b)
            u_obs = rng.random(stop - start)
            sym = np.sum(cdf < u_obs, axis=0, dtype=np.int32)
            obs[start:stop] = np.minimum(sym, D - 1)
        data.append(obs)

    if return_states:
        return data, states
    return data
