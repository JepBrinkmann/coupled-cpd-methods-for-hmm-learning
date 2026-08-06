"""
hmm_lib.core.jpt
----------------
Joint Probability Tensor (JPT) construction from observed sequences.

A third-order JPT P has entries:

    P[a, b, c] = P(y_{t-1} = a,  y_t = b,  y_{t+1} = c)

estimated empirically as the normalised count of consecutive triplets
(y_{t-1}, y_t, y_{t+1}) in a length-m sequence, or computed analytically
from HMM parameters or CPD factors.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from tqdm import tqdm
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from hmm_lib.core.hmm import HMM


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class JPTKind(Enum):
    """How a JPT was obtained."""
    EMPIRICAL = "empirical"
    ANALYTICAL = "analytical"


# ---------------------------------------------------------------------------
# JPT dataclass
# ---------------------------------------------------------------------------

@dataclass
class JPT:
    """
    Joint Probability Tensor for one observation channel.

    Attributes
    ----------
    P : np.ndarray, shape (D, D, D)
        Third-order joint distribution or count tensor.
    kind : JPTKind
        Whether ``P`` was sampled from data or computed analytically.
    m : int, optional
        Sequence length used for empirical estimation (if known).
    """

    P: np.ndarray
    kind: JPTKind = JPTKind.EMPIRICAL
    m: Optional[int] = None

    def __post_init__(self):
        if self.P.ndim != 3 or self.P.shape[0] != self.P.shape[1] != self.P.shape[2]:
            raise ValueError(
                f"JPT tensor must be cubic (D, D, D); got shape {self.P.shape}"
            )

    @property
    def D(self) -> int:
        return self.P.shape[0]

    @property
    def total(self) -> float:
        return float(self.P.sum())

    def unfold(self, mode: int) -> np.ndarray:
        """Mode-n matricisation of ``P`` (see :func:`unfold`)."""
        return unfold(self.P, mode)

    def __repr__(self) -> str:
        return (
            f"JPT(D={self.D}, kind={self.kind.value}, "
            f"sum={self.total:.6f}, m={self.m})"
        )


@dataclass
class CrossChannelPairs:
    """
    Same-time pairwise joints across observation channels.

    ``M[n, n', a, b] ≈ P(Y_t^{(n)}=a, Y_t^{(n')}=b)``.  The diagonal
    ``n = n'`` is unused (left as zeros).  Off-diagonal blocks satisfy
    ``M[n', n] = M[n, n'].T`` for empirical counts from the same sequences.
    """

    M: np.ndarray
    kind: JPTKind = JPTKind.EMPIRICAL
    m: Optional[int] = None

    def __post_init__(self):
        if self.M.ndim != 4:
            raise ValueError(
                f"CrossChannelPairs.M must be (N, N, D, D); got {self.M.shape}"
            )
        N1, N2, D1, D2 = self.M.shape
        if N1 != N2 or D1 != D2:
            raise ValueError(
                f"CrossChannelPairs.M must be square in channels and alphabet; "
                f"got {self.M.shape}"
            )

    @property
    def N(self) -> int:
        return int(self.M.shape[0])

    @property
    def D(self) -> int:
        return int(self.M.shape[2])

    def pair(self, n: int, n_prime: int) -> np.ndarray:
        """Return the ``D×D`` matrix ``M^{(n,n')}``."""
        return self.M[n, n_prime]

    def unique_upper(self) -> List[tuple[int, int, np.ndarray]]:
        """``(n, n', M)`` for ``0 ≤ n < n' < N`` (``½ N(N−1)`` unique pairs)."""
        out: List[tuple[int, int, np.ndarray]] = []
        for n in range(self.N):
            for np_ in range(n + 1, self.N):
                out.append((n, np_, self.M[n, np_]))
        return out

    def __repr__(self) -> str:
        return (
            f"CrossChannelPairs(N={self.N}, D={self.D}, "
            f"kind={self.kind.value}, m={self.m})"
        )


# ---------------------------------------------------------------------------
# Multivariate collection
# ---------------------------------------------------------------------------

@dataclass
class JPTSet:
    """
    Collection of N channel JPTs (one per observation channel).

    Attributes
    ----------
    jpts : list of JPT
        Per-channel joint probability tensors.
    m : int, optional
        Shared sequence length when JPTs are empirical.
    """

    jpts: List[JPT] = field(default_factory=list)
    m: Optional[int] = None

    def __post_init__(self):
        if self.jpts and not all(j.D == self.jpts[0].D for j in self.jpts):
            raise ValueError("All channel JPTs must share the same alphabet size D")

    @property
    def N(self) -> int:
        return len(self.jpts)

    @property
    def D(self) -> int:
        return self.jpts[0].D if self.jpts else 0

    def arrays(self) -> List[np.ndarray]:
        return [j.P for j in self.jpts]

    def stacked(self) -> np.ndarray:
        return np.stack(self.arrays(), axis=0)

    def sample(
        self,
        obs: List[np.ndarray],
        D: int,
        normalise: bool = True,
    ) -> "JPTSet":
        """
        Replace each channel JPT with an empirical estimate from ``obs``.

        Parameters
        ----------
        obs : list of N arrays, each shape (m,)
            Discrete observations per channel.
        D : int
            Alphabet size.
        normalise : bool
            If True, each JPT sums to 1; otherwise return raw counts.

        Returns
        -------
        self
            Updated in place (for chaining).
        """
        if len(obs) != self.N:
            raise ValueError(
                f"Expected {self.N} observation sequences, got {len(obs)}"
            )
        for n, o in enumerate(obs):
            self.jpts[n] = JPTBuilder.from_observations(o, D=D, normalise=normalise)
        if obs:
            self.m = len(obs[0])
        return self

    def __repr__(self) -> str:
        return f"JPTSet(N={self.N}, D={self.D}, m={self.m})"


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------

class JPTBuilder:
    """
    Factory for building :class:`JPT` and :class:`JPTSet` objects.

    All construction methods are static so the builder carries no state.
    """

    @staticmethod
    def sample_jpt(
        obs: np.ndarray,
        D: int,
        normalise: bool = True,
    ) -> np.ndarray:
        """Build a D×D×D empirical JPT tensor from a 1-D observation sequence."""
        m = len(obs)
        if m < 3:
            raise ValueError(f"Sequence length {m} is too short; need at least 3.")

        P = np.zeros((D, D, D), dtype=np.float64)

        a = obs[:-2].astype(int)   # y_{t-1}
        b = obs[1:-1].astype(int)  # y_t
        c = obs[2:].astype(int)    # y_{t+1}

        flat_idx = a * D * D + b * D + c
        np.add.at(P.ravel(), flat_idx, 1.0)

        if normalise:
            total = P.sum()
            if total > 0:
                P /= total

        return P

    @staticmethod
    def _reconstruct_from_factors(
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        lam: np.ndarray,
    ) -> np.ndarray:
        """
        Rank-K CP reconstruction with per-component weights:

            P[a, b, c] = sum_k lam[k] A[a, k] B[b, k] C[c, k]
        """
        K = A.shape[1]
        P = np.zeros((A.shape[0], B.shape[0], C.shape[0]), dtype=np.float64)
        for k in range(K):
            P += lam[k] * np.einsum("i,j,l->ijl", A[:, k], B[:, k], C[:, k])
        return P

    @staticmethod
    def _factors_from_OTpi(
        O: np.ndarray,
        T: np.ndarray,
        pi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        CPD factors ``(A, B, C, lam)`` for one HMM channel (Form 2).

        Assumes ``X_{t-1} ∼ π``.  Then middle-state weights are
        ``lam = Tπ = P(X_t)``, and

            A = O diag(π) Tᵀ diag(Tπ)⁻¹
            B = O,  C = O T.

        Under stationarity (``Tπ = π``) this recovers ``lam = π``.
        """
        pi = np.asarray(pi, dtype=np.float64)
        Tpi = T @ pi
        inv = np.diag(1.0 / np.where(Tpi > 1e-15, Tpi, 1e-15))
        A = O @ np.diag(pi) @ T.T @ inv
        B = O
        C = O @ T
        return A, B, C, Tpi

    @staticmethod
    def sample_cross_channel_pairs(
        obs: List[np.ndarray],
        D: int,
        normalise: bool = True,
    ) -> np.ndarray:
        """
        Empirical same-time pairwise joints, shape ``(N, N, D, D)``.

        ``M[n, n', a, b]`` counts ``(y_t^{(n)}=a, y_t^{(n')}=b)`` over
        ``t``.  Diagonal blocks are left as zeros.  Lower triangle is the
        transpose of the upper triangle.
        """
        N = len(obs)
        if N < 2:
            raise ValueError("cross-channel pairs need at least 2 channels")
        m = len(obs[0])
        for n, o in enumerate(obs):
            if len(o) != m:
                raise ValueError(
                    f"channel lengths differ: channel 0 has {m}, "
                    f"channel {n} has {len(o)}"
                )
        M = np.zeros((N, N, D, D), dtype=np.float64)
        seqs = [np.asarray(o, dtype=int) for o in obs]
        for n in range(N):
            for np_ in range(n + 1, N):
                flat = seqs[n] * D + seqs[np_]
                counts = np.bincount(flat, minlength=D * D).astype(np.float64)
                block = counts.reshape(D, D)
                if normalise:
                    total = block.sum()
                    if total > 0:
                        block = block / total
                M[n, np_] = block
                M[np_, n] = block.T
        return M

    @staticmethod
    def cross_channel_pairs(
        obs: List[np.ndarray],
        D: Optional[int] = None,
        normalise: bool = True,
    ) -> CrossChannelPairs:
        """
        Build :class:`CrossChannelPairs` from synchronized discrete sequences.

        Parameters
        ----------
        obs : list of N arrays, each shape (m,)
            Integer observations in ``[0, D-1]``, aligned in time.
        D : int, optional
            Alphabet size.  Inferred as ``max(all obs) + 1`` when omitted.
        normalise : bool
            If True, each off-diagonal ``D×D`` block sums to 1.
        """
        if not obs:
            raise ValueError("obs must be a non-empty list of sequences")
        if D is None:
            D = int(max(int(np.max(o)) for o in obs)) + 1
        M = JPTBuilder.sample_cross_channel_pairs(obs, D=D, normalise=normalise)
        return CrossChannelPairs(
            M=M, kind=JPTKind.EMPIRICAL, m=len(obs[0]),
        )

    @staticmethod
    def analytical_cross_channel_pairs(
        O: List[np.ndarray],
        pi: np.ndarray,
    ) -> CrossChannelPairs:
        """
        Population same-time pairs under product emissions:

            M^{(n,n')} = O^{(n)} diag(π) (O^{(n')})ᵀ.
        """
        N = len(O)
        if N < 2:
            raise ValueError("cross-channel pairs need at least 2 channels")
        D = int(O[0].shape[0])
        pi = np.asarray(pi, dtype=np.float64).ravel()
        M = np.zeros((N, N, D, D), dtype=np.float64)
        for n in range(N):
            for np_ in range(n + 1, N):
                block = O[n] @ np.diag(pi) @ O[np_].T
                M[n, np_] = block
                M[np_, n] = block.T
        return CrossChannelPairs(M=M, kind=JPTKind.ANALYTICAL)

    @staticmethod
    def from_observations(
        obs: np.ndarray,
        D: Optional[int] = None,
        normalise: bool = True,
    ) -> JPT:
        """
        Empirical JPT from a discrete observation sequence.

        Parameters
        ----------
        obs : np.ndarray, shape (m,)
            Integer observations in ``[0, D-1]``.
        D : int, optional
            Alphabet size.  Inferred as ``max(obs) + 1`` when omitted.
        normalise : bool
            If True, divide by the total triplet count so ``P.sum() == 1``.
        """
        if D is None:
            D = int(obs.max()) + 1
        P = JPTBuilder.sample_jpt(obs, D, normalise)
        return JPT(P=P, kind=JPTKind.EMPIRICAL, m=len(obs))

    @staticmethod
    def from_OTpi(
        O: np.ndarray,
        T: np.ndarray,
        pi: np.ndarray,
    ) -> JPT:
        """
        Analytical JPT from HMM parameters for one channel.

        Computes the joint with ``X_{t-1} ∼ π`` via Form-2 factors and
        weights ``lam = Tπ`` (equals ``π`` under stationarity)::

            P[a, b, c] = sum_k (Tπ)[k] A[a,k] O[b,k] (OT)[c,k]
        """
        A, B, C, lam = JPTBuilder._factors_from_OTpi(O, T, pi)
        return JPTBuilder.from_factors(A, B, C, lam)

    @staticmethod
    def from_factors(
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        lam: np.ndarray,
    ) -> JPT:
        """
        Analytical JPT from weighted CPD factors.

        Parameters
        ----------
        A, B, C : np.ndarray, each (D, K)
            CP factor matrices for modes 1–3 (unweighted columns).
        lam : np.ndarray, shape (K,)
            Per-component weights:

                P[a, b, c] = sum_k lam[k] A[a, k] B[b, k] C[c, k].
        """
        P = JPTBuilder._reconstruct_from_factors(A, B, C, lam)
        return JPT(P=P, kind=JPTKind.ANALYTICAL)

    @staticmethod
    def from_hmm(hmm: "HMM", n: int = 0) -> JPT:
        """Analytical JPT for channel ``n`` of a multivariate HMM."""
        return JPTBuilder.from_OTpi(hmm.O[n], hmm.T, hmm.pi)

    @staticmethod
    def factors_from_OTpi(
        O: np.ndarray,
        T: np.ndarray,
        pi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """CPD factors ``(A, B, C, lam)`` for :meth:`from_OTpi` with ``lam = Tπ``."""
        return JPTBuilder._factors_from_OTpi(O, T, pi)

    @staticmethod
    def empirical_set(
        data: List[np.ndarray],
        D: int,
        normalise: bool = True,
    ) -> JPTSet:
        """Build one empirical JPT per channel from multivariate observations."""
        jpts = [
            JPTBuilder.from_observations(obs, D=D, normalise=normalise)
            for obs in tqdm(data, desc="JPT empirical_set")
        ]
        m = len(data[0]) if data else None
        return JPTSet(jpts=jpts, m=m)

    @staticmethod
    def analytical_set_from_hmm(hmm: "HMM") -> JPTSet:
        """Analytical JPT for every channel of a multivariate HMM."""
        return JPTSet(
            jpts=[JPTBuilder.from_hmm(hmm, n) for n in range(hmm.N)],
        )

    @staticmethod
    def analytical_set_from_OTpi(
        O: List[np.ndarray],
        T: np.ndarray,
        pi: np.ndarray,
    ) -> JPTSet:
        """Analytical JPTs for all channels from shared ``(T, pi)``."""
        return JPTSet(
            jpts=[JPTBuilder.from_OTpi(On, T, pi) for On in O],
        )

    @staticmethod
    def analytical_set_from_factors(
        A: List[np.ndarray],
        B: List[np.ndarray],
        C: List[np.ndarray],
        lam: np.ndarray | List[np.ndarray],
    ) -> JPTSet:
        """
        Analytical JPTs from per-channel weighted CPD factors.

        ``lam`` may be a single weight vector (broadcast to all channels) or
        one vector per channel.
        """
        N = len(A)
        lams = lam if isinstance(lam, list) else [lam] * N
        if len(lams) != N:
            raise ValueError(f"Expected {N} weight vectors, got {len(lams)}")
        return JPTSet(
            jpts=[
                JPTBuilder.from_factors(A[n], B[n], C[n], lams[n])
                for n in range(N)
            ],
        )


# ---------------------------------------------------------------------------
# Tensor utilities
# ---------------------------------------------------------------------------

def unfold(P: np.ndarray, mode: int) -> np.ndarray:
    """
    Mode-n matricisation of a 3-way tensor P of shape (D, D, D).

    Mode indexing follows the convention in Kolda & Bader (2009):
        mode=0 → rows are mode-1 fibres  (shape: D × D²)
        mode=1 → rows are mode-2 fibres
        mode=2 → rows are mode-3 fibres

    Parameters
    ----------
    P    : np.ndarray, shape (D, D, D)
    mode : int, 0, 1, or 2

    Returns
    -------
    P_n  : np.ndarray, shape (D, D²)
    """
    return np.reshape(
        np.moveaxis(P, mode, 0),
        (P.shape[mode], -1),
    )
