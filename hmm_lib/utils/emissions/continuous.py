"""
hmm_lib.utils.emissions.continuous
----------------------------------
Continuous Gaussian emissions → equal-width binning helpers.

Shared by noise sweeps, JPT-vs-samples, and noise-recovery experiments.
Ground-truth discrete ``O`` / JPTs should always use **clean** ``σ_sig``;
observations may use ``σ_eff = √(σ_sig² + σ_n²)``.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def continuous_means(K: int) -> np.ndarray:
    """State means at ``(k + 1/2) / K`` on [0, 1] (spacing ``1/K``)."""
    return (np.arange(K) + 0.5) / K


def default_signal_std(K: int) -> float:
    """σ_sig ≈ half the mean spacing ``1/K``."""
    return 1.0 / (2.0 * K)


def state_signal_stds(
    K: int,
    base_std: float,
    max_rel: float = 0.20,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Per-state emission stds: ``base_std * (1 + δ_k)`` with δ evenly in
    ``[-max_rel, max_rel]``, then randomly shuffled.
    """
    if K == 1:
        return np.array([base_std], dtype=float)
    deltas = np.linspace(-max_rel, max_rel, K)
    if rng is None:
        rng = np.random.default_rng()
    deltas = rng.permutation(deltas)
    return base_std * (1.0 + deltas)


def bin_edges(
    mus: np.ndarray,
    signal_std: float | np.ndarray,
    D: int,
    n_sigma: float = 3.75,
) -> np.ndarray:
    """Equal-width bins with modest outer padding around the means."""
    sig = float(np.max(np.asarray(signal_std, dtype=float)))
    pad = n_sigma * sig
    lo = float(np.min(mus)) - pad
    hi = float(np.max(mus)) + pad
    return np.linspace(lo, hi, D + 1)


def gaussian_bin_probs(mu: float, sigma: float, edges: np.ndarray) -> np.ndarray:
    """P(bin) from truncated Gaussian CDFs on ``edges``, renormalised."""
    sigma = max(float(sigma), 1e-15)
    cdf = norm.cdf(edges, loc=mu, scale=sigma)
    probs = np.diff(cdf)
    probs = np.maximum(probs, 0.0)
    s = probs.sum()
    if s <= 0:
        probs[:] = 1.0 / len(probs)
    else:
        probs /= s
    return probs


def emission_matrix_from_gaussians(
    mus: np.ndarray,
    sigma: float | np.ndarray,
    edges: np.ndarray,
) -> np.ndarray:
    """Build ``(D, K)`` column-stochastic ``O`` by binning ``N(μ_k, σ_k²)``."""
    D = len(edges) - 1
    K = len(mus)
    sigmas = np.broadcast_to(np.asarray(sigma, dtype=float), (K,))
    O = np.zeros((D, K))
    for k, mu in enumerate(mus):
        O[:, k] = gaussian_bin_probs(float(mu), float(sigmas[k]), edges)
    return O


def sample_continuous_then_bin(
    states: np.ndarray,
    mus: np.ndarray,
    sigma_eff: float | np.ndarray,
    edges: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample ``y_t | x_t ~ N(μ, σ²)``, clip to the bin support, digitise.

    Fully vectorised over ``t``.
    """
    lo, hi = float(edges[0]), float(edges[-1])
    sigmas = np.broadcast_to(np.asarray(sigma_eff, dtype=float), (len(mus),))
    mu_t = mus[states]
    sig_t = sigmas[states]
    y = rng.normal(loc=mu_t, scale=np.maximum(sig_t, 1e-15))
    y = np.clip(y, lo, np.nextafter(hi, lo))
    return np.digitize(y, edges[1:-1], right=False).astype(np.int32)


def sample_continuous(
    states: np.ndarray,
    mus: np.ndarray,
    sigma_eff: float | np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Continuous observations only (no binning) — for preprocess experiments."""
    sigmas = np.broadcast_to(np.asarray(sigma_eff, dtype=float), (len(mus),))
    return rng.normal(
        loc=mus[states],
        scale=np.maximum(sigmas[states], 1e-15),
    )


def bin_continuous(y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Digitise a continuous series onto ``edges``."""
    lo, hi = float(edges[0]), float(edges[-1])
    y = np.clip(y, lo, np.nextafter(hi, lo))
    return np.digitize(y, edges[1:-1], right=False).astype(np.int32)


def effective_std(
    signal_std: float | np.ndarray, noise_std: float,
) -> np.ndarray:
    """√(σ_sig² + σ_n²), broadcasting over per-state σ_sig."""
    sig = np.asarray(signal_std, dtype=float)
    return np.sqrt(sig ** 2 + float(noise_std) ** 2)


def snr_power(signal_std: float, noise_std: float) -> float:
    """Power SNR ``σ_sig² / σ_n²``.  ``σ_n = 0`` → ``+∞``."""
    sn = float(noise_std)
    if sn <= 0.0:
        return float("inf")
    return (float(signal_std) / sn) ** 2


def noise_std_from_snr(signal_std: float, snr: float) -> float:
    """``σ_n = σ_sig / √SNR``.  Non-finite / non-positive SNR → 0."""
    if not np.isfinite(snr) or snr <= 0.0:
        return 0.0
    return float(signal_std) / float(np.sqrt(snr))
