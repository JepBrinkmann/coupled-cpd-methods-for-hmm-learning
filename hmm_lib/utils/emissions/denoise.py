"""
hmm_lib.utils.emissions.denoise
-------------------------
Pre-process **continuous** observation sequences before binning / JPT
construction.  Aimed at piecewise-constant HMM mean structure under
additive noise (edge-preserving denoisers, not Gaussian blur).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import medfilt, wiener


def estimate_noise_std_mad(y: np.ndarray) -> float:
    """
    Robust noise scale from first differences: ``MAD(Δy) / √2 / 0.6745``.
    """
    y = np.asarray(y, dtype=float)
    if y.size < 3:
        return float(np.std(y))
    d = np.diff(y)
    mad = float(np.median(np.abs(d - np.median(d))))
    return max(mad / (np.sqrt(2.0) * 0.6745), 1e-12)


def tv_denoise_1d(
    y: np.ndarray,
    lam: float,
    *,
    n_iter: int = 80,
) -> np.ndarray:
    """
    1-D total-variation denoising (ROF) via dual projected gradient.

    Favours piecewise-constant signals — a natural prior for discrete-HMM
    emission means observed in continuous noise.
    """
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    if n == 0 or lam <= 0:
        return y.copy()
    # Dual variable on differences (length n-1).
    p = np.zeros(n - 1, dtype=float)
    # Step size ≤ 1/L with L=4 for 1D discrete grad.
    tau = 0.25
    lam = float(lam)
    for _ in range(int(n_iter)):
        # x = y - div(p)  (div is negative difference of p with 0 boundaries)
        div = np.empty(n, dtype=float)
        div[0] = p[0]
        div[1:-1] = p[1:] - p[:-1]
        div[-1] = -p[-1]
        x = y - div
        # p ← proj_∞(p + τ ∇x)  with ‖p‖_∞ ≤ λ
        grad = np.diff(x)
        p = np.clip(p + tau * grad, -lam, lam)
    div = np.empty(n, dtype=float)
    div[0] = p[0]
    div[1:-1] = p[1:] - p[:-1]
    div[-1] = -p[-1]
    return y - div


def median_filter_1d(y: np.ndarray, window: int = 5) -> np.ndarray:
    """Odd-window running median (edge-preserving, robust)."""
    y = np.asarray(y, dtype=float).ravel()
    w = int(window)
    if w < 3:
        return y.copy()
    if w % 2 == 0:
        w += 1
    return medfilt(y, kernel_size=w).astype(float)


def wiener_filter_1d(
    y: np.ndarray,
    *,
    noise_std: Optional[float] = None,
    mysize: int = 5,
) -> np.ndarray:
    """
    Local Wiener filter (``scipy.signal.wiener``).

    If ``noise_std`` is None, estimate it with :func:`estimate_noise_std_mad`.
    """
    y = np.asarray(y, dtype=float).ravel()
    if noise_std is None:
        noise_var = estimate_noise_std_mad(y) ** 2
    else:
        noise_var = float(noise_std) ** 2
    w = int(mysize)
    if w % 2 == 0:
        w += 1
    out = wiener(y, mysize=w, noise=noise_var)
    return np.asarray(out, dtype=float)


def snap_to_kmeans(
    y: np.ndarray,
    K: int,
    *,
    n_iter: int = 30,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    1-D k-means: replace each sample by its cluster centre.

    Recovers a piecewise-constant series with at most ``K`` levels without
    knowing the state path (useful when emissions are well-separated).
    """
    y = np.asarray(y, dtype=float).ravel()
    K = int(K)
    if rng is None:
        rng = np.random.default_rng(0)
    if y.size == 0 or K <= 1:
        return np.full_like(y, float(np.mean(y)) if y.size else 0.0)

    # Init centres on quantiles.
    qs = np.linspace(0.0, 1.0, K + 2)[1:-1]
    centres = np.quantile(y, qs).astype(float)
    labels = np.zeros(y.size, dtype=np.int32)
    for _ in range(int(n_iter)):
        # Assign
        d2 = (y[:, None] - centres[None, :]) ** 2
        labels = np.argmin(d2, axis=1).astype(np.int32)
        # Update
        for k in range(K):
            mask = labels == k
            if np.any(mask):
                centres[k] = float(np.mean(y[mask]))
            else:
                centres[k] = float(y[rng.integers(0, y.size)])
    return centres[labels]


def mmse_blend(
    y: np.ndarray,
    y_clean_est: np.ndarray,
    *,
    signal_std: float,
    noise_std: float,
) -> np.ndarray:
    """
    Scalar MMSE blend toward a clean estimate under additive Gaussian noise::

        ŷ = (σ_sig² y + σ_n² ŷ_clean) / (σ_sig² + σ_n²)

    Leaves residual variance ≈ σ_sig² when ``ŷ_clean`` is the true mean
    path — matching soft Gaussian emissions rather than hard delta spikes.
    ``noise_std=0`` → returns ``y`` unchanged.
    """
    y = np.asarray(y, dtype=float).ravel()
    yc = np.asarray(y_clean_est, dtype=float).ravel()
    sig2 = float(signal_std) ** 2
    n2 = float(noise_std) ** 2
    if n2 <= 0.0:
        return y.copy()
    den = sig2 + n2
    return (sig2 * y + n2 * yc) / den


def soft_gaussian_posterior_mean(
    y: np.ndarray,
    K: int,
    *,
    signal_std: float,
    noise_std: float,
    n_iter: int = 20,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Fit a 1-D ``K``-Gaussian mixture (means only; shared σ_eff), then replace
    each ``y_t`` by the posterior mean ``Σ_k r_{tk} μ_k``.

    Soft assignments avoid hard snaps.  Combine with :func:`mmse_blend` if
    you want residual emission width ``σ_sig``.
    """
    y = np.asarray(y, dtype=float).ravel()
    if rng is None:
        rng = np.random.default_rng(0)
    K = int(K)
    if y.size == 0 or K <= 1:
        return np.full_like(y, float(np.mean(y)) if y.size else 0.0)

    sigma = max(float(np.sqrt(signal_std ** 2 + noise_std ** 2)), 1e-12)
    qs = np.linspace(0.0, 1.0, K + 2)[1:-1]
    mus = np.quantile(y, qs).astype(float)
    log_prior = -np.log(K)
    for _ in range(int(n_iter)):
        # log N(y; μ_k, σ²) + log π
        log_lik = (
            -0.5 * ((y[:, None] - mus[None, :]) / sigma) ** 2
            - np.log(sigma)
            - 0.5 * np.log(2.0 * np.pi)
            + log_prior
        )
        log_lik -= log_lik.max(axis=1, keepdims=True)
        r = np.exp(log_lik)
        r /= np.maximum(r.sum(axis=1, keepdims=True), 1e-300)
        nk = r.sum(axis=0)
        for k in range(K):
            if nk[k] > 1e-8:
                mus[k] = float(np.dot(r[:, k], y) / nk[k])
            else:
                mus[k] = float(y[rng.integers(0, y.size)])
    log_lik = (
        -0.5 * ((y[:, None] - mus[None, :]) / sigma) ** 2
        - np.log(sigma)
        - 0.5 * np.log(2.0 * np.pi)
        + log_prior
    )
    log_lik -= log_lik.max(axis=1, keepdims=True)
    r = np.exp(log_lik)
    r /= np.maximum(r.sum(axis=1, keepdims=True), 1e-300)
    return r @ mus


# Registry for experiments / CLI.
OBS_METHODS = {
    "tv": lambda y, **kw: tv_denoise_1d(
        y, lam=kw.get("lam", 0.05), n_iter=int(kw.get("n_iter", 80)),
    ),
    "median": lambda y, **kw: median_filter_1d(
        y, window=int(kw.get("window", 5)),
    ),
    "wiener": lambda y, **kw: wiener_filter_1d(
        y, noise_std=kw.get("noise_std"), mysize=int(kw.get("mysize", 5)),
    ),
    "kmeans": lambda y, **kw: snap_to_kmeans(
        y, K=int(kw["K"]), n_iter=int(kw.get("n_iter", 30)),
        rng=kw.get("rng"),
    ),
    "mmse_tv": lambda y, **kw: mmse_blend(
        y,
        tv_denoise_1d(
            y,
            lam=kw.get("lam", 0.35 * estimate_noise_std_mad(y)),
            n_iter=int(kw.get("n_iter", 80)),
        ),
        signal_std=float(kw["signal_std"]),
        noise_std=float(kw.get("noise_std", 0.0)),
    ),
    "soft_gmm": lambda y, **kw: mmse_blend(
        y,
        soft_gaussian_posterior_mean(
            y,
            K=int(kw["K"]),
            signal_std=float(kw["signal_std"]),
            noise_std=float(kw.get("noise_std", 0.0)),
            n_iter=int(kw.get("n_iter", 20)),
            rng=kw.get("rng"),
        ),
        signal_std=float(kw["signal_std"]),
        noise_std=float(kw.get("noise_std", 0.0)),
    ),
}
