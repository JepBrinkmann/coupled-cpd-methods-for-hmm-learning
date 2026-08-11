"""
Companion-parameter scaling for axis sweeps.

When one axis is swept with fixed ``K, D, m, N``, …, confounding effects appear
(e.g. ``K=9`` with ``D=30`` forces emission overlap; large ``D`` with fixed ``m``
makes JPTs sparse).  This module provides optional **scaled** companions so
overnight jobs can run both:

- **isolated** — only the swept axis changes (confounding visible).
- **scaled** — ``D``, ``m``, … adjust with the swept value (fairer regimes).

Reference mild point: ``K=4``, ``D=30``, ``m=1e6``, ``N=5`` (see
``SWEEP_DEFAULT_*`` in ``sweep_common``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

REF_K = 4
REF_D = 30
REF_M = 1_000_000
REF_N = 5

# Minimum emission bins per state target (overlap guard).
MIN_D_PER_K = 5.0
# JPT sampling-floor scaling: m ~ D^3 for comparable bin occupancy (see docs/theory/jpt.md).
M_D_EXPONENT = 3.0
# Mild extra sample growth with K (more states → more triple mass to estimate).
M_K_EXPONENT = 1.0
M_MAX = 50_000_000


def _clamp_m(m: int) -> int:
    return int(max(10_000, min(int(m), M_MAX)))


def scaled_D_for_K(K: int, D_ref: int = REF_D) -> int:
    """``D >= max(D_ref, MIN_D_PER_K * K)`` so high-K sweeps stay separable."""
    k = max(2, int(K))
    return max(int(D_ref), int(math.ceil(MIN_D_PER_K * k)))


def scaled_m_for_D(D: int, m_ref: int = REF_M, d_ref: int = REF_D) -> int:
    """``m ~ m_ref * (D/d_ref)^3`` — keep JPT bins from becoming too sparse."""
    d = max(2, int(D))
    ratio = d / float(max(2, d_ref))
    return _clamp_m(int(round(m_ref * ratio ** M_D_EXPONENT)))


def scaled_m_for_noise_ratio(
    var_ratio: float,
    m_ref: int = REF_M,
) -> int:
    """Higher noise (NSR) → more samples so empirical JPTs stay usable."""
    r = max(0.0, float(var_ratio))
    return _clamp_m(int(round(m_ref * (1.0 + r))))


def scaled_m_for_snr(snr: float, m_ref: int = REF_M) -> int:
    """SNR companion: ``m ~ m_ref * (1 + 1/SNR)`` (= NSR scaling)."""
    s = float(snr)
    if not math.isfinite(s) or s <= 0:
        return _clamp_m(int(m_ref))
    return scaled_m_for_noise_ratio(1.0 / s, m_ref)


def scaled_m_for_K(K: int, m_ref: int = REF_M, k_ref: int = REF_K) -> int:
    """Optional mild boost: ``m ~ m_ref * (K/k_ref)``."""
    k = max(2, int(K))
    ratio = k / float(max(2, k_ref))
    return _clamp_m(int(round(m_ref * ratio ** M_K_EXPONENT)))


def companion_overrides(
    override_param: str,
    value: Any,
    base_config: Dict[str, Any],
    *,
    profile: str = "scaled",
) -> Dict[str, Any]:
    """
    Return extra keys to merge into sweep ``cfg`` for ``profile='scaled'``.

    ``profile='none'`` returns {}.
    """
    if profile in ("none", "", "isolated"):
        return {}

    k_ref = int(base_config.get("K", REF_K))
    d_ref = int(base_config.get("D", REF_D))
    m_ref = int(base_config.get("m", REF_M))
    n_ref = int(base_config.get("N", REF_N))

    if override_param == "K":
        k = int(value)
        return {
            "D": scaled_D_for_K(k, d_ref),
            "m": scaled_m_for_K(k, m_ref, k_ref),
        }
    if override_param == "D":
        d = int(value)
        return {"m": scaled_m_for_D(d, m_ref, d_ref)}
    # N: keep per-channel m; cost is inherent to multichannel stress test.
    if override_param == "N":
        return {}
    if override_param == "m":
        return {}
    if override_param in ("epsilon", "emission_spread"):
        return {}
    if override_param in ("var_ratio", "noise", "noise_var_ratio"):
        return {"m": scaled_m_for_noise_ratio(float(value), m_ref)}
    if override_param in ("snr", "SNR"):
        return {"m": scaled_m_for_snr(float(value), m_ref)}
    return {}


def scaled_results_suffix(profile: str) -> str:
    """Filename tag for scaled companion runs."""
    if profile in ("none", "", "isolated"):
        return ""
    return "_scaled"


def describe_scaling(
    override_param: str,
    value: Any,
    base_config: Dict[str, Any],
) -> str:
    """One-line human summary for logs."""
    extra = companion_overrides(override_param, value, base_config, profile="scaled")
    if not extra:
        return "scaled: no companion changes"
    parts = [f"{k}={extra[k]}" for k in sorted(extra)]
    return "scaled companions: " + ", ".join(parts)
