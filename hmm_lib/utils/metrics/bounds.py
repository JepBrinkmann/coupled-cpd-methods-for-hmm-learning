"""
hmm_lib.utils.metrics.bounds
--------------------
Theoretical lower bounds on HMM parameter estimation error.

Revised bound based on parameter sweep results:

    C >= c0 * f_jpt * f_channel * f_cond * f_cp_degen

where:
    f_jpt      = D^3 / sqrt(m * gap)           [JPT noise, from LPW]
    f_channel  = 1 / sqrt(min(N, N*))           [channel gain, saturates]
    f_cond     = 1 / (1 - sigma^2)              [CPD conditioning]
    f_cp_degen = 1 / (1 - eps)^beta             [CP degeneracy at large eps]

Key revisions vs original:
  - N gain saturates at N* ~ K^2/D (empirically observed in sweep)
  - epsilon has a U-shaped effect: mixing improves with eps but CP
    degeneracy degrades at large eps; captured by f_cp_degen
  - K > ~6 triggers permutation alignment failure; bound becomes loose

References
----------
Levin, Peres & Wilmer (2009)  — mixing time / variance scaling
Paulin (2015)                 — concentration inequalities
Cheema et al. (2017)          — CPD perturbation analysis
Parameter sweeps (this work)  — empirical corrections
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field

from hmm_lib.utils.metrics.scoring import spectral_gap, FitResult


# ---------------------------------------------------------------------------
# Individual bound factors
# ---------------------------------------------------------------------------

def factor_jpt_noise(m: int, D: int, gap: float) -> float:
    """
    JPT estimation noise factor (from LPW Theorem 12.19):

        f_jpt = D^3 / sqrt(m * gap)

    Relative Frobenius error on JPT times D^{3/2} (the D^{-3/2} norm
    of P_true cancels with the D^3 in the numerator of the absolute bound).
    Confirmed linear in D^3, slope -1/2 in m by parameter sweeps.
    """
    if gap <= 0 or m <= 0:
        return np.inf
    return D**3 / np.sqrt(m * gap)


def factor_channel_gain(N: int, K: int, D: int) -> float:
    """
    Channel averaging gain — saturates at N* ~ K^2 / D.

        f_N = 1 / sqrt(min(N, N*))

    Original 1/sqrt(N) prediction does not hold: empirically (Image 1,
    sweep vs N) the error flattens after N ~ 10-15 for K=4, D=15.
    T has K(K-1) free parameters; each channel adds K^2 constraints.
    Saturation occurs when noise on T is already small relative to signal,
    approximately at N* = max(1, K^2 / D).

    Parameters
    ----------
    N : number of channels
    K : number of states
    D : alphabet size
    """
    N_star = max(1, K**2 / D)
    return 1.0 / np.sqrt(min(N, N_star))


def factor_emission_conditioning(sigma_overlap: float) -> float:
    """
    CPD conditioning factor from emission overlap:

        f_cond = 1 / (1 - sigma^2)

    Confirmed by sweep vs emission spread (Image 2): dominant factor
    for spread < 1.5, error drops sharply as sigma decreases.

    sigma = mean off-diagonal cosine similarity of O columns.
    """
    s2 = float(np.clip(sigma_overlap, 0.0, 1.0 - 1e-9)) ** 2
    return 1.0 / (1.0 - s2)


def factor_cp_degeneracy(epsilon: float, beta: float = 1.5) -> float:
    """
    CP degeneracy factor at large epsilon (uniform transition regime).

    When T approaches a uniform matrix (eps -> 1), columns of the CPD
    factor matrices A and C become nearly collinear, making the
    decomposition ill-conditioned even though mixing is fast.

        f_cp = 1 / (1 - eps)^beta

    Empirically (Image 4, sweep vs eps): error has a U-shape minimum
    around eps ~ 0.05-0.1. The upturn at large eps starts around eps~0.3
    and is captured by this factor. beta ~ 1.5 fits the observed slope.

    Parameters
    ----------
    epsilon : diagonal dominance of T (0 = identity, 1 = fully random)
    beta    : exponent controlling upturn severity (default 1.5)
    """
    eps_clipped = float(np.clip(epsilon, 0.0, 1.0 - 1e-9))
    return 1.0 / max((1.0 - eps_clipped) ** beta, 1e-15)


def factor_mixing(K: int, epsilon: float) -> float:
    """
    Mixing structure factor: sqrt(K / epsilon).
    Absorbed into f_jpt when gap is computed directly from T.
    Provided separately for sensitivity analysis.
    """
    if epsilon <= 0:
        return np.inf
    return np.sqrt(K / epsilon)


def emission_overlap_metric(O: np.ndarray) -> float:
    """
    Mean off-diagonal cosine similarity of emission matrix columns.

    Let ``G`` be the ``K×K`` matrix of column cosine similarities
    (diagonal is always 1). Then

    ```
    score = (sum(G) - K) / (K * (K - 1))
          = mean_{k ≠ k'} cos(O_{:k}, O_{:k'})
    ```

    in ``[0, 1]`` for nonnegative emission columns (usual PMFs):

    - ``0`` — mutually orthogonal columns (no overlap)
    - ``1`` — all columns identical (complete overlap; includes the
      all-uniform case)

    The denominator is ``K(K-1)`` (number of off-diagonal entries), not
    ``K``; dividing only by ``K`` would leave the score in ``[0, K-1]``.

    Absolute value is taken for safety if signed columns appear. Used in
    ``factor_emission_conditioning``.
    """
    K = O.shape[1]
    if K < 2:
        return 0.0
    norms = np.linalg.norm(O, axis=0)
    norms = np.where(norms < 1e-15, 1.0, norms)
    O_norm = O / norms[np.newaxis, :]
    gram = O_norm.T @ O_norm
    mask = ~np.eye(K, dtype=bool)
    return float(np.abs(gram[mask]).mean())


def emission_overlap_matrix(O: np.ndarray) -> np.ndarray:
    """Full K x K cosine similarity matrix of O columns."""
    norms = np.linalg.norm(O, axis=0)
    norms = np.where(norms < 1e-15, 1.0, norms)
    O_norm = O / norms[np.newaxis, :]
    return O_norm.T @ O_norm


def overlap_norm_metric(O: np.ndarray) -> float:
    """
    Frobenius off-diagonal overlap, scaled to ``[0, 1]``.

    ```
    score = ||G - I||_F / sqrt(K * (K - 1))
          = sqrt( sum_{k ≠ k'} G_{kk'}^2 / (K*(K-1)) )
    ```

    Same endpoints as ``emission_overlap_metric`` (0 = orthogonal, 1 =
    identical columns), but quadratic in the cosines so large pairwise
    overlaps are penalised more. Prefer ``emission_overlap_metric`` for a
    simple average-cosine “difficulty” dial.
    """
    K = O.shape[1]
    if K < 2:
        return 0.0
    G = emission_overlap_matrix(O)
    off_diag = G - np.eye(K)
    return float(np.linalg.norm(off_diag.ravel())) / np.sqrt(K * (K - 1))


# Alias matching the notebook / tutorial naming.
emission_overlap_score = emission_overlap_metric


def channel_saturation_point(K: int, D: int) -> float:
    """
    Estimated N* where channel gain saturates.

        N* = max(1, K^2 / D)

    Above N*, adding more channels does not improve T estimation because
    the per-channel noise on T is already smaller than the signal.
    """
    return max(1.0, K**2 / D)


# ---------------------------------------------------------------------------
# Composite bound
# ---------------------------------------------------------------------------

@dataclass
class BoundComponents:
    """
    All individual factors and the composite bound value.

    Attributes
    ----------
    f_jpt      : JPT noise factor  D^3 / sqrt(m * gap)
    f_channel  : channel gain      1 / sqrt(min(N, N*))
    f_cond     : CPD conditioning  1 / (1 - sigma^2)
    f_cp_degen : CP degeneracy     1 / (1 - eps)^beta
    f_mix      : mixing structure  sqrt(K / eps)
    sigma      : mean emission overlap
    gap        : spectral gap of T
    N_star     : channel saturation point
    bound      : composite lower bound estimate
    constant   : the c0 prefactor used
    """
    f_jpt:      float
    f_channel:  float
    f_cond:     float
    f_cp_degen: float
    f_mix:      float
    sigma:      float
    gap:        float
    N_star:     float
    bound:      float
    constant:   float
    K:   int   = 0
    D:   int   = 0
    N:   int   = 0
    m:   int   = 0
    eps: float = 0.0
    beta: float = 1.5

    def __str__(self) -> str:
        N_eff = min(self.N, self.N_star)
        lines = [
            "=" * 56,
            "  Theoretical HMM Error Lower Bound (revised)",
            "=" * 56,
            f"  Parameters:  K={self.K}, D={self.D}, N={self.N}",
            f"               m={self.m:.2e}, eps={self.eps:.4f}",
            f"  Spectral gap:          {self.gap:.4f}",
            f"  Emission overlap σ:    {self.sigma:.4f}",
            f"  Channel sat. N*:       {self.N_star:.1f}  (effective N = {N_eff:.1f})",
            "-" * 56,
            f"  f_jpt   D³/√(m·gap):     {self.f_jpt:.4e}",
            f"  f_chan  1/√min(N,N*):     {self.f_channel:.4f}",
            f"  f_cond  1/(1-σ²):         {self.f_cond:.4f}",
            f"  f_cpd   1/(1-ε)^β:        {self.f_cp_degen:.4f}  (β={self.beta})",
            "-" * 56,
            f"  Composite bound:  {self.bound:.4e}",
            f"  (constant c0 = {self.constant:.2e})",
            "=" * 56,
        ]
        return "\n".join(lines)


def compute_bound(
    hmm,
    m: int,
    epsilon: Optional[float] = None,
    beta: float = 1.5,
    constant: float = 1.0,
    use_empirical_gap: bool = True,
) -> BoundComponents:
    """
    Compute the composite theoretical lower bound on HMM estimation error.

        bound = c0 * f_jpt * f_channel * f_cond * f_cp_degen

    Parameters
    ----------
    hmm     : HMM object
    m       : sequence length
    epsilon : diagonal dominance (if None, estimated from gap * K)
    beta    : CP degeneracy exponent (default 1.5, fit from eps sweep)
    constant : c0 proportionality constant (calibrate empirically)
    use_empirical_gap : compute gap from T eigenvalues (recommended)
    """
    K, D, N = hmm.K, hmm.D, hmm.N

    gap = spectral_gap(hmm.T) if use_empirical_gap else (epsilon or 0.1) / K
    eps_used = epsilon if epsilon is not None else float(np.clip(gap * K, 0, 1.0))

    sigmas = [emission_overlap_metric(hmm.O[n]) for n in range(N)]
    sigma_mean = float(np.mean(sigmas))

    N_star = channel_saturation_point(K, D)

    f_jpt     = factor_jpt_noise(m, D, gap)
    f_channel = factor_channel_gain(N, K, D)
    f_cond    = factor_emission_conditioning(sigma_mean)
    f_cp_degen = factor_cp_degeneracy(eps_used, beta)
    f_mix     = factor_mixing(K, eps_used)

    bound = constant * f_jpt * f_channel * f_cond * f_cp_degen

    return BoundComponents(
        f_jpt=f_jpt, f_channel=f_channel, f_cond=f_cond,
        f_cp_degen=f_cp_degen, f_mix=f_mix,
        sigma=sigma_mean, gap=gap, N_star=N_star,
        bound=bound, constant=constant,
        K=K, D=D, N=N, m=m, eps=eps_used, beta=beta,
    )


# ---------------------------------------------------------------------------
# Efficiency ratio
# ---------------------------------------------------------------------------

def efficiency_ratio(achieved_error: float, bound: BoundComponents) -> float:
    """
    eta = C_achieved / bound.
    eta ~ 1: near-optimal. eta >> 1: room for improvement.
    Use calibrate_constant first for meaningful absolute interpretation.
    """
    if bound.bound <= 0:
        return np.inf
    return achieved_error / bound.bound


def compare_to_bound(
    hmm,
    m: int,
    results: Dict[str, "FitResult"],
    constant: float = 1.0,
    beta: float = 1.5,
) -> Dict[str, Dict]:
    """
    Compare each solver's error to the theoretical bound.
    Returns dict: method -> {error_T, error_O, error_total, bound, eta_*}
    """
    from hmm_lib.utils.metrics.scoring import hmm_error

    bc = compute_bound(hmm, m, constant=constant, beta=beta)
    out = {}
    for name, result in results.items():
        err = hmm_error(hmm, result)
        out[name] = {
            'error_T':     err['T'],
            'error_O':     err['O'],
            'error_total': err['total'],
            'bound':       bc.bound,
            'eta_T':       efficiency_ratio(err['T'],     bc),
            'eta_O':       efficiency_ratio(err['O'],     bc),
            'eta_total':   efficiency_ratio(err['total'], bc),
            'components':  bc,
        }
    return out


# ---------------------------------------------------------------------------
# Sensitivity: bound as function of one swept parameter
# ---------------------------------------------------------------------------

def bound_vs_parameter(
    hmm,
    param: str,
    values: np.ndarray,
    m: int,
    beta: float = 1.5,
    constant: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the theoretical bound as one parameter is swept.

    Parameters
    ----------
    param : one of 'm', 'D', 'N', 'K', 'eps', 'sigma'
    values : array of values to sweep
    """
    K, D, N = hmm.K, hmm.D, hmm.N
    gap   = spectral_gap(hmm.T)
    eps   = float(np.clip(gap * K, 0, 1.0))
    sigma = float(np.mean([emission_overlap_metric(hmm.O[n]) for n in range(N)]))

    bounds = []
    for v in values:
        v = float(v)

        if param == 'm':
            fj = factor_jpt_noise(int(v), D, gap)
            fc = factor_channel_gain(N, K, D)
            fd = factor_emission_conditioning(sigma)
            fp = factor_cp_degeneracy(eps, beta)

        elif param == 'D':
            fj = factor_jpt_noise(m, int(v), gap)
            fc = factor_channel_gain(N, K, int(v))
            fd = factor_emission_conditioning(sigma)
            fp = factor_cp_degeneracy(eps, beta)

        elif param == 'N':
            fj = factor_jpt_noise(m, D, gap)
            fc = factor_channel_gain(int(v), K, D)
            fd = factor_emission_conditioning(sigma)
            fp = factor_cp_degeneracy(eps, beta)

        elif param == 'K':
            new_gap = eps / v  # gap ~ eps/K
            fj = factor_jpt_noise(m, D, new_gap)
            fc = factor_channel_gain(N, int(v), D)
            fd = factor_emission_conditioning(sigma)
            fp = factor_cp_degeneracy(eps, beta)

        elif param == 'eps':
            new_gap = v / K
            fj = factor_jpt_noise(m, D, new_gap)
            fc = factor_channel_gain(N, K, D)
            fd = factor_emission_conditioning(sigma)
            fp = factor_cp_degeneracy(v, beta)

        elif param == 'sigma':
            fj = factor_jpt_noise(m, D, gap)
            fc = factor_channel_gain(N, K, D)
            fd = factor_emission_conditioning(v)
            fp = factor_cp_degeneracy(eps, beta)

        else:
            raise ValueError(f"Unknown param '{param}'")

        bounds.append(constant * fj * fc * fd * fp)

    return values, np.array(bounds)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate_constant(
    hmm,
    m: int,
    achieved_errors: List[float],
    percentile: float = 10.0,
    beta: float = 1.5,
) -> float:
    """
    Estimate c0 so that bound = percentile-th achieved error.
    Use the 10th percentile (near-best runs) for a tight bound.
    """
    bc_unit = compute_bound(hmm, m, constant=1.0, beta=beta)
    target = np.percentile(achieved_errors, percentile)
    if bc_unit.bound <= 0:
        return 1.0
    return target / bc_unit.bound


# ---------------------------------------------------------------------------
# Factor decomposition of observed error (diagnostic)
# ---------------------------------------------------------------------------

def decompose_error(
    hmm,
    m: int,
    achieved_error: float,
    beta: float = 1.5,
) -> Dict[str, float]:
    """
    Express achieved_error as the product of known factors and a residual.

    This inverts the bound to tell you which factor is the dominant
    bottleneck. The residual (what's left after dividing by all known
    factors) represents algorithmic inefficiency or miscalibration.

    Returns dict of factor values and the residual.
    """
    K, D, N = hmm.K, hmm.D, hmm.N
    gap = spectral_gap(hmm.T)
    eps = float(np.clip(gap * K, 0, 1.0))
    sigma = float(np.mean([emission_overlap_metric(hmm.O[n]) for n in range(N)]))

    fj = factor_jpt_noise(m, D, gap)
    fc = factor_channel_gain(N, K, D)
    fd = factor_emission_conditioning(sigma)
    fp = factor_cp_degeneracy(eps, beta)

    product = fj * fc * fd * fp
    residual = achieved_error / product if product > 0 else np.inf

    return {
        'f_jpt':         fj,
        'f_channel':     fc,
        'f_cond':        fd,
        'f_cp_degen':    fp,
        'product':       product,
        'achieved':      achieved_error,
        'residual_c0':   residual,
        'dominant_factor': max(
            [('f_jpt', fj), ('f_channel', fc),
             ('f_cond', fd), ('f_cp_degen', fp)],
            key=lambda x: x[1]
        )[0],
    }


# ---------------------------------------------------------------------------
# Print utilities
# ---------------------------------------------------------------------------

def print_bound_table(comparison: Dict[str, Dict]) -> None:
    """Pretty-print bound comparison table."""
    if not comparison:
        return
    first = next(iter(comparison.values()))
    print(first['components'])
    print(f"\n  {'Method':<16} {'C_T':>8} {'C_O':>8} {'C_total':>10} "
          f"{'η_T':>8} {'η_O':>8} {'η_total':>10}")
    print("  " + "-" * 72)
    for name, d in comparison.items():
        print(
            f"  {name:<16} "
            f"{d['error_T']:>8.4f} {d['error_O']:>8.4f} "
            f"{d['error_total']:>10.4f} "
            f"{d['eta_T']:>8.2f} {d['eta_O']:>8.2f} "
            f"{d['eta_total']:>10.2f}"
        )
    print()


def print_decomposition(hmm, m: int, results: Dict[str, "FitResult"],
                         beta: float = 1.5) -> None:
    """
    For each method, print the factor decomposition showing which factor
    is the dominant bottleneck.
    """
    from hmm_lib.utils.metrics.scoring import hmm_error

    print("\n  Factor Decomposition of Error")
    print("  " + "=" * 70)
    for name, result in results.items():
        err = hmm_error(hmm, result)['total']
        dec = decompose_error(hmm, m, err, beta=beta)
        print(f"\n  {name}")
        print(f"    Achieved error:    {dec['achieved']:.4e}")
        print(f"    f_jpt:             {dec['f_jpt']:.4e}")
        print(f"    f_channel:         {dec['f_channel']:.4f}")
        print(f"    f_cond:            {dec['f_cond']:.4f}")
        print(f"    f_cp_degen:        {dec['f_cp_degen']:.4f}")
        print(f"    Known product:     {dec['product']:.4e}")
        print(f"    Residual c0:       {dec['residual_c0']:.4e}  "
              f"← algorithmic efficiency")
        print(f"    Dominant factor:   {dec['dominant_factor']}")
    print()
