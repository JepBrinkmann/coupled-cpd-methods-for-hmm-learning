"""
tests.analysis.jpt_noise_tensors
--------------------------------
Gallery of JPT tensors under additive observation noise.

Rows (top→bottom): analytical true tensor, then empirical JPTs at decreasing
SNR.  Columns: emission PDFs | volumetric 3-D | mode-1 unfolding.

Protocol matches ``jpt_vs_samples`` / ``sweep_noise``: clean σ_sig for the
true law; observations use σ_eff = √(σ_sig² + σ_n²).  Gallery SNR grid is
chosen to show progressive flattening without the SNR=10^{-2} corner-clip
artefact.

Usage::

    python -m tests.analysis.jpt_noise_tensors
    python -m tests.analysis.jpt_noise_tensors --m 2000000 --D 30
    python -m tests.analysis.jpt_noise_tensors --snr-values 100 10 1 0.5 0.1
"""

from __future__ import annotations

import argparse
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np

from hmm_lib import HMM
from hmm_lib.core.jpt import JPTBuilder
from hmm_lib.utils.emissions.continuous import (
    bin_edges,
    continuous_means,
    default_signal_std,
    effective_std,
    emission_matrix_from_gaussians,
    noise_std_from_snr,
    sample_continuous_then_bin,
    state_signal_stds,
)
from hmm_lib.utils.plot.figures import plot_jpt_noise_gallery

from tests.analysis.jpt_vs_samples import format_snr_label, sample_states
from tests.common.sweep_common import configure_matplotlib, default_plot_dir, default_output_dir


# High → low SNR (omit 10^{-2}: clean-sized bins clip mass to corners).
# Decades + half-steps from 100 down to 0.1 (∞ always separate).
DEFAULT_SNR_VALUES: tuple[float, ...] = (
    1e2, 50.0, 1e1, 5.0, 1.0, 5e-1, 1e-1,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--m", type=float, default=1_000_000,
                   help="Sample length for empirical JPTs (default 1e6).")
    p.add_argument("--snr-values", type=float, nargs="+", default=None,
                   help="Power-SNR grid (default: 100 50 10 5 1 0.5 0.1). "
                        "Noiseless empirical row is always included.")
    p.add_argument("--noise-values", type=float, nargs="+", default=None,
                   help="Absolute σ_n values (overrides --snr-values).")
    p.add_argument("--signal-std", type=float, default=None)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=17,
                   help="RNG seed (default 17; avoids ordered-looking state layout).")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def build_gallery(
    args: argparse.Namespace,
) -> tuple[list[dict], list[np.ndarray]]:
    """
    Returns
    -------
    rows : list of dicts with keys ``kind``, ``snr``, ``P``
    emissions : aligned (D, K) matrices (clean O for true / noiseless;
        noisy O for lower SNR rows)
    """
    D = int(args.D)
    m = int(args.m)
    base_std = float(args.signal_std)
    rng = np.random.default_rng(args.seed)
    # Evenly spaced means, then a random state permutation so PDF peaks are
    # not artificially left→right in k-order (heights also shuffled).
    mus = continuous_means(args.K)
    sigmas = state_signal_stds(args.K, base_std, max_rel=0.20, rng=rng)
    perm = rng.permutation(args.K)
    mus = mus[perm]
    sigmas = sigmas[perm]
    edges = bin_edges(mus, sigmas, D=D)

    if args.noise_values is not None:
        noise_levels = [float(s) for s in args.noise_values]
        if not noise_levels or float(noise_levels[0]) != 0.0:
            noise_levels = [0.0] + [s for s in noise_levels if float(s) > 0.0]
        else:
            noise_levels = [0.0] + [s for s in noise_levels[1:] if float(s) > 0.0]
    else:
        snr_grid = (
            list(args.snr_values) if args.snr_values is not None
            else list(DEFAULT_SNR_VALUES)
        )
        noise_levels = [0.0] + [
            noise_std_from_snr(base_std, float(s)) for s in snr_grid
        ]

    base_hmm = HMM.random(
        K=args.K, D=max(D, 2), N=1,
        epsilon=min(args.epsilon, 0.05), emission_spread=args.emission_spread,
        rng=rng,
    )
    T = base_hmm.T
    pi = np.ones(args.K) / args.K
    states = sample_states(T, pi, m, rng)

    O_clean = emission_matrix_from_gaussians(mus, sigmas, edges)
    P_true = JPTBuilder.from_OTpi(O_clean, T, pi).P

    rows: list[dict] = [
        {"kind": "true", "snr": float("inf"), "P": P_true},
    ]
    emissions: list[np.ndarray] = [O_clean]
    print(
        f"  seed={args.seed}  state_perm={perm.tolist()}  "
        f"σ_sig={base_std:g} (±20% per state)  "
        f"μ_k={np.array2string(mus, precision=3)}  "
        f"σ_k={np.array2string(sigmas, precision=4)}  "
        f"peaks@bins={O_clean.argmax(0)}  "
        f"noise_levels={noise_levels}"
    )

    for noise_std in noise_levels:
        rng_n = np.random.default_rng(rng.integers(0, 2**31 - 1))
        sigma_eff = effective_std(sigmas, noise_std)
        O_n = emission_matrix_from_gaussians(mus, sigma_eff, edges)
        obs = sample_continuous_then_bin(states, mus, sigma_eff, edges, rng_n)
        P_emp = JPTBuilder.from_observations(obs, D=D).P
        snr = float("inf") if float(noise_std) <= 0.0 else (
            (base_std / float(noise_std)) ** 2
        )
        rows.append({"kind": "empirical", "snr": snr, "P": P_emp})
        emissions.append(O_n)
        peak = float(P_emp.max())
        mean = float(P_emp.mean())
        print(
            f"  Emp {format_snr_label(noise_std, base_std)}:  "
            f"max={peak:.3e}  max/mean={peak / max(mean, 1e-15):.1f}  "
            f"||P-P_true||_F={np.linalg.norm(P_emp - P_true):.3e}"
        )
    return rows, emissions


def main() -> None:
    args = parse_args()
    if args.signal_std is None:
        args.signal_std = default_signal_std(args.K)
    configure_matplotlib()
    out_dir = args.output_dir or default_plot_dir("analysis")
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "jpt_noise_tensors.png")

    print(
        f"Building JPT noise gallery "
        f"(K={args.K}, D={args.D}, m={int(args.m):,}, "
        f"σ_sig={args.signal_std:g}) ..."
    )
    rows, emissions = build_gallery(args)

    if args.no_plot:
        return

    fig = plot_jpt_noise_gallery(
        rows,
        emissions=emissions,
        title=(
            f"JPT under additive noise  "
            f"(K={args.K}, D={args.D}, m={int(args.m):,}, "
            f"$\\sigma_{{\\mathrm{{sig}}}}={args.signal_std:g}\\pm 20\\%$)"
        ),
        show=False,
        save_path=save_path,
    )
    print(f"  Saved {save_path}")
    import matplotlib.pyplot as plt
    plt.close(fig)


if __name__ == "__main__":
    main()
