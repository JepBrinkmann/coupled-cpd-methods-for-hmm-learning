"""
tests.analysis.jpt_noise_recovery
---------------------------------
Can we get closer to the **clean** JPT when we only see noisy continuous
observations?

Additive noise flattens / uniformises empirical JPTs (bad for CPD).  This
script compares:

  * **tensor post-process** (sharpen / threshold / CP-project) applied to
    the empirical JPT from noisy binned data;
  * **data pre-process** (TV / median / Wiener / k-means snap) on the
    continuous series, then bin → JPT.

Protocol matches ``jpt_vs_samples`` / ``sweep_noise``: score vs clean
``P_true`` (σ_sig only); data use σ_eff = √(σ_sig²+σ_n²).

Usage::

    python -m tests.analysis.jpt_noise_recovery
    python -m tests.analysis.jpt_noise_recovery --m 2000000 --snr-values 0.01 0.1 1 10 100
"""

from __future__ import annotations

import argparse
import os
import runpy
from typing import Callable, Dict, List, Tuple

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np
from tqdm.auto import tqdm

from hmm_lib import HMM
from hmm_lib.core.jpt import JPTBuilder
from hmm_lib.utils.emissions.continuous import (
    bin_continuous,
    bin_edges,
    continuous_means,
    default_signal_std,
    effective_std,
    emission_matrix_from_gaussians,
    noise_std_from_snr,
    sample_continuous,
    snr_power,
)
from hmm_lib.utils.jpt.sharpen import (
    background_subtract,
    cp_project,
    power_sharpen,
    soft_threshold,
)
from hmm_lib.utils.emissions.denoise import (
    estimate_noise_std_mad,
    median_filter_1d,
    mmse_blend,
    soft_gaussian_posterior_mean,
    tv_denoise_1d,
    wiener_filter_1d,
)
from hmm_lib.utils.plot.style import series_style

from tests.analysis.jpt_vs_samples import (
    DEFAULT_SNR_VALUES,
    sample_states,
)
from tests.common.sweep_common import configure_matplotlib, default_plot_dir, default_output_dir


# ---------------------------------------------------------------------------
# Method registries (display name → callable)
# ---------------------------------------------------------------------------

def _tensor_methods(K: int, rng: np.random.Generator) -> Dict[str, Callable]:
    # Noise flattens JPTs; these restore peakedness (opposite of smoothing).
    return {
        "raw emp": lambda P: P,
        "power γ=1.5": lambda P: power_sharpen(P, gamma=1.5),
        "bg-sub": lambda P: background_subtract(P, level_frac=1.0),
        "thresh 2%": lambda P: soft_threshold(P, frac_of_max=0.02),
        f"CP-proj K={K}": lambda P: cp_project(P, K=K, n_iter=25, rng=rng),
    }


def _data_methods(
    K: int,
    signal_std: float,
    noise_std: float,
    rng: np.random.Generator,
) -> Dict[str, Callable]:
    """
    Each map: continuous y → denoised continuous y.

    Hard snaps (median / full TV / k-means) turn soft Gaussian emissions into
    near-delta spikes and *increase* distance to clean soft ``P_true``.
    Prefer partial / MMSE blends that aim to remove only additive ``σ_n``.
    """
    sig = float(signal_std)
    sn = float(noise_std)

    def _mmse_tv(y):
        # Blind TV intensity from MAD; MMSE-blend with known σ_sig, σ_n.
        mad = estimate_noise_std_mad(y)
        y_tv = tv_denoise_1d(y, lam=0.25 * mad, n_iter=60)
        return mmse_blend(y, y_tv, signal_std=sig, noise_std=sn)

    def _oracle_wiener(y):
        # Use only additive noise variance (not σ_eff) when known.
        return wiener_filter_1d(y, noise_std=sn if sn > 0 else None, mysize=5)

    def _soft_gmm_mmse(y):
        y_soft = soft_gaussian_posterior_mean(
            y, K=K, signal_std=sig, noise_std=sn, n_iter=20, rng=rng,
        )
        return mmse_blend(y, y_soft, signal_std=sig, noise_std=sn)

    return {
        "raw emp": lambda y: y,
        "Wiener(σ_n)": _oracle_wiener,
        "MMSE+TV": _mmse_tv,
        "MMSE+softGMM": _soft_gmm_mmse,
        # Ablation: hard median (expected to hurt vs soft P_true).
        "median (ablate)": lambda y: median_filter_1d(y, window=5),
    }


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--m", type=float, default=1_000_000,
                   help="Sequence length for empirical JPTs.")
    p.add_argument("--snr-values", type=float, nargs="+", default=None,
                   help="Power-SNR grid (default: same as jpt_vs_samples).")
    p.add_argument("--signal-std", type=float, default=None)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-trials", type=int, default=3)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def rel_err(P_hat: np.ndarray, P_true: np.ndarray, denom: float) -> float:
    return float(np.linalg.norm(P_hat - P_true)) / denom


def run(args: argparse.Namespace) -> Tuple[np.ndarray, dict, dict]:
    if args.signal_std is None:
        args.signal_std = default_signal_std(args.K)
    snr_grid = (
        list(args.snr_values) if args.snr_values is not None
        else list(DEFAULT_SNR_VALUES)
    )
    # Include noiseless for reference.
    snr_axis = [float("inf")] + [float(s) for s in snr_grid]
    noise_stds = [noise_std_from_snr(args.signal_std, s) for s in snr_axis]

    mus = continuous_means(args.K)
    edges = bin_edges(mus, args.signal_std, D=args.D)
    O_clean = emission_matrix_from_gaussians(mus, args.signal_std, edges)

    m = int(args.m)
    # Fixed name lists (SNR-dependent data methods share the same keys).
    tensor_names = list(_tensor_methods(args.K, np.random.default_rng(0)).keys())
    data_names = list(
        _data_methods(args.K, args.signal_std, 0.0, np.random.default_rng(0)).keys()
    )

    # results[method][snr_idx, trial]
    n_snr = len(snr_axis)
    tensor_err = {
        name: np.full((n_snr, args.n_trials), np.nan) for name in tensor_names
    }
    data_err = {
        name: np.full((n_snr, args.n_trials), np.nan) for name in data_names
    }

    bar = tqdm(
        total=args.n_trials * n_snr,
        desc="jpt_noise_recovery",
        unit="combo",
    )
    for t in range(args.n_trials):
        rng = np.random.default_rng(args.seed + t)
        hmm = HMM.random(
            K=args.K, D=max(args.D, 2), N=1,
            epsilon=args.epsilon, emission_spread=args.emission_spread,
            rng=rng,
        )
        T, pi = hmm.T, hmm.pi
        P_true = JPTBuilder.from_OTpi(O_clean, T, pi).P
        denom = max(float(np.linalg.norm(P_true)), 1e-15)
        states = sample_states(T, pi, m, rng)

        t_methods = _tensor_methods(args.K, np.random.default_rng(args.seed + 1000 + t))

        for i, (snr, noise_std) in enumerate(zip(snr_axis, noise_stds)):
            rng_n = np.random.default_rng(rng.integers(0, 2**31 - 1))
            sigma_eff = effective_std(args.signal_std, noise_std)
            y = sample_continuous(states, mus, sigma_eff, rng_n)

            # --- tensor path: bin first, then post-process P ---
            obs_raw = bin_continuous(y, edges)
            P_emp = JPTBuilder.from_observations(obs_raw, D=args.D).P
            for name, fn in t_methods.items():
                P_hat = fn(P_emp.copy())
                tensor_err[name][i, t] = rel_err(P_hat, P_true, denom)

            # --- data path: preprocess y (SNR-aware), then bin → P ---
            d_methods = _data_methods(
                args.K, args.signal_std, float(noise_std),
                np.random.default_rng(args.seed + 2000 + t + i),
            )
            for name, fn in d_methods.items():
                y_hat = fn(y.copy())
                obs = bin_continuous(y_hat, edges)
                P_hat = JPTBuilder.from_observations(obs, D=args.D).P
                data_err[name][i, t] = rel_err(P_hat, P_true, denom)

            bar.set_postfix_str(
                f"trial={t+1} SNR="
                + ("∞" if not np.isfinite(snr) else f"{snr:g}"),
                refresh=False,
            )
            bar.update(1)
    bar.close()

    # Keep ∞ at index 0 for tables / hlines; finite SNRs follow.
    snr_axis_arr = np.asarray(snr_axis, dtype=float)
    return snr_axis_arr, tensor_err, data_err


def _plot_panel(ax, snr_axis, err_dict, *, title: str) -> None:
    """
    Plot finite-SNR curves only.

    A **single** horizontal line marks the noiseless raw-empirical error at
    this ``m`` (sampling floor vs clean ``P_true``).  Per-method noiseless
    markers are omitted — those mix sampling error with method bias and are
    easy to misread as multiple physical barriers.
    """
    snr_axis = np.asarray(snr_axis, dtype=float)
    finite = np.isfinite(snr_axis)
    snr_x = snr_axis[finite]
    names = list(err_dict.keys())

    # Sampling floor: raw emp at σ_n = 0 (finite m).
    raw = err_dict.get("raw emp")
    y_floor = None
    if raw is not None and np.any(~finite):
        y_floor = float(np.nanmean(np.nanmean(raw, axis=1)[~finite]))

    for i, name in enumerate(names):
        color, marker, _ls = series_style(i)
        arr = err_dict[name]
        mean = np.nanmean(arr, axis=1)

        ax.plot(
            snr_x, mean[finite], "-" + marker, color=color, lw=1.8, ms=6.0,
            mec="white", mew=0.7, label=name,
        )
        if arr.shape[1] > 1:
            std = np.nanstd(arr, axis=1)
            ax.fill_between(
                snr_x,
                (mean - std)[finite],
                (mean + std)[finite],
                color=color, alpha=0.12,
            )

    if y_floor is not None and np.isfinite(y_floor):
        ax.axhline(
            y_floor, color="0.25", ls="--", lw=1.6, alpha=0.9, zorder=2,
            label=r"noiseless raw emp (this $m$)",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"SNR $=\sigma_{\mathrm{sig}}^2/\sigma_n^2$")
    ax.set_ylabel(
        r"$\|\widehat{\underline{\mathbf{P}}} - {}^{\infty}\underline{\mathbf{P}}\|_F"
        r" / \|{}^{\infty}\underline{\mathbf{P}}\|_F$"
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(framealpha=0.9, fontsize=8, loc="best")


def plot(
    snr_axis, tensor_err, data_err, args, save_path: str | None,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    _plot_panel(
        axes[0], snr_axis, tensor_err,
        title="Tensor post-process (bin → sharpen P)",
    )
    _plot_panel(
        axes[1], snr_axis, data_err,
        title="Data pre-process (denoise y → bin → P)",
    )
    fig.suptitle(
        f"Recovering clean JPT from noisy data  "
        f"(K={args.K}, D={args.D}, m={int(args.m):,}, "
        f"$\\sigma_{{\\mathrm{{sig}}}}={args.signal_std:g}$, "
        f"trials={args.n_trials})",
        fontsize=12, fontweight="bold",
    )
    fig.text(
        0.5, 0.01,
        r"${}^{\infty}\underline{\mathbf{P}}$ from clean $\sigma_{\mathrm{sig}}$ only.  "
        r"Dashed line = noiseless raw emp at this $m$ (sampling floor); "
        r"not a per-method noiseless score.",
        ha="center", fontsize=8, style="italic", color="0.3",
    )
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved {save_path}")
    plt.close(fig)


def print_table(snr_axis, err_dict, label: str) -> None:
    print()
    print("=" * 78)
    print(f"  {label}  (mean normalised error vs clean P_true)")
    print("=" * 78)
    snr_axis = np.asarray(snr_axis, dtype=float)
    snr_hdr = [
        "∞" if not np.isfinite(s) else f"{s:g}" for s in snr_axis
    ]
    header = f"{'method':>16s} | " + " ".join(f"{h:>10s}" for h in snr_hdr)
    print(header)
    print("-" * len(header))
    for name, arr in err_dict.items():
        mean = np.nanmean(arr, axis=1)
        row = f"{name:>16s} | " + " ".join(f"{e:>10.3e}" for e in mean)
        print(row)


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    out_dir = args.output_dir or default_plot_dir("analysis")
    os.makedirs(out_dir, exist_ok=True)

    snr_axis, tensor_err, data_err = run(args)
    print_table(snr_axis, tensor_err, "Tensor post-process")
    print_table(snr_axis, data_err, "Data pre-process")

    # Quick win summary at mid SNR (1.0) if present.
    mid = None
    for i, s in enumerate(snr_axis):
        if np.isfinite(s) and abs(float(s) - 1.0) < 1e-12:
            mid = i
            break
    if mid is not None:
        print()
        print("At SNR=1 (vs raw emp):")
        raw_t = float(np.nanmean(tensor_err["raw emp"][mid]))
        for name, arr in tensor_err.items():
            if name == "raw emp":
                continue
            v = float(np.nanmean(arr[mid]))
            print(f"  tensor {name:>14s}: {v:.4e}  ({100*(raw_t-v)/raw_t:+.1f}% vs raw)")
        raw_d = float(np.nanmean(data_err["raw emp"][mid]))
        for name, arr in data_err.items():
            if name == "raw emp":
                continue
            v = float(np.nanmean(arr[mid]))
            print(f"  data   {name:>14s}: {v:.4e}  ({100*(raw_d-v)/raw_d:+.1f}% vs raw)")

    if not args.no_plot:
        plot(
            snr_axis, tensor_err, data_err, args,
            save_path=os.path.join(out_dir, "jpt_noise_recovery.png"),
        )


if __name__ == "__main__":
    main()
