"""
tests.analysis.benchmark_many_seeds
--------------------------
Run many independent trials of the CP-based solvers used in
``tests/demos/test_pipeline.py`` (Uncoupled, Coupled, Coupled_ALS_NNLS,
PINV_BCD, Structured_BCD) and report error and wall-clock time distributions.

Each trial:
  1. Draw one random HMM from a seed.
  2. Sample data and build JPTs once.
  3. Fit all four methods on the **same** JPTs (fair comparison).

Two modes (toggle via ``same_seed``):

  same_seed=False (default)
      Each trial uses seed + i -> a fresh random HMM and fresh JPTs.

  same_seed=True
      Every trial reuses the same seed (same HMM + JPTs).  Useful as a
      determinism sanity check.

Usage::

    python tests/analysis/benchmark_many_seeds.py --n-trials 100
    python tests/analysis/benchmark_many_seeds.py --same-seed

Large run::

    python tests/analysis/benchmark_many_seeds.py --n-trials 1000 --K 4 --D 15 --N 3 --m 100000
"""

from __future__ import annotations

import argparse
import os
import runpy
from typing import Dict, List

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np
from tqdm.auto import tqdm

from tests.common.sweep_common import (
    CP_METHODS,
    BW_METHOD,
    SWEEP_DEFAULT_D,
    SWEEP_DEFAULT_EMISSION_SPREAD,
    SWEEP_DEFAULT_M,
    SWEEP_DEFAULT_N,
    SWEEP_DEFAULT_EPSILON,
    SWEEP_DEFAULT_TOL,
    configure_matplotlib,
    cp_method_palette,
    default_plot_dir, default_output_dir,
    make_problem,
    trial_errors,
    add_bw_cli_args, bw_kwargs_from_args, with_optional_bw,
)

# Match tests/demos/test_pipeline.py solver defaults (CP block only).
PIPELINE_MAX_ITER = 500
PIPELINE_HARD_INIT = "random"
PIPELINE_HARD_INIT_EPSILON = 0.1
PIPELINE_HARD_LAMBDA_T = 0.0
PIPELINE_ALIGN_SIGNAL = "T"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-trials", type=int, default=1000)
    p.add_argument(
        "--same-seed", action="store_true",
        help="Use the same seed for every trial (determinism check).",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Base seed (used directly if --same-seed, else as offset).",
    )
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=SWEEP_DEFAULT_D)
    p.add_argument("--N", type=int, default=SWEEP_DEFAULT_N)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=SWEEP_DEFAULT_EPSILON)
    p.add_argument(
        "--emission-spread", type=float, default=SWEEP_DEFAULT_EMISSION_SPREAD,
    )
    p.add_argument(
        "--max-iter", type=int, default=PIPELINE_MAX_ITER,
        help=f"Max BCD/ALS iterations (test_pipeline default: {PIPELINE_MAX_ITER}).",
    )
    p.add_argument("--tol", type=float, default=SWEEP_DEFAULT_TOL)
    p.add_argument(
        "--hard-init",
        choices=["identity_perturbed", "random"],
        default=PIPELINE_HARD_INIT,
    )
    p.add_argument(
        "--hard-init-epsilon", type=float, default=PIPELINE_HARD_INIT_EPSILON,
    )
    p.add_argument(
        "--hard-lambda-T", type=float, default=PIPELINE_HARD_LAMBDA_T,
        dest="hard_lambda_T",
    )
    p.add_argument(
        "--align-signal", choices=["T"], default=PIPELINE_ALIGN_SIGNAL,
        dest="align_signal",
    )
    p.add_argument(
        "--perm-method", choices=["brute", "hungarian", "qap", "spectral"], default=None,
        dest="perm_method",
    )
    p.add_argument("--no-plot", action="store_true")
    p.add_argument(
        "--no-progress", action="store_true",
        help="Disable the tqdm progress bar.",
    )
    p.add_argument("--output-dir", type=str, default=None)
    add_bw_cli_args(p)
    return p.parse_args()


def run(args: argparse.Namespace) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    if args.same_seed:
        seeds = [args.seed] * args.n_trials
    else:
        seeds = [args.seed + i for i in range(args.n_trials)]

    if args.perm_method is None:
        from tests.common.sweep_common import default_perm_method
        perm_method = default_perm_method(args.K)
    else:
        perm_method = args.perm_method

    methods = with_optional_bw(CP_METHODS, args.include_bw)
    bw_kw = bw_kwargs_from_args(args)

    errors: Dict[str, List[float]] = {m: [] for m in methods}
    elapsed: Dict[str, List[float]] = {m: [] for m in methods}

    bar = tqdm(
        seeds,
        desc=f"benchmark[K={args.K},D={args.D},N={args.N},m={args.m}]",
        unit="trial",
        disable=args.no_progress,
        leave=True,
    )
    for s in bar:
        # One HMM + one JPT set per trial; all solvers see the same jpts/data.
        hmm, jpts, data, _jpt = make_problem(
            K=args.K, D=args.D, N=args.N, m=args.m,
            epsilon=args.epsilon, emission_spread=args.emission_spread,
            seed=s,
        )
        trials = trial_errors(
            hmm, jpts, seed=s,
            max_iter=args.max_iter,
            tol=args.tol,
            perm_method=perm_method,
            hard_lambda_T=args.hard_lambda_T,
            hard_init=args.hard_init,
            hard_init_epsilon=args.hard_init_epsilon,
            hard_warm_start=False,
            align_signal=args.align_signal,
            data=data,
            **bw_kw,
        )
        for tr in trials:
            errors[tr.method].append(tr.total_err)
            elapsed[tr.method].append(tr.elapsed_s)
        running = {m: float(np.mean(errors[m])) for m in methods}
        bar.set_postfix_str(
            "  ".join(f"{m[0]}={running[m]:.3f}" for m in methods),
            refresh=False,
        )
    bar.close()

    return (
        {m: np.asarray(errors[m]) for m in methods},
        {m: np.asarray(elapsed[m]) for m in methods},
    )


def report(args, errors, elapsed) -> None:
    print()
    print("=" * 78)
    print(
        f"  Results over {args.n_trials} trials"
        + ("  (same seed each trial)" if args.same_seed else "")
    )
    print("=" * 78)
    header = (
        f"{'method':>22s} | {'mean':>8s}  {'median':>8s}  {'std':>8s}  "
        f"{'min':>8s}  {'max':>8s} | {'mean t (s)':>10s}  {'med t (s)':>10s}"
    )
    print(header)
    print("-" * len(header))
    for m in errors:
        e = errors[m]
        t = elapsed[m]
        print(
            f"{m:>22s} | {e.mean():>8.4f}  {np.median(e):>8.4f}  {e.std():>8.4f}  "
            f"{e.min():>8.4f}  {e.max():>8.4f} | {t.mean():>10.3f}  "
            f"{np.median(t):>10.3f}"
        )


def _short_method_label(method: str) -> str:
    """Compact axis labels for multi-method figures."""
    return {
        "Uncoupled": "Unc",
        "Coupled": "Coup",
        "Coupled_ALS_NNLS": "ALS+NNLS",
        "PINV_BCD": "Pinv",
        "Structured_BCD": "Struct",
        "BW_multistream": "BW",
    }.get(method, method)


def _plot_metric_side(
    fig,
    gs,
    *,
    box_col: int,
    hist_col: int,
    values: Dict[str, np.ndarray],
    palette: Dict[str, str],
    box_ylabel: str,
    box_title: str,
    hist_title: str,
    xlabel: str,
    log_x: bool,
    log_box_y: bool,
) -> None:
    import matplotlib.pyplot as plt

    methods = tuple(values.keys())
    n_methods = len(methods)
    ax_box = fig.add_subplot(gs[:, box_col])
    hist_axes: List = []
    for i in range(n_methods):
        share = hist_axes[0] if hist_axes else None
        ax = fig.add_subplot(gs[i, hist_col], sharex=share)
        hist_axes.append(ax)

    data = [values[m] for m in methods]
    bp = ax_box.boxplot(
        data,
        tick_labels=[_short_method_label(m) for m in methods],
        showfliers=True,
        patch_artist=True,
    )
    for patch, m in zip(bp["boxes"], methods):
        from hmm_lib.utils.plot.style import pale_color
        patch.set_facecolor(pale_color(palette[m], mix=0.55))
        patch.set_alpha(0.78)
        patch.set_edgecolor(palette[m])
    for elt in ("whiskers", "caps", "medians"):
        for line in bp[elt]:
            line.set_color("black")
    # Method markers on top of boxes (colourblind cue).
    from hmm_lib.utils.plot.style import method_marker
    for i, m in enumerate(methods):
        vals = np.asarray(values[m], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        jitter = (np.linspace(-0.12, 0.12, min(vals.size, 40))
                  if vals.size > 1 else np.zeros(1))
        # Subsample for readability if many seeds.
        if vals.size > 40:
            idx = np.linspace(0, vals.size - 1, 40).astype(int)
            vals = vals[idx]
        ax_box.plot(
            np.full(vals.size, i + 1) + jitter, vals,
            linestyle="none", marker=method_marker(m, i), markersize=4.5,
            color=palette[m], alpha=0.75, markeredgecolor="white",
            markeredgewidth=0.4, zorder=3,
        )
    if log_box_y:
        ax_box.set_yscale("log")
    ax_box.set_ylabel(box_ylabel)
    ax_box.set_title(box_title, fontsize=11, fontweight="bold")
    ax_box.grid(True, alpha=0.3, which="both")

    series = [values[m] for m in methods]
    if log_x:
        pos = [s[s > 0] for s in series]
        lo = max(min(s.min() for s in pos if len(s) > 0), 1e-6)
        hi = max(s.max() for s in pos if len(s) > 0) + 1e-12
        bins = np.geomspace(lo, hi, 40)
        plot_series = pos
    else:
        lo = min(s.min() for s in series)
        hi = max(s.max() for s in series)
        bins = np.linspace(lo, hi, 40)
        plot_series = series

    for ax, m, s in zip(hist_axes, methods, plot_series):
        color = palette[m]
        ax.hist(
            s, bins=bins, histtype="stepfilled",
            color=color, alpha=0.55, edgecolor=color, linewidth=0.8,
        )
        med = float(np.median(s))
        ax.axvline(
            med, color=color, ls="--", lw=1.4, alpha=0.9,
            label=f"median = {med:.3g}",
        )
        if log_x:
            ax.set_xscale("log")
        ax.set_ylabel(_short_method_label(m), color=color, fontweight="bold", fontsize=9)
        ax.tick_params(axis="y", colors=color)
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(framealpha=0.9, loc="upper right", fontsize=8)

    for ax in hist_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    hist_axes[-1].set_xlabel(xlabel)
    hist_axes[0].set_title(hist_title, fontsize=11, fontweight="bold")


def plot(
    args,
    errors: Dict[str, np.ndarray],
    elapsed: Dict[str, np.ndarray],
    save_path: str | None,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    methods = tuple(errors.keys())
    palette = cp_method_palette(include_bw=BW_METHOD in methods)
    n = len(methods)

    # Side-by-side: [error box | error hists]  [time box | time hists]
    fig = plt.figure(figsize=(18, 10), constrained_layout=True)
    gs = GridSpec(
        nrows=n,
        ncols=4,
        width_ratios=[1.0, 1.4, 1.0, 1.4],
        wspace=0.28,
        hspace=0.14,
        figure=fig,
    )

    _plot_metric_side(
        fig, gs, box_col=0, hist_col=1, values=errors, palette=palette,
        box_ylabel="Total HMM error",
        box_title="Error distribution",
        hist_title="Per-method error histograms",
        xlabel="Total HMM error",
        log_x=True,
        log_box_y=True,
    )
    _plot_metric_side(
        fig, gs, box_col=2, hist_col=3, values=elapsed, palette=palette,
        box_ylabel="Wall time (s)",
        box_title="Time distribution",
        hist_title="Per-method time histograms",
        xlabel="Wall time (s)",
        log_x=False,
        log_box_y=False,
    )

    suffix = "same-seed" if args.same_seed else "diff-seed"
    fig.suptitle(
        f"CP benchmark ({', '.join(methods)}), {args.n_trials} trials, "
        f"K={args.K} D={args.D} N={args.N} m={args.m} "
        f"eps={args.epsilon} spread={args.emission_spread} ({suffix})",
        fontsize=11,
    )

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved {save_path}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    output_dir = args.output_dir or default_plot_dir("analysis")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Running {args.n_trials} trials  (same_seed={args.same_seed})")
    methods = with_optional_bw(CP_METHODS, args.include_bw)
    print(f"  Methods: {', '.join(methods)}")
    print(f"  K={args.K} D={args.D} N={args.N} m={args.m}  "
          f"epsilon={args.epsilon}  emission_spread={args.emission_spread}")
    print(f"  max_iter={args.max_iter}  hard_init={args.hard_init}  "
          f"lambda_T={args.hard_lambda_T}  align={args.align_signal}")
    if args.include_bw:
        print(f"  BW: max_iter={args.bw_max_iter}  "
              f"max_samples={args.bw_max_samples or 'full m'}")
    errors, elapsed = run(args)
    report(args, errors, elapsed)

    if not args.no_plot:
        suffix = "same_seed" if args.same_seed else "diff_seed"
        plot(
            args, errors, elapsed,
            save_path=os.path.join(
                output_dir, f"benchmark_{args.n_trials}_{suffix}.png",
            ),
        )


if __name__ == "__main__":
    main()
