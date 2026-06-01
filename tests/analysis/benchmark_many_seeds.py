"""
tests.analysis.benchmark_many_seeds
--------------------------
Run many independent trials of the four CP-based solvers (Uncoupled,
Coupled, HardCoupled, StructuredHardCoupled) and report the distribution
of the total HMM reconstruction error.

Two modes (toggle via ``same_seed``):

  same_seed=False (default)
      Each trial uses a fresh seed -> a fresh random HMM.  This measures
      how the methods behave on the population of random HMMs of the
      chosen (K, D, N, m, epsilon, emission_spread).

  same_seed=True
      All trials use the same seed and therefore the same HMM and the
      same sampled data.  Useful to sanity-check determinism: every CP
      method should give exactly the same number every trial.

Usage::

    python -m tests.analysis.benchmark_many_seeds --n-trials 1000
    python -m tests.analysis.benchmark_many_seeds --same-seed

Large run (1000 distinct-seed trials)::

    python -m tests.analysis.benchmark_many_seeds --n-trials 1000 --K 4 --D 15 --N 3 --m 100000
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
    CP_METHODS, SWEEP_DEFAULT_D, SWEEP_DEFAULT_EMISSION_SPREAD,
    SWEEP_DEFAULT_M, SWEEP_DEFAULT_MAX_ITER, SWEEP_DEFAULT_N,
    SWEEP_DEFAULT_EPSILON, SWEEP_DEFAULT_TOL,
    configure_matplotlib, cp_method_palette, default_output_dir,
    make_problem, trial_errors,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-trials", type=int, default=1000)
    p.add_argument("--same-seed", action="store_true",
                   help="Use the same seed for every trial (determinism check).")
    p.add_argument("--seed", type=int, default=42,
                   help="Base seed (used directly if --same-seed, else as offset).")
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=SWEEP_DEFAULT_D)
    p.add_argument("--N", type=int, default=SWEEP_DEFAULT_N)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=SWEEP_DEFAULT_EPSILON)
    p.add_argument("--emission-spread", type=float, default=SWEEP_DEFAULT_EMISSION_SPREAD)
    p.add_argument("--max-iter", type=int, default=SWEEP_DEFAULT_MAX_ITER)
    p.add_argument("--tol", type=float, default=SWEEP_DEFAULT_TOL)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-progress", action="store_true",
                   help="Disable the tqdm progress bar.")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def run(args: argparse.Namespace) -> Dict[str, np.ndarray]:
    if args.same_seed:
        seeds = [args.seed] * args.n_trials
    else:
        seeds = [args.seed + i for i in range(args.n_trials)]

    errors: Dict[str, List[float]] = {m: [] for m in CP_METHODS}
    elapsed: Dict[str, List[float]] = {m: [] for m in CP_METHODS}

    bar = tqdm(
        seeds,
        desc=f"benchmark[K={args.K},D={args.D},N={args.N},m={args.m}]",
        unit="trial",
        disable=getattr(args, "no_progress", False),
        leave=True,
    )
    for s in bar:
        hmm, jpts = make_problem(
            K=args.K, D=args.D, N=args.N, m=args.m,
            epsilon=args.epsilon, emission_spread=args.emission_spread,
            seed=s,
        )
        trials = trial_errors(
            hmm, jpts, seed=s,
            max_iter=args.max_iter, tol=args.tol,
        )
        for tr in trials:
            errors[tr.method].append(tr.total_err)
            elapsed[tr.method].append(tr.elapsed_s)
        running = {m: float(np.mean(errors[m])) for m in CP_METHODS}
        bar.set_postfix_str(
            "  ".join(f"{m[0]}={running[m]:.3f}" for m in CP_METHODS),
            refresh=False,
        )
    bar.close()

    return {m: np.asarray(errors[m]) for m in CP_METHODS}, {
        m: np.asarray(elapsed[m]) for m in CP_METHODS
    }


def report(args, errors, elapsed) -> None:
    print()
    print("=" * 78)
    print(f"  Results over {args.n_trials} trials"
          + ("  (same seed each trial)" if args.same_seed else ""))
    print("=" * 78)
    header = f"{'method':>12s} | {'mean':>8s}  {'median':>8s}  {'std':>8s}  " \
             f"{'min':>8s}  {'max':>8s} | {'mean t (s)':>10s}"
    print(header)
    print("-" * len(header))
    for m in CP_METHODS:
        e = errors[m]
        t = elapsed[m]
        print(
            f"{m:>12s} | {e.mean():>8.4f}  {np.median(e):>8.4f}  {e.std():>8.4f}  "
            f"{e.min():>8.4f}  {e.max():>8.4f} | {t.mean():>10.3f}"
        )


def plot(args, errors, save_path: str | None) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    palette = cp_method_palette()

    # Layout: box plot on the left (1/3 width), stacked histograms per method
    # on the right (2/3 width), sharing an x-axis so the bins line up.
    # constrained_layout copes with gridspec + sharex; tight_layout doesn't.
    fig = plt.figure(figsize=(15, 6), constrained_layout=True)
    gs = GridSpec(
        nrows=len(CP_METHODS), ncols=3,
        width_ratios=[1, 1, 1],
        hspace=0.10, wspace=0.30,
        figure=fig,
    )
    ax_box = fig.add_subplot(gs[:, 0])
    hist_axes = []
    for i in range(len(CP_METHODS)):
        share = hist_axes[0] if hist_axes else None
        ax = fig.add_subplot(gs[i, 1:], sharex=share)
        hist_axes.append(ax)

    # ---- Left: box plot of all three methods ----
    data = [errors[m] for m in CP_METHODS]
    bp = ax_box.boxplot(
        data, tick_labels=list(CP_METHODS),
        showfliers=True, patch_artist=True,
    )
    for patch, m in zip(bp["boxes"], CP_METHODS):
        patch.set_facecolor(palette[m])
        patch.set_alpha(0.5)
        patch.set_edgecolor(palette[m])
    for elt in ("whiskers", "caps", "medians"):
        for line in bp[elt]:
            line.set_color("black")
    ax_box.set_yscale("log")
    ax_box.set_ylabel("Total HMM error")
    ax_box.set_title("Error distribution", fontsize=11, fontweight="bold")
    ax_box.grid(True, alpha=0.3, which="both")

    # ---- Right: one histogram per method, stacked vertically ----
    pos_data = []
    for m in CP_METHODS:
        e = errors[m]
        e = e[e > 0]
        pos_data.append(e)
    lo = max(min(e.min() for e in pos_data if len(e) > 0), 1e-6)
    hi = max(e.max() for e in pos_data if len(e) > 0) + 1e-12
    bins = np.geomspace(lo, hi, 40)

    for ax, m, e in zip(hist_axes, CP_METHODS, pos_data):
        color = palette[m]
        ax.hist(e, bins=bins, histtype="stepfilled",
                color=color, alpha=0.55, edgecolor=color, linewidth=0.8)
        med = float(np.median(e))
        ax.axvline(med, color=color, ls="--", lw=1.4, alpha=0.9,
                   label=f"median = {med:.3g}")
        ax.set_xscale("log")
        ax.set_ylabel(m, color=color, fontweight="bold")
        ax.tick_params(axis="y", colors=color)
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(framealpha=0.9, loc="upper right", fontsize=8)

    # Only the bottom histogram needs an x-label; hide it on the others.
    for ax in hist_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    hist_axes[-1].set_xlabel("Total HMM error")
    hist_axes[0].set_title("Per-method error histograms",
                           fontsize=11, fontweight="bold")

    suffix = "same-seed" if args.same_seed else "diff-seed"
    fig.suptitle(
        f"CP method benchmark, {args.n_trials} trials, "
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
    output_dir = args.output_dir or default_output_dir("analysis")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Running {args.n_trials} trials  (same_seed={args.same_seed})")
    print(f"  K={args.K} D={args.D} N={args.N} m={args.m}  "
          f"epsilon={args.epsilon}  emission_spread={args.emission_spread}")
    errors, elapsed = run(args)
    report(args, errors, elapsed)

    if not args.no_plot:
        suffix = "same_seed" if args.same_seed else "diff_seed"
        plot(args, errors,
             save_path=os.path.join(output_dir,
                                    f"benchmark_{args.n_trials}_{suffix}.png"))


if __name__ == "__main__":
    main()
