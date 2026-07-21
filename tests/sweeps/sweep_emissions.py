"""
tests.sweep_emissions
---------------------
Vary the number of emission symbols D and plot the total HMM reconstruction
error of the three CP methods (Uncoupled, Coupled, PINV_BCD).

Sweep values can be given two ways:
  * explicitly,                  --D-values 5 10 15 20 30 50 100
  * or as a range (log spacing), --D-min 5 --D-max 200 --num-points 12

Each sweep value is run ``--n-trials`` (alias ``--runs``) times with
different random seeds; the per-method aggregate is then plotted.

Usage::

    python -m tests.sweeps.sweep_emissions
    python -m tests.sweeps.sweep_emissions --D-min 5 --D-max 200 --num-points 12 --runs 20
    python -m tests.sweeps.sweep_emissions --D-values 5 10 20 50 --runs 20 --plot-style box

Large run (log-spaced D from 10 to 150, 20 points, big m)::

    python -m tests.sweeps.sweep_emissions --D-min 10 --D-max 150 --num-points 20 --runs 20 --m 100000
"""

from __future__ import annotations

import argparse
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from tests.common.sweep_common import (
    configure_matplotlib, default_output_dir, resolve_sweep_values,
    run_sweep, plot_sweep, print_sweep_table,
    add_bw_cli_args, bw_kwargs_from_args,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_argument_group("Sweep values (provide --D-values OR a range)")
    g.add_argument("--D-values", type=int, nargs="+", default=None,
                   help="Explicit list of D values. Overrides the range.")
    g.add_argument("--D-min", type=int, default=5)
    g.add_argument("--D-max", type=int, default=100)
    g.add_argument("--num-points", type=int, default=8,
                   help="Number of points to put on the x axis when using a "
                        "range (default 8).")
    g.add_argument("--scale", choices=["linear", "log"], default="log",
                   help="Spacing of the range (default log for D).")
    p.add_argument("--n-trials", "--runs", dest="n_trials",
                   type=int, default=20,
                   help="Number of random-seed trials per sweep value "
                        "(default 20). Errors are aggregated across trials.")
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("--m", type=int, default=250_000)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=2.0)
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--tol", type=float, default=1e-15)
    p.add_argument("--plot-style", choices=["errorbar", "band", "box", "both"],
                   default="errorbar",
                   help="band = GP-style median + IQR + 10-90 band, "
                        "box = box plots per method, both = side-by-side.")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-progress", action="store_true",
                   help="Disable the tqdm progress bar.")
    p.add_argument("--output-dir", type=str, default=None)
    add_bw_cli_args(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    out_dir = args.output_dir or default_output_dir("sweeps")
    os.makedirs(out_dir, exist_ok=True)

    D_values = resolve_sweep_values(
        args.D_values, lo=args.D_min, hi=args.D_max,
        n_points=args.num_points, scale=args.scale,
        integer=True, param_name="D",
    )

    base_config = dict(
        K=args.K,
        D=D_values[0], N=args.N, m=args.m,
        epsilon=args.epsilon, emission_spread=args.emission_spread,
        max_iter=args.max_iter, tol=args.tol,
    )

    print(f"Sweeping D over {D_values} "
          f"(K={args.K}, N={args.N}, m={args.m}, eps={args.epsilon}, "
          f"spread={args.emission_spread}, n_trials={args.n_trials})")
    values, summary = run_sweep(
        sweep_name="D",
        sweep_values=D_values,
        n_trials=args.n_trials,
        base_config=base_config,
        override_param="D",
        show_progress=not args.no_progress,
        **bw_kwargs_from_args(args),
    )
    print()
    print_sweep_table("D", values, summary)

    if not args.no_plot:
        plot_sweep(
            values, summary,
            xlabel="Number of emission symbols  D",
            title=(f"HMM reconstruction error vs D  "
                   f"(K={args.K}, N={args.N}, m={args.m}, "
                   f"runs={args.n_trials})"),
            save_path=os.path.join(out_dir, "sweep_emissions.png"),
            log_x=False, log_y=True,
            style=args.plot_style,
        )


if __name__ == "__main__":
    main()
