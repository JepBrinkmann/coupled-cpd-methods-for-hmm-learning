"""
tests.sweep_states
------------------
Vary the number of hidden states K and plot the total HMM reconstruction
error of the three CP methods (Uncoupled, Coupled, PINV_BCD).

Sweep values can be given two ways:
  * explicitly,                  --K-values 2 3 4 5 6 8 10
  * or as a range,               --K-min 2 --K-max 12 --num-points 8

Each sweep value is run ``--n-trials`` (alias ``--runs``) times with
different random seeds; the per-method aggregate is then plotted.

Usage::

    python -m tests.sweeps.sweep_states
    python -m tests.sweeps.sweep_states --K-min 2 --K-max 12 --num-points 8 --runs 20
    python -m tests.sweeps.sweep_states --K-values 2 3 4 5 --runs 20 --plot-style both

Large run (every K from 2 to 9, 20 trials each, big m)::

    python -m tests.sweeps.sweep_states --K-values 2 3 4 5 6 7 8 9 --runs 20 --m 100000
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
    g = p.add_argument_group("Sweep values (provide --K-values OR a range)")
    g.add_argument("--K-values", type=int, nargs="+", default=None,
                   help="Explicit list of K values. Overrides the range.")
    g.add_argument("--K-min", type=int, default=2)
    g.add_argument("--K-max", type=int, default=10)
    g.add_argument("--num-points", type=int, default=7,
                   help="Number of points to put on the x axis when using a "
                        "range (default 7).")
    g.add_argument("--scale", choices=["linear", "log"], default="linear",
                   help="Spacing of the range (default linear for K).")
    p.add_argument("--n-trials", "--runs", dest="n_trials",
                   type=int, default=20,
                   help="Number of random-seed trials per sweep value "
                        "(default 20). Errors are aggregated across trials.")
    p.add_argument("--D", type=int, default=30)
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

    K_values = resolve_sweep_values(
        args.K_values, lo=args.K_min, hi=args.K_max,
        n_points=args.num_points, scale=args.scale,
        integer=True, param_name="K",
    )

    base_config = dict(
        K=K_values[0],
        D=args.D, N=args.N, m=args.m,
        epsilon=args.epsilon, emission_spread=args.emission_spread,
        max_iter=args.max_iter, tol=args.tol,
    )

    print(f"Sweeping K over {K_values} "
          f"(D={args.D}, N={args.N}, m={args.m}, eps={args.epsilon}, "
          f"spread={args.emission_spread}, n_trials={args.n_trials})")
    values, summary = run_sweep(
        sweep_name="K",
        sweep_values=K_values,
        n_trials=args.n_trials,
        base_config=base_config,
        override_param="K",
        show_progress=not args.no_progress,
        **bw_kwargs_from_args(args),
    )
    print()
    print_sweep_table("K", values, summary)

    if not args.no_plot:
        plot_sweep(
            values, summary,
            xlabel="Number of hidden states  K",
            title=(f"HMM reconstruction error vs K  "
                   f"(D={args.D}, N={args.N}, m={args.m}, "
                   f"runs={args.n_trials})"),
            save_path=os.path.join(out_dir, "sweep_states.png"),
            log_x=False, log_y=True,
            style=args.plot_style,
        )


if __name__ == "__main__":
    main()
