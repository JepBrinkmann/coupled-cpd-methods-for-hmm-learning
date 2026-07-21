"""
tests.sweeps.sweep_hard_variants
--------------------------------
Compare cold-start PINV_BCD variants vs Coupled baseline over
emission_spread (the regime where collapse is visible).

Methods: Coupled, PINV_BCD, PINV_BCD_Lambda, NNLS_BCD, Mirror_BCD, Structured_BCD.
No warm-start on any BCD solver.

Usage::

    python -m tests.sweeps.sweep_hard_variants
    python -m tests.sweeps.sweep_hard_variants --spread-min 0.8 --spread-max 1.6 --num-points 9 --runs 8

Large run (focused hard band)::

    python -m tests.sweeps.sweep_hard_variants --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs 15 --m 100000 --lambda-T 0.1
"""

from __future__ import annotations

import argparse
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from tests.common.sweep_common import (
    HARD_VARIANT_METHODS,
    configure_matplotlib,
    default_output_dir,
    resolve_sweep_values,
    run_custom_sweep,
    plot_sweep,
    print_sweep_table,
    trial_hard_variant_errors,
    add_bw_cli_args, bw_kwargs_from_args, with_optional_bw,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_argument_group("Sweep values (provide --spread-values OR a range)")
    g.add_argument("--spread-values", type=float, nargs="+", default=None)
    g.add_argument("--spread-min", type=float, default=0.8)
    g.add_argument("--spread-max", type=float, default=1.6)
    g.add_argument("--num-points", type=int, default=9)
    g.add_argument("--scale", choices=["linear", "log"], default="linear")
    p.add_argument("--n-trials", "--runs", dest="n_trials", type=int, default=20)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("--m", type=int, default=250_000)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--lambda-T", type=float, default=0.1,
                   dest="lambda_T",
                   help="Fixed λ_T for PINV_BCD_Lambda variant.")
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--tol", type=float, default=1e-15)
    p.add_argument("--plot-style", choices=["errorbar", "band", "box", "both"], default="errorbar")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--output-dir", type=str, default=None)
    add_bw_cli_args(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    out_dir = args.output_dir or default_output_dir("sweeps")
    os.makedirs(out_dir, exist_ok=True)

    spread_values = resolve_sweep_values(
        args.spread_values, lo=args.spread_min, hi=args.spread_max,
        n_points=args.num_points, scale=args.scale,
        integer=False, param_name="spread",
    )

    base_config = dict(
        K=args.K, D=args.D, N=args.N, m=args.m,
        epsilon=args.epsilon, emission_spread=spread_values[0],
        max_iter=args.max_iter, tol=args.tol,
        lambda_T=args.lambda_T,
    )

    print(f"Hard variant comparison over spread={spread_values} "
          f"(K={args.K}, D={args.D}, N={args.N}, m={args.m}, "
          f"lambda_T={args.lambda_T}, runs={args.n_trials})")
    values, summary = run_custom_sweep(
        sweep_name="spread",
        sweep_values=spread_values,
        n_trials=args.n_trials,
        base_config=base_config,
        override_param="emission_spread",
        trial_fn=trial_hard_variant_errors,
        methods=HARD_VARIANT_METHODS,
        show_progress=not args.no_progress,
        **bw_kwargs_from_args(args),
    )
    methods = with_optional_bw(HARD_VARIANT_METHODS, args.include_bw)
    print()
    print_sweep_table("spread", values, summary, methods=methods)

    if not args.no_plot:
        plot_sweep(
            values, summary,
            xlabel="Emission spread",
            title=(f"PINV_BCD variants vs Coupled  "
                   f"(m={args.m}, λ_T={args.lambda_T}, runs={args.n_trials})"),
            save_path=os.path.join(out_dir, "sweep_hard_variants.png"),
            log_x=False, log_y=True,
            style=args.plot_style,
            methods=methods,
        )


if __name__ == "__main__":
    main()
