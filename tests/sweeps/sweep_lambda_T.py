"""
tests.sweeps.sweep_lambda_T
---------------------------
Sweep PINV_BCD λ_T (Tikhonov shrinkage toward I_K) at a fixed hard
regime (low emission_spread).

Compares Uncoupled, Coupled, and PINV_BCD with varying λ_T on T.

Usage::

    python -m tests.sweeps.sweep_lambda_T
    python -m tests.sweeps.sweep_lambda_T --lambda-min 0 --lambda-max 1.0 --num-points 15 --runs 10

Large run (hard regime, 20 λ points)::

    python -m tests.sweeps.sweep_lambda_T --lambda-min 1e-4 --lambda-max 1.0 \\
        --num-points 20 --runs 20 --emission-spread 1.0 --m 100000
"""

from __future__ import annotations

import argparse
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from tests.common.sweep_common import (
    SWEEP_DEFAULT_M, SWEEP_DEFAULT_RUNS,
    configure_matplotlib, default_data_dir, default_plot_dir, default_output_dir, resolve_sweep_values,
    run_sweep, plot_sweep, print_sweep_table,
    add_bw_cli_args, bw_kwargs_from_args,
    add_results_cli_args,
    load_sweep_results,
    resolve_results_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_argument_group("Sweep values (provide --lambda-values OR a range)")
    g.add_argument("--lambda-values", type=float, nargs="+", default=None)
    g.add_argument("--lambda-min", type=float, default=0.0)
    g.add_argument("--lambda-max", type=float, default=1.0)
    g.add_argument("--num-points", type=int, default=12)
    g.add_argument("--scale", choices=["linear", "log"], default="log",
                     help="Log spacing skips 0; use --lambda-values 0 ... for zero.")
    p.add_argument("--n-trials", "--runs", dest="n_trials", type=int, default=SWEEP_DEFAULT_RUNS)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=2.0,
                   help="Fixed hard-regime spread (default 2.0).")
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--tol", type=float, default=1e-15)
    p.add_argument("--plot-style", choices=["errorbar", "band", "box", "both"], default="errorbar")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--output-dir", type=str, default=None)
    add_bw_cli_args(p)
    add_results_cli_args(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    data_dir = args.output_dir or default_data_dir("sweeps")
    plot_dir = default_plot_dir("sweeps")
    out_dir = data_dir  # JSON / fits; figures use plot_dir
    os.makedirs(out_dir, exist_ok=True)
    results_path = resolve_results_json(args, out_dir, "sweep_lambda_T.json")

    if args.replot_from:
        values, summary, payload = load_sweep_results(args.replot_from)
        print_sweep_table("lambda_T", values, summary)
        if not args.no_plot:
            plot = payload.get("plot") or {}
            plot_sweep(
                values, summary,
                xlabel=plot.get("xlabel", "sweep value"),
                title=plot.get("title", payload.get("sweep_name", "sweep")),
                save_path=plot.get("save_path") or results_path.replace(".json", ".pdf"),
                log_x=bool(plot.get("log_x", False)),
                log_y=bool(plot.get("log_y", True)),
                style=args.plot_style,
            )
        return

    if args.lambda_values:
        lambda_values = list(args.lambda_values)
    else:
        lo = max(args.lambda_min, 1e-12) if args.scale == "log" else args.lambda_min
        lambda_values = resolve_sweep_values(
            None, lo=lo, hi=args.lambda_max,
            n_points=args.num_points, scale=args.scale,
            integer=False, param_name="lambda",
        )
        if args.lambda_min == 0.0 and (not args.lambda_values):
            lambda_values = [0.0] + lambda_values

    base_config = dict(
        K=args.K, D=args.D, N=args.N, m=args.m,
        epsilon=args.epsilon, emission_spread=args.emission_spread,
        max_iter=args.max_iter, tol=args.tol,
        hard_lambda_T=lambda_values[0],
    )

    print(f"Sweeping hard_lambda_T over {lambda_values} "
          f"(spread={args.emission_spread}, K={args.K}, D={args.D}, "
          f"N={args.N}, m={args.m}, runs={args.n_trials})")
    plot_cfg = dict(
        xlabel=r"PINV_BCD $\lambda_T$  (shrinkage toward $I_K$)",
        title="HMM error vs λ_T",
        save_path=os.path.join(plot_dir, "sweep_lambda_T.pdf"),
        log_x=(args.scale == "log"), log_y=True,
        style=args.plot_style,
    )

    values, summary = run_sweep(
        sweep_name="lambda_T",
        sweep_values=lambda_values,
        n_trials=args.n_trials,
        base_config=base_config,
        override_param="hard_lambda_T",
        show_progress=not args.no_progress,
        results_path=results_path,
        resume=args.resume,
        plot=plot_cfg,
        **bw_kwargs_from_args(args),
    )
    print()
    print_sweep_table("lambda_T", values, summary)

    if not args.no_plot:
        plot_sweep(
            values, summary,
            xlabel=plot_cfg["xlabel"],
            title=plot_cfg["title"],
            save_path=plot_cfg["save_path"],
            log_x=plot_cfg["log_x"],
            log_y=plot_cfg["log_y"],
            style=plot_cfg["style"],
        )


if __name__ == "__main__":
    main()
