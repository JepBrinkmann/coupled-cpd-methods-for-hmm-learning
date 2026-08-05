"""
tests.sweeps.sweep_emission_spread
----------------------------------
Vary emission_spread (emission concentration) and plot total HMM error for
Uncoupled, Coupled, and cold-start PINV_BCD.

Hard regime (low spread) is where PINV_BCD collapses; this sweep shows
where Coupled becomes stable relative to PINV_BCD.

Usage::

    python -m tests.sweeps.sweep_emission_spread
    python -m tests.sweeps.sweep_emission_spread --spread-min 0.5 --spread-max 2.5 --num-points 20 --runs 10 --m 100000

Large run::

    python -m tests.sweeps.sweep_emission_spread --spread-min 0.5 --spread-max 2.5 --num-points 20 --runs 20 --m 100000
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
    g = p.add_argument_group("Sweep values (provide --spread-values OR a range)")
    g.add_argument("--spread-values", type=float, nargs="+", default=None)
    g.add_argument("--spread-min", type=float, default=0.5)
    g.add_argument("--spread-max", type=float, default=2.5)
    g.add_argument("--num-points", type=int, default=15)
    g.add_argument("--scale", choices=["linear", "log"], default="linear")
    p.add_argument("--n-trials", "--runs", dest="n_trials", type=int, default=SWEEP_DEFAULT_RUNS)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--hard-lambda-T", type=float, default=0.0,
                   dest="hard_lambda_T",
                   help="Optional λ_T on PINV_BCD (0 = none).")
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
    results_path = resolve_results_json(args, out_dir, "sweep_emission_spread.json")

    if args.replot_from:
        values, summary, payload = load_sweep_results(args.replot_from)
        print_sweep_table("spread", values, summary)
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

    spread_values = resolve_sweep_values(
        args.spread_values, lo=args.spread_min, hi=args.spread_max,
        n_points=args.num_points, scale=args.scale,
        integer=False, param_name="spread",
    )

    base_config = dict(
        K=args.K, D=args.D, N=args.N, m=args.m,
        epsilon=args.epsilon, emission_spread=spread_values[0],
        max_iter=args.max_iter, tol=args.tol,
        hard_lambda_T=args.hard_lambda_T,
    )

    print(f"Sweeping emission_spread over {spread_values} "
          f"(K={args.K}, D={args.D}, N={args.N}, m={args.m}, "
          f"hard_lambda_T={args.hard_lambda_T}, runs={args.n_trials})")
    plot_cfg = dict(
        xlabel="Emission spread  (concentration; smaller = more overlap)",
        title="HMM error vs emission spread",
        save_path=os.path.join(plot_dir, "sweep_emission_spread.pdf"),
        log_x=(args.scale == "log"), log_y=True,
        style=args.plot_style,
    )

    values, summary = run_sweep(
        sweep_name="spread",
        sweep_values=spread_values,
        n_trials=args.n_trials,
        base_config=base_config,
        override_param="emission_spread",
        show_progress=not args.no_progress,
        results_path=results_path,
        resume=args.resume,
        plot=plot_cfg,
        **bw_kwargs_from_args(args),
    )
    print()
    print_sweep_table("spread", values, summary)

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
