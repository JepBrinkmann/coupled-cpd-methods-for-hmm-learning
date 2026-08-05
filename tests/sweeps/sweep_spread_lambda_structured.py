"""
tests.sweeps.sweep_spread_lambda_structured
-------------------------------------------
Sweep emission_spread and compare Uncoupled, Coupled, and
Structured_BCD at several fixed λ_T values.

Same layout as ``sweep_spread_lambda`` but uses ``StructuredPINV_BCD_CPD``
instead of ``PINV_BCD_CPD``.

Default λ_T grid: 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2.

Usage::

    python -m tests.sweeps.sweep_spread_lambda_structured
    python -m tests.sweeps.sweep_spread_lambda_structured \\
        --spread-min 0.8 --spread-max 1.6 --runs 10 --m 100000

Large run::

    python -m tests.sweeps.sweep_spread_lambda_structured \\
        --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs 15 --m 100000
"""

from __future__ import annotations

import argparse
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from tests.common.sweep_common import (
    SWEEP_DEFAULT_M, SWEEP_DEFAULT_RUNS,
    DEFAULT_LAMBDA_T_VALUES,
    build_spread_lambda_structured_palette,
    configure_matplotlib,
    default_data_dir, default_plot_dir, default_output_dir,
    resolve_sweep_values,
    run_custom_sweep,
    plot_sweep,
    print_sweep_table,
    spread_lambda_structured_methods,
    trial_spread_lambda_structured_errors,
    add_bw_cli_args, bw_kwargs_from_args, with_optional_bw,
    add_results_cli_args, load_sweep_results, resolve_results_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_argument_group("Sweep values (provide --spread-values OR a range)")
    g.add_argument("--spread-values", type=float, nargs="+", default=None)
    g.add_argument("--spread-min", type=float, default=0.8)
    g.add_argument("--spread-max", type=float, default=1.6)
    g.add_argument("--num-points", type=int, default=9)
    g.add_argument("--scale", choices=["linear", "log"], default="linear")
    p.add_argument(
        "--lambda-values", type=float, nargs="+", default=None,
        help="λ_T values for Structured_BCD curves "
             f"(default: {list(DEFAULT_LAMBDA_T_VALUES)}).",
    )
    p.add_argument("--n-trials", "--runs", dest="n_trials", type=int, default=SWEEP_DEFAULT_RUNS)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=None,
                   help="Fixed spread (overridden by sweep axis).")
    p.add_argument("--alpha", type=float, default=0.95,
                   help="Coupled-CPD α for Structured_BCD A/C updates.")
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
    results_path = resolve_results_json(
        args, out_dir, "sweep_spread_lambda_structured.json",
    )

    if args.replot_from:
        values, summary, payload = load_sweep_results(args.replot_from)
        methods = tuple(payload.get("methods") or summary.keys())
        print_sweep_table("spread", values, summary, methods=methods)
        if not args.no_plot:
            plot = payload.get("plot") or {}
            plot_sweep(
                values, summary,
                xlabel=plot.get("xlabel", "Emission spread"),
                title=plot.get("title", "spread × Structured λ_T"),
                save_path=plot.get("save_path") or results_path.replace(
                    ".json", ".png",
                ),
                log_x=bool(plot.get("log_x", False)),
                log_y=bool(plot.get("log_y", True)),
                style=args.plot_style,
                methods=methods,
                palette=build_spread_lambda_structured_palette(methods),
            )
        return

    spread_values = resolve_sweep_values(
        args.spread_values, lo=args.spread_min, hi=args.spread_max,
        n_points=args.num_points, scale=args.scale,
        integer=False, param_name="spread",
    )
    lambda_values = tuple(
        args.lambda_values if args.lambda_values else DEFAULT_LAMBDA_T_VALUES
    )
    methods = with_optional_bw(
        spread_lambda_structured_methods(lambda_values), args.include_bw,
    )
    palette = build_spread_lambda_structured_palette(methods)

    base_config = dict(
        K=args.K, D=args.D, N=args.N, m=args.m,
        epsilon=args.epsilon,
        emission_spread=spread_values[0],
        max_iter=args.max_iter, tol=args.tol,
        lambda_values=lambda_values,
        alpha=args.alpha,
    )

    plot_cfg = dict(
        xlabel="Emission spread  (concentration; smaller = more overlap)",
        title=(f"Uncoupled / Coupled / Structured / PINV_BCD λ_T vs spread  "
               f"(m={args.m}, α={args.alpha}, runs={args.n_trials})"),
        save_path=os.path.join(plot_dir, "sweep_spread_lambda_structured.pdf"),
        log_x=(args.scale == "log"), log_y=True,
        style=args.plot_style,
    )

    print(f"Sweeping emission_spread over {spread_values} "
          f"(K={args.K}, D={args.D}, N={args.N}, m={args.m}, "
          f"Structured_BCD α={args.alpha}, "
          f"λ_T={list(lambda_values)}, runs={args.n_trials})")
    values, summary = run_custom_sweep(
        sweep_name="spread",
        sweep_values=spread_values,
        n_trials=args.n_trials,
        base_config=base_config,
        override_param="emission_spread",
        trial_fn=trial_spread_lambda_structured_errors,
        methods=methods,
        show_progress=not args.no_progress,
        results_path=results_path,
        resume=args.resume,
        plot=plot_cfg,
        **bw_kwargs_from_args(args),
    )
    print()
    print_sweep_table("spread", values, summary, methods=methods)

    if not args.no_plot:
        plot_sweep(
            values, summary,
            xlabel=plot_cfg["xlabel"],
            title=plot_cfg["title"],
            save_path=plot_cfg["save_path"],
            log_x=plot_cfg["log_x"], log_y=plot_cfg["log_y"],
            style=plot_cfg["style"],
            methods=methods,
            palette=palette,
        )


if __name__ == "__main__":
    main()
