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
    SWEEP_DEFAULT_M, SWEEP_DEFAULT_RUNS, DEFAULT_PERM_BRUTE_MAX_K,
    configure_matplotlib, default_data_dir, default_plot_dir, default_output_dir, resolve_sweep_values,
    run_sweep, plot_sweep, print_sweep_table,
    add_bw_cli_args, bw_kwargs_from_args,
    add_companion_scaling_cli, companion_scaling_kwargs_from_args,
    add_results_cli_args,
    load_sweep_results,
    resolve_results_json,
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
                   type=int, default=SWEEP_DEFAULT_RUNS,
                   help="Number of random-seed trials per sweep value "
                        "(default 20). Errors are aggregated across trials.")
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=2.0)
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--tol", type=float, default=1e-15)
    p.add_argument("--plot-style", choices=["errorbar", "band", "box", "both"],
                   default="errorbar",
                   help="band = GP-style median + IQR + 10-90 band, "
                        "box = box plots per method, both = band primary + companion *_box.pdf.")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-progress", action="store_true",
                   help="Disable the tqdm progress bar.")
    p.add_argument("--output-dir", type=str, default=None)
    add_bw_cli_args(p)
    add_companion_scaling_cli(p)
    add_results_cli_args(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    data_dir = args.output_dir or default_data_dir("sweeps")
    plot_dir = default_plot_dir("sweeps")
    out_dir = data_dir  # JSON / fits; figures use plot_dir
    os.makedirs(out_dir, exist_ok=True)
    default_json = "sweep_states.json"
    if args.companion_scaling == "scaled":
        default_json = "sweep_states_scaled.json"
    results_path = resolve_results_json(args, out_dir, default_json)

    if args.replot_from:
        values, summary, payload = load_sweep_results(args.replot_from)
        print_sweep_table("K", values, summary)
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
                annotate_perm_switch=bool(
                    plot.get("annotate_perm_switch", True)
                ),
                perm_brute_max_K=int(
                    plot.get("perm_brute_max_K", DEFAULT_PERM_BRUTE_MAX_K)
                ),
            )
        return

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
    plot_cfg = dict(
        xlabel="Number of hidden states  K",
        title="HMM reconstruction error vs K",
        save_path=os.path.join(
            plot_dir,
            "sweep_states_scaled.pdf" if args.companion_scaling == "scaled"
            else "sweep_states.pdf",
        ),
        log_x=(args.scale == "log"), log_y=True,
        style=args.plot_style,
        annotate_perm_switch=True,
        perm_brute_max_K=DEFAULT_PERM_BRUTE_MAX_K,
    )

    values, summary = run_sweep(
        sweep_name="K",
        sweep_values=K_values,
        n_trials=args.n_trials,
        base_config=base_config,
        override_param="K",
        show_progress=not args.no_progress,
        results_path=results_path,
        resume=args.resume,
        plot=plot_cfg,
        **bw_kwargs_from_args(args),
        **companion_scaling_kwargs_from_args(args),
    )
    print()
    print_sweep_table("K", values, summary)

    if not args.no_plot:
        plot_sweep(
            values, summary,
            xlabel=plot_cfg["xlabel"],
            title=plot_cfg["title"],
            save_path=plot_cfg["save_path"],
            log_x=plot_cfg["log_x"],
            log_y=plot_cfg["log_y"],
            style=plot_cfg["style"],
            annotate_perm_switch=True,
            perm_brute_max_K=DEFAULT_PERM_BRUTE_MAX_K,
        )


if __name__ == "__main__":
    main()
