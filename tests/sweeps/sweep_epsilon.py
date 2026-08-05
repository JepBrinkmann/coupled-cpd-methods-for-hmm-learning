"""
tests.sweep_epsilon
-------------------
Vary the transition perturbation strength epsilon and plot the total HMM
reconstruction error of the three CP methods (Uncoupled, Coupled,
PINV_BCD).

The generator builds T as ``stoch(I + epsilon * |N(0,1)|)``, so

  - small epsilon  -> T close to identity, slow mixing, long effective
                      sample lengths, often a hard regime for CPD.
  - large epsilon  -> T close to a random column-stochastic matrix, fast
                      mixing, identifiability improves.

Sweep values can be given two ways:
  * explicitly,                  --epsilon-values 0.01 0.05 0.1 0.5 1.0
  * or as a range (log spacing), --epsilon-min 0.01 --epsilon-max 2.0 --num-points 12

Each sweep value is run ``--n-trials`` (alias ``--runs``) times with
different random seeds; the per-method aggregate is then plotted.

Usage::

    python -m tests.sweeps.sweep_epsilon
    python -m tests.sweeps.sweep_epsilon --epsilon-min 0.01 --epsilon-max 2.0 --num-points 12 --runs 20
    python -m tests.sweeps.sweep_epsilon --epsilon-values 0.05 0.1 0.5 --runs 20 --plot-style box

Large run (log-spaced epsilon from 1e-5 to 1.0, 20 points, big m)::

    python -m tests.sweeps.sweep_epsilon --epsilon-min 1e-5 --epsilon-max 1.0 --num-points 20 --runs 20 --m 100000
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
    g = p.add_argument_group(
        "Sweep values (provide --epsilon-values OR a range)"
    )
    g.add_argument("--epsilon-values", type=float, nargs="+", default=None,
                   help="Explicit list of epsilon values. Overrides the range.")
    g.add_argument("--epsilon-min", type=float, default=0.01)
    g.add_argument("--epsilon-max", type=float, default=1.0)
    g.add_argument("--num-points", type=int, default=10,
                   help="Number of points to put on the x axis when using a "
                        "range (default 10).")
    g.add_argument("--scale", choices=["linear", "log"], default="log",
                   help="Spacing of the range (default log for epsilon).")
    p.add_argument("--n-trials", "--runs", dest="n_trials",
                   type=int, default=SWEEP_DEFAULT_RUNS,
                   help="Number of random-seed trials per sweep value "
                        "(default 20). Errors are aggregated across trials.")
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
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
    add_results_cli_args(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    data_dir = args.output_dir or default_data_dir("sweeps")
    plot_dir = default_plot_dir("sweeps")
    out_dir = data_dir  # JSON / fits; figures use plot_dir
    os.makedirs(out_dir, exist_ok=True)
    results_path = resolve_results_json(args, out_dir, "sweep_epsilon.json")

    if args.replot_from:
        values, summary, payload = load_sweep_results(args.replot_from)
        print_sweep_table("epsilon", values, summary)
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

    epsilon_values = resolve_sweep_values(
        args.epsilon_values, lo=args.epsilon_min, hi=args.epsilon_max,
        n_points=args.num_points, scale=args.scale,
        integer=False, param_name="epsilon",
    )

    base_config = dict(
        K=args.K, D=args.D, N=args.N, m=args.m,
        epsilon=epsilon_values[0],
        emission_spread=args.emission_spread,
        max_iter=args.max_iter, tol=args.tol,
    )

    print(f"Sweeping epsilon over "
          f"{[f'{v:.4g}' for v in epsilon_values]} "
          f"(K={args.K}, D={args.D}, N={args.N}, m={args.m}, "
          f"spread={args.emission_spread}, n_trials={args.n_trials})")
    plot_cfg = dict(
        xlabel=r"Transition perturbation strength  $\varepsilon$",
        title="HMM reconstruction error vs ε",
        save_path=os.path.join(plot_dir, "sweep_epsilon.pdf"),
        log_x=(args.scale == "log"), log_y=True,
        style=args.plot_style,
    )

    values, summary = run_sweep(
        sweep_name="eps",
        sweep_values=epsilon_values,
        n_trials=args.n_trials,
        base_config=base_config,
        override_param="epsilon",
        show_progress=not args.no_progress,
        results_path=results_path,
        resume=args.resume,
        plot=plot_cfg,
        **bw_kwargs_from_args(args),
    )
    print()
    print_sweep_table("eps", values, summary)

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
