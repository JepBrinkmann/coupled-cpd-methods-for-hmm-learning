"""
tests.sweeps.sweep_alpha_lambda_structured
------------------------------------------
2D grid over Coupled-CPD α and Tikhonov λ_T for ``StructuredPINV_BCD_CPD``.

Produces a heatmap (α on x-axis, λ_T on y-axis) of mean total HMM error,
averaged over several random HMM / JPT trials per grid cell.

Usage::

    python -m tests.sweeps.sweep_alpha_lambda_structured
    python -m tests.sweeps.sweep_alpha_lambda_structured --runs 3 --num-points 20

Quick smoke test::

    python -m tests.sweeps.sweep_alpha_lambda_structured \\
        --num-points 4 --runs 1 --m 10000 --no-progress
"""

from __future__ import annotations

import argparse
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from tests.common.sweep_common import (
    SWEEP_DEFAULT_D,
    SWEEP_DEFAULT_EMISSION_SPREAD,
    SWEEP_DEFAULT_EPSILON,
    SWEEP_DEFAULT_M,
    SWEEP_DEFAULT_MAX_ITER,
    SWEEP_DEFAULT_N,
    SWEEP_DEFAULT_RUNS,
    SWEEP_DEFAULT_TOL,
    configure_matplotlib,
    default_data_dir, default_plot_dir, default_output_dir,
    plot_alpha_lambda_heatmap,
    print_alpha_lambda_table,
    resolve_sweep_values,
    run_structured_alpha_lambda_grid,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_argument_group("α grid (provide --alpha-values OR a range)")
    g.add_argument("--alpha-values", type=float, nargs="+", default=None)
    g.add_argument("--alpha-min", type=float, default=1e-3)
    g.add_argument("--alpha-max", type=float, default=1.0)
    g.add_argument(
        "--alpha-scale", choices=["linear", "log"], default="log",
        dest="alpha_scale",
    )
    h = p.add_argument_group("λ_T grid (provide --lambda-values OR a range)")
    h.add_argument("--lambda-values", type=float, nargs="+", default=None)
    h.add_argument("--lambda-min", type=float, default=1e-4)
    h.add_argument("--lambda-max", type=float, default=1e2)
    h.add_argument(
        "--lambda-scale", choices=["linear", "log"], default="log",
        dest="lambda_scale",
    )
    p.add_argument(
        "--num-points", type=int, default=20,
        help="Grid points per axis when using min/max ranges (default 20).",
    )
    p.add_argument("--n-trials", "--runs", dest="n_trials", type=int, default=SWEEP_DEFAULT_RUNS)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=SWEEP_DEFAULT_D)
    p.add_argument("--N", type=int, default=SWEEP_DEFAULT_N)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=SWEEP_DEFAULT_EPSILON)
    p.add_argument(
        "--emission-spread", type=float, default=SWEEP_DEFAULT_EMISSION_SPREAD,
    )
    p.add_argument("--max-iter", type=int, default=SWEEP_DEFAULT_MAX_ITER)
    p.add_argument("--tol", type=float, default=SWEEP_DEFAULT_TOL)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def _resolve_axis(
    explicit,
    *,
    lo: float,
    hi: float,
    n_points: int,
    scale: str,
    param_name: str,
) -> list[float]:
    if explicit:
        return list(explicit)
    eff_lo = max(lo, 1e-12) if scale == "log" else lo
    return resolve_sweep_values(
        None, lo=eff_lo, hi=hi,
        n_points=n_points, scale=scale,
        integer=False, param_name=param_name,
    )


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    data_dir = args.output_dir or default_data_dir("sweeps")
    plot_dir = default_plot_dir("sweeps")
    out_dir = data_dir  # JSON / fits; figures use plot_dir
    os.makedirs(out_dir, exist_ok=True)

    alpha_values = _resolve_axis(
        args.alpha_values,
        lo=args.alpha_min, hi=args.alpha_max,
        n_points=args.num_points, scale=args.alpha_scale,
        param_name="alpha",
    )
    lambda_values = _resolve_axis(
        args.lambda_values,
        lo=args.lambda_min, hi=args.lambda_max,
        n_points=args.num_points, scale=args.lambda_scale,
        param_name="lambda",
    )

    print(
        f"Structured_BCD α×λ_T grid  "
        f"({len(alpha_values)}×{len(lambda_values)} = "
        f"{len(alpha_values) * len(lambda_values)} cells, "
        f"{args.n_trials} runs/cell)"
    )
    print(f"  α ∈ [{alpha_values[0]:g}, {alpha_values[-1]:g}]  "
          f"({args.alpha_scale})")
    print(f"  λ_T ∈ [{lambda_values[0]:g}, {lambda_values[-1]:g}]  "
          f"({args.lambda_scale})")
    print(f"  K={args.K} D={args.D} N={args.N} m={args.m}  "
          f"spread={args.emission_spread}")

    alpha_arr, lambda_arr, mean_err, std_err = run_structured_alpha_lambda_grid(
        alpha_values, lambda_values,
        K=args.K, D=args.D, N=args.N, m=args.m,
        epsilon=args.epsilon, emission_spread=args.emission_spread,
        max_iter=args.max_iter, tol=args.tol,
        n_trials=args.n_trials, seed_base=args.seed_base,
        show_progress=not args.no_progress,
    )

    print_alpha_lambda_table(alpha_arr, lambda_arr, mean_err)

    if not args.no_plot:
        plot_alpha_lambda_heatmap(
            alpha_arr, lambda_arr, mean_err, std_err,
            title=(
                f"Structured_BCD: mean HMM error vs (α, λ_T)  "
                f"(K={args.K}, D={args.D}, N={args.N}, m={args.m}, "
                f"runs={args.n_trials})"
            ),
            save_path=os.path.join(plot_dir, "sweep_alpha_lambda_structured.pdf"),
        )


if __name__ == "__main__":
    main()
