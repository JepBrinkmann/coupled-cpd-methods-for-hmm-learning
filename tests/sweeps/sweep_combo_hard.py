"""
Hard-regime screen for promising fit × coupling combos (no BW).

Axes (compact):
  - emission_spread ∈ {0.6, 0.9, 1.2, 1.5, 2.0}
  - noise var-ratio ∈ {0, 1, 2, 3, 5}
  - K ∈ {4, 6, 8}

Promising combos only — written-off fits excluded
(bcd* except 3b, delay except 2b, form2_mm, cyclic).
Extrap (fit 6) is included: mild ≈ ALS, fast, may win off-mild.

Usage::

    python -m tests.sweeps.sweep_combo_hard --runs 5
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib.solvers.coupled.naming import combo_id, combo_legend
from hmm_lib.solvers.coupled.registry import make_solver
from hmm_lib.utils.matching.permutation import align_fit_result
from hmm_lib.utils.metrics import hmm_error
from tests.common.sweep_common import (
    SWEEP_DEFAULT_D,
    SWEEP_DEFAULT_EMISSION_SPREAD,
    SWEEP_DEFAULT_EPSILON,
    SWEEP_DEFAULT_K,
    SWEEP_DEFAULT_M,
    SWEEP_DEFAULT_MAX_ITER,
    SWEEP_DEFAULT_N,
    SWEEP_DEFAULT_TOL,
    default_data_dir, default_plot_dir, default_output_dir,
    default_perm_method,
    make_problem,
)
from tests.sweeps.sweep_noise import make_noise_problem

# Promising from mild panel + liberty for harder regimes (see
# docs/solvers/promising_sweep_plan.md). joint* dropped (poor mild error).
PROMISING_COMBOS: List[Tuple[str, str]] = [
    ("cpd_als", "soft_probe"),       # 1a
    ("cpd_als", "stacked_nnls"),     # 1b
    ("cpd_als", "stacked_pinv"),     # 1c
    ("cpd_als", "stacked_mirror"),   # 1d
    ("cpd_als", "manifold_pg"),      # 1e
    ("cpd_als", "combined_form2"),   # 1f
    ("hybrid", "soft_probe"),        # 4a
    ("hybrid", "stacked_nnls"),      # 4b
    ("hybrid", "stacked_pinv"),      # 2c
    ("hybrid", "stacked_mirror"),    # 4d
    ("hybrid", "combined_form2"),    # 4f
    ("cpd_als_delay", "stacked_nnls"),  # 2b — may help hard O
    ("bcd", "stacked_nnls"),         # 3b — best bcd coupling on mild
    ("cpd_als_extrap", "soft_probe"),      # 6a
    ("cpd_als_extrap", "stacked_nnls"),    # 6b
    ("cpd_als_extrap", "stacked_pinv"),    # 3c
    ("cpd_als_extrap", "stacked_mirror"),  # 6d
    ("cpd_als_extrap", "manifold_pg"),     # 6e
    ("cpd_als_extrap", "combined_form2"),  # 6f
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--max-iter", type=int, default=SWEEP_DEFAULT_MAX_ITER)
    p.add_argument("--tol", type=float, default=SWEEP_DEFAULT_TOL)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--axes", nargs="*", default=["spread", "noise", "states"],
    )
    p.add_argument("--output", type=str, default=None)
    return p.parse_args()


def run_combo(fit, coupling, hmm, jpts, *, K, max_iter, tol, seed) -> Tuple[float, float]:
    kw = dict(
        K=K,
        max_iter=max_iter,
        tol=tol,
        store_jpt_recon_history=False,
        verbose=False,
        rng=np.random.default_rng(seed + 10_000),
        alpha=0.95,
        rho=0.85 if coupling == "soft_probe" else 0.0,
    )
    if fit == "joint":
        kw["lambda_A"] = 0.05
    if fit == "cpd_als_extrap":
        kw["momentum_beta"] = 0.1
    solver = make_solver(fit, coupling, **kw)
    t0 = time.perf_counter()
    res = solver.fit(jpts)
    elapsed = time.perf_counter() - t0
    aligned = align_fit_result(res, hmm, method=default_perm_method(K))
    return float(hmm_error(hmm, aligned)["total"]), elapsed


def main() -> int:
    args = parse_args()
    out_path = Path(
        args.output
        or os.path.join(default_data_dir("sweeps"), "sweep_combo_hard.json")
    )

    results: Dict = {
        "schema_version": 1,
        "sweep_name": "combo_hard",
        "combos": [combo_id(f, c) for f, c in PROMISING_COMBOS],
        "combo_legends": [combo_legend(f, c) for f, c in PROMISING_COMBOS],
        "axes": {},
        "meta": dict(m=args.m, max_iter=args.max_iter, runs=args.runs),
    }

    # Noise stds match sweep_noise: σ_n = √(ratio · σ_sig²), σ_sig=0.125
    signal_std = 0.125
    signal_var = float(signal_std ** 2)

    axis_cfgs = []
    if "spread" in args.axes:
        axis_cfgs.append(("spread", [0.6, 0.9, 1.2, 1.5, 2.0]))
    if "noise" in args.axes:
        axis_cfgs.append(("noise", [0.0, 1.0, 2.0, 3.0, 5.0]))
    if "states" in args.axes:
        axis_cfgs.append(("states", [4, 6, 8]))

    print(
        f"Combo hard screen: {len(PROMISING_COMBOS)} combos, axes={args.axes}, "
        f"runs={args.runs}, m={args.m}",
        flush=True,
    )

    for axis_name, values in axis_cfgs:
        print(f"\n=== axis {axis_name} ===", flush=True)
        axis_out: Dict = {
            "values": values,
            "errors": {combo_id(f, c): [] for f, c in PROMISING_COMBOS},
            "times": {combo_id(f, c): [] for f, c in PROMISING_COMBOS},
        }

        for v in values:
            print(f"\n  {axis_name}={v}", flush=True)
            for f, c in PROMISING_COMBOS:
                name = combo_id(f, c)
                axis_out["errors"][name].append([])
                axis_out["times"][name].append([])

            for r in range(args.runs):
                seed = args.seed + r
                K = SWEEP_DEFAULT_K
                spread = SWEEP_DEFAULT_EMISSION_SPREAD

                if axis_name == "spread":
                    spread = float(v)
                    hmm, jpts, _, _jpt = make_problem(
                        K=K, D=SWEEP_DEFAULT_D, N=SWEEP_DEFAULT_N, m=args.m,
                        epsilon=SWEEP_DEFAULT_EPSILON, emission_spread=spread,
                        seed=seed,
                    )
                elif axis_name == "states":
                    K = int(v)
                    hmm, jpts, _, _jpt = make_problem(
                        K=K, D=SWEEP_DEFAULT_D, N=SWEEP_DEFAULT_N, m=args.m,
                        epsilon=SWEEP_DEFAULT_EPSILON, emission_spread=spread,
                        seed=seed,
                    )
                else:  # noise
                    noise_std = float(np.sqrt(max(float(v), 0.0) * signal_var))
                    hmm, jpts, _data = make_noise_problem(
                        K=K, D=SWEEP_DEFAULT_D, N=SWEEP_DEFAULT_N, m=args.m,
                        epsilon=SWEEP_DEFAULT_EPSILON,
                        signal_std=signal_std,
                        noise_std=noise_std,
                        seed=seed,
                    )

                for f, c in PROMISING_COMBOS:
                    name = combo_id(f, c)
                    legend = combo_legend(f, c)
                    try:
                        err, elapsed = run_combo(
                            f, c, hmm, jpts,
                            K=K, max_iter=args.max_iter, tol=args.tol, seed=seed,
                        )
                        axis_out["errors"][name][-1].append(err)
                        axis_out["times"][name][-1].append(elapsed)
                        print(
                            f"    {legend:28s} seed={seed}  C={err:.4f}  "
                            f"t={elapsed:.2f}s",
                            flush=True,
                        )
                    except Exception as e:
                        print(
                            f"    FAIL {legend} seed={seed}: "
                            f"{type(e).__name__}: {e}",
                            flush=True,
                        )

            results["axes"][axis_name] = axis_out
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2))
            print(f"  checkpoint → {out_path}", flush=True)

        print(f"\n  summary {axis_name} (mean C_total):")
        header = f"{'combo':32s}" + "".join(f"{v:>10}" for v in values)
        print("  " + header)
        for f, c in PROMISING_COMBOS:
            name = f"{f}+{c}"
            row = f"  {name:32s}"
            for i in range(len(values)):
                errs = axis_out["errors"][name][i]
                row += f"{(float(np.mean(errs)) if errs else float('nan')):10.4f}"
            print(row, flush=True)

    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
