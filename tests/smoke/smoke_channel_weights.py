"""
Channel-weights on/off panel: 4 fits × all couplings × {False, True}.

Fits: taxonomy 1–3 (als, struct, extrap) + sync_cpd.
Couplings: competitive a–h plus experimental soft_perm / struct_T / em_bridge.

Mild regime defaults (K=4, D=30, N=5, m=1e6, ε=0.1, spread=2.0).
Reports mean C_total for weights off/on and Δ = on − off.

Usage::

    python tests/smoke/smoke_channel_weights.py
    python tests/smoke/smoke_channel_weights.py --runs 5 --m 1000000
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib.core.jpt import JPTBuilder
from hmm_lib.solvers.coupled.registry import (
    COUPLING_BLOCK_EXPERIMENTAL,
    COUPLING_BLOCK_ORDER,
    COUPLING_BLOCKS,
    FIT_BLOCKS,
    make_solver,
)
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
    add_jpt_cache_cli_args,
    default_data_dir,
    jpt_cache_kwargs_from_args,
    make_problem,
)

# Competitive fits 1–3 + sync (promoted to the weights panel).
PANEL_FITS: Tuple[str, ...] = (
    "cpd_als",
    "hybrid",
    "cpd_als_extrap",
    "sync_cpd",
)

# Couplings that actually read use_channel_weights (g does not).
WEIGHT_AWARE_COUPLINGS = frozenset({
    "soft_probe",
    "stacked_nnls",
    "stacked_pinv",
    "stacked_mirror",
    "manifold_pg",
    "combined_form2",
    "perm_joint",
    "soft_perm",
    "struct_T",
    "em_bridge",
})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--K", type=int, default=SWEEP_DEFAULT_K)
    p.add_argument("--D", type=int, default=SWEEP_DEFAULT_D)
    p.add_argument("--N", type=int, default=SWEEP_DEFAULT_N)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=SWEEP_DEFAULT_EPSILON)
    p.add_argument(
        "--emission-spread", type=float, default=SWEEP_DEFAULT_EMISSION_SPREAD,
    )
    p.add_argument("--max-iter", type=int, default=SWEEP_DEFAULT_MAX_ITER)
    p.add_argument("--tol", type=float, default=SWEEP_DEFAULT_TOL)
    p.add_argument("--perm-method", type=str, default="brute")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fits", nargs="*", default=None,
        help=f"Override fits (default: {list(PANEL_FITS)}).",
    )
    p.add_argument(
        "--couplings", nargs="*", default=None,
        help="Override couplings (default: a–h + experimental).",
    )
    p.add_argument(
        "--competitive-only", action="store_true",
        help="Skip experimental couplings soft_perm / struct_T / em_bridge.",
    )
    p.add_argument("--output", type=str, default=None)
    add_jpt_cache_cli_args(p)
    return p.parse_args()


def _solver_kwargs(
    fit: str,
    coupling: str,
    args: argparse.Namespace,
    seed: int,
    *,
    use_channel_weights: bool,
) -> dict:
    rho = 0.85 if coupling in ("soft_probe", "probe_consensus", "soft_perm") else 0.0
    kw = dict(
        K=args.K,
        max_iter=args.max_iter,
        tol=args.tol,
        perm_method=args.perm_method,
        store_jpt_recon_history=False,
        verbose=False,
        rng=np.random.default_rng(seed + 30_000),
        alpha=0.95,
        rho=rho,
        use_channel_weights=use_channel_weights,
        sync_alpha=0.95,
    )
    if fit == "cpd_als_extrap":
        kw["momentum_beta"] = 0.1
    if coupling == "struct_T":
        kw.update(lambda_T=0.05, lambda_A=0.1, md_step_T=0.2, md_inner=3)
    elif coupling == "em_bridge":
        kw["momentum_beta"] = 0.0
    elif coupling == "perm_joint":
        kw["md_inner"] = 2
    elif coupling == "soft_perm":
        kw["md_inner"] = 3
    return kw


def run_one(
    fit: str,
    coupling: str,
    hmm,
    jpts,
    data,
    args: argparse.Namespace,
    seed: int,
    *,
    use_channel_weights: bool,
    cross_pairs: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    kw = _solver_kwargs(
        fit, coupling, args, seed, use_channel_weights=use_channel_weights,
    )
    solver = make_solver(fit, coupling, **kw)
    t0 = time.perf_counter()
    if fit == "sync_cpd":
        pairs = cross_pairs
        if pairs is None:
            pairs = JPTBuilder.cross_channel_pairs(data, D=args.D).M
        res = solver.fit(jpts, cross_pairs=pairs)
    else:
        res = solver.fit(jpts)
    elapsed = time.perf_counter() - t0
    aligned = align_fit_result(res, hmm, method=args.perm_method)
    err = float(hmm_error(hmm, aligned)["total"])
    return err, elapsed


def main() -> None:
    args = parse_args()
    fits = list(args.fits) if args.fits else list(PANEL_FITS)
    if args.couplings:
        couplings = list(args.couplings)
    else:
        couplings = list(COUPLING_BLOCK_ORDER)
        if not args.competitive_only:
            couplings.extend(COUPLING_BLOCK_EXPERIMENTAL)

    for f in fits:
        if f not in FIT_BLOCKS:
            raise SystemExit(f"unknown fit {f!r}")
    for c in couplings:
        if c not in COUPLING_BLOCKS:
            raise SystemExit(f"unknown coupling {c!r}")

    n_cells = len(fits) * len(couplings) * 2
    print(
        f"channel-weights panel: K={args.K} D={args.D} N={args.N} m={args.m} "
        f"ε={args.epsilon} spread={args.emission_spread} runs={args.runs}"
    )
    print(
        f"{len(fits)} fits × {len(couplings)} couplings × 2 weight modes "
        f"= {n_cells} cells × {args.runs} runs "
        f"= {n_cells * args.runs} fits"
    )
    print(f"fits: {fits}")
    print(f"couplings: {couplings}")
    print(
        "weight-aware couplings: "
        f"{sorted(WEIGHT_AWARE_COUPLINGS & set(couplings))}"
    )
    print(
        "note: probe_consensus ignores use_channel_weights "
        "(hard trim, not soft/stacked aggregation)\n"
    )

    cache_kw = jpt_cache_kwargs_from_args(args)
    problems = []
    for r in range(args.runs):
        seed = args.seed + r
        print(f"Generating problem seed={seed} ...", flush=True)
        hmm, jpts, data, _ = make_problem(
            args.K, args.D, args.N, args.m,
            epsilon=args.epsilon,
            emission_spread=args.emission_spread,
            seed=seed,
            **cache_kw,
        )
        cross_pairs = JPTBuilder.cross_channel_pairs(data, D=args.D).M
        problems.append((seed, hmm, jpts, data, cross_pairs))

    results: Dict[str, Dict] = {}
    print(f"\n{'config':<44} {'w':>5} {'C_tot':>10} {'time':>8}")
    print("-" * 72)

    for fit in fits:
        for coupling in couplings:
            base = f"{fit}+{coupling}"
            cell = results.setdefault(base, {
                "fit": fit,
                "coupling": coupling,
                "weight_aware": coupling in WEIGHT_AWARE_COUPLINGS,
                "off": {"err": [], "time": []},
                "on": {"err": [], "time": []},
            })
            for use_w, bucket_key in ((False, "off"), (True, "on")):
                for seed, hmm, jpts, data, cross_pairs in problems:
                    err, elapsed = run_one(
                        fit, coupling, hmm, jpts, data, args, seed,
                        use_channel_weights=use_w,
                        cross_pairs=cross_pairs,
                    )
                    cell[bucket_key]["err"].append(err)
                    cell[bucket_key]["time"].append(elapsed)
                mean_err = float(np.mean(cell[bucket_key]["err"]))
                mean_time = float(np.mean(cell[bucket_key]["time"]))
                cell[bucket_key]["mean_err"] = mean_err
                cell[bucket_key]["std_err"] = float(
                    np.std(cell[bucket_key]["err"], ddof=0),
                )
                cell[bucket_key]["mean_time"] = mean_time
                print(
                    f"{base:<44} {'on' if use_w else 'off':>5} "
                    f"{mean_err:10.4f} {mean_time:8.2f}s",
                    flush=True,
                )

            off_m = cell["off"]["mean_err"]
            on_m = cell["on"]["mean_err"]
            delta = on_m - off_m
            rel = delta / max(off_m, 1e-15)
            cell["delta_err"] = delta
            cell["rel_delta"] = rel
            tag = "" if cell["weight_aware"] else "  [weights unused]"
            print(
                f"{'':44} {'Δ':>5} {delta:+10.4f} "
                f"({100 * rel:+.1f}%){tag}",
                flush=True,
            )

    out_path = args.output or os.path.join(
        default_data_dir("analysis"), "channel_weights_panel.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "meta": {
            "K": args.K,
            "D": args.D,
            "N": args.N,
            "m": args.m,
            "epsilon": args.epsilon,
            "emission_spread": args.emission_spread,
            "runs": args.runs,
            "seed": args.seed,
            "fits": fits,
            "couplings": couplings,
            "weight_formula": "w_n ∝ max(eps, 1 - emission_overlap_metric(O_n))",
            "weight_aware_couplings": sorted(WEIGHT_AWARE_COUPLINGS),
        },
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Compact summary table: mean Δ by coupling (avg over fits)
    print("\n=== mean Δ (on − off) by coupling, averaged over fits ===")
    for coupling in couplings:
        deltas = [
            results[f"{fit}+{coupling}"]["delta_err"]
            for fit in fits
            if f"{fit}+{coupling}" in results
        ]
        aware = "yes" if coupling in WEIGHT_AWARE_COUPLINGS else "no "
        print(
            f"  {coupling:<20} aware={aware}  "
            f"mean_Δ={float(np.mean(deltas)):+.4f}"
        )

    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
