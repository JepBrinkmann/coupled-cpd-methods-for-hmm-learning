"""
Multi-regime stability screen for competitive fit × coupling combos.

Runs taxonomy fits 1–3 × couplings a–h across several HMM regimes and ranks
combos by robust error (mean over regimes, then worst-regime mean). Use the
top couplings per fit as overnight “stability spares” alongside the promising
panel defaults (1b / 2c / 3c).

Usage::

    python tests/smoke/smoke_combo_stability.py
    python tests/smoke/smoke_combo_stability.py --runs 3 --max-iter 500
    python tests/smoke/smoke_combo_stability.py --fits cpd_als_extrap --top 2
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib.solvers.coupled.naming import combo_id, combo_legend
from hmm_lib.solvers.coupled.registry import (
    COUPLING_BLOCK_ORDER,
    FIT_BLOCK_ORDER,
    FIT_BLOCKS,
    COUPLING_BLOCKS,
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
    default_data_dir, default_output_dir,
    default_perm_method,
    jpt_cache_kwargs_from_args,
    make_problem,
)


@dataclass(frozen=True)
class Regime:
    name: str
    K: int = SWEEP_DEFAULT_K
    D: int = SWEEP_DEFAULT_D
    N: int = SWEEP_DEFAULT_N
    m: int = SWEEP_DEFAULT_M
    epsilon: float = SWEEP_DEFAULT_EPSILON
    emission_spread: float = SWEEP_DEFAULT_EMISSION_SPREAD


# Mild + axes that historically reorder methods.
DEFAULT_REGIMES: Tuple[Regime, ...] = (
    Regime("mild"),
    Regime("hard_spread", emission_spread=1.0),
    Regime("very_hard_spread", emission_spread=0.8),
    Regime("high_eps", epsilon=0.4),
    Regime("low_m", m=50_000),
    Regime("more_states", K=6),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=3, help="Seeds per regime.")
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--tol", type=float, default=SWEEP_DEFAULT_TOL)
    p.add_argument("--perm-method", type=str, default="brute")
    p.add_argument("--align-reference", type=str, default="prev_T")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fits",
        nargs="*",
        default=None,
        help="Fit blocks (default: competitive 1–3).",
    )
    p.add_argument(
        "--couplings",
        nargs="*",
        default=None,
        help="Coupling blocks (default: competitive a–h).",
    )
    p.add_argument(
        "--top",
        type=int,
        default=2,
        help="Recommend this many couplings per fit for overnight spares.",
    )
    p.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="JSON path (default: tests/output/data/analysis/combo_stability.json).",
    )
    p.add_argument(
        "--output-txt",
        type=str,
        default=None,
        help="Table path (default: …/combo_stability_tables.txt).",
    )
    add_jpt_cache_cli_args(p)
    return p.parse_args()


def _solver_kwargs(fit: str, coupling: str, args: argparse.Namespace, K: int, seed: int) -> dict:
    # CLI default ``brute`` means the sweep policy (brute through
    # DEFAULT_PERM_BRUTE_MAX_K); explicit qap/hungarian/spectral are honored.
    perm = (
        default_perm_method(K)
        if args.perm_method == "brute"
        else args.perm_method
    )
    kw = dict(
        K=K,
        max_iter=args.max_iter,
        tol=args.tol,
        perm_method=perm,
        align_reference=args.align_reference,
        store_jpt_recon_history=False,
        verbose=False,
        rng=np.random.default_rng(seed + 10_000),
        alpha=0.95,
        rho=0.85 if coupling in ("soft_probe", "probe_consensus") else 0.0,
    )
    if fit == "cpd_als_extrap":
        kw["momentum_beta"] = 0.1
    if coupling == "perm_joint":
        kw["md_inner"] = 2
    return kw


def run_cell(
    fit: str,
    coupling: str,
    hmm,
    jpts,
    args: argparse.Namespace,
    seed: int,
) -> Tuple[float, float]:
    sol = make_solver(fit, coupling, **_solver_kwargs(fit, coupling, args, hmm.K, seed))
    t0 = time.perf_counter()
    res = sol.fit(jpts)
    elapsed = time.perf_counter() - t0
    perm = (
        default_perm_method(hmm.K)
        if args.perm_method == "brute"
        else args.perm_method
    )
    aligned = align_fit_result(res, hmm, method=perm)
    err = float(hmm_error(hmm, aligned)["total"])
    return err, elapsed


def _rank_key(stats: dict) -> Tuple[float, float, float]:
    """Lower is better: mean over regimes, then worst regime, then std."""
    return (
        float(stats["mean_over_regimes"]),
        float(stats["worst_regime_mean"]),
        float(stats["std_over_regimes"]),
    )


def main() -> int:
    args = parse_args()
    fits = list(args.fits) if args.fits else list(FIT_BLOCK_ORDER)
    couplings = list(args.couplings) if args.couplings else list(COUPLING_BLOCK_ORDER)
    for f in fits:
        if f not in FIT_BLOCKS:
            print(f"unknown fit {f!r}", file=sys.stderr)
            return 2
    for c in couplings:
        if c not in COUPLING_BLOCKS:
            print(f"unknown coupling {c!r}", file=sys.stderr)
            return 2

    out_dir = default_data_dir("analysis")
    os.makedirs(out_dir, exist_ok=True)
    json_path = args.output_json or os.path.join(out_dir, "combo_stability.json")
    txt_path = args.output_txt or os.path.join(out_dir, "combo_stability_tables.txt")
    cache_kw = jpt_cache_kwargs_from_args(args)

    # cell -> regime -> {err: [...], time: [...]}
    raw: Dict[str, Dict[str, Dict[str, List[float]]]] = {}

    n_jobs = len(fits) * len(couplings) * len(DEFAULT_REGIMES) * args.runs
    done = 0
    t_all = time.perf_counter()
    print(
        f"Stability smoke: {len(fits)} fits × {len(couplings)} couplings × "
        f"{len(DEFAULT_REGIMES)} regimes × {args.runs} seeds = {n_jobs} fits",
        flush=True,
    )

    for reg in DEFAULT_REGIMES:
        print(f"\n=== regime {reg.name}  "
              f"(K={reg.K} D={reg.D} N={reg.N} m={reg.m} "
              f"eps={reg.epsilon} spread={reg.emission_spread}) ===",
              flush=True)
        for run in range(args.runs):
            seed = args.seed + run
            hmm, jpts, _, _jpt = make_problem(
                K=reg.K, D=reg.D, N=reg.N, m=reg.m,
                epsilon=reg.epsilon, emission_spread=reg.emission_spread,
                seed=seed, **cache_kw,
            )
            for fit in fits:
                for coupling in couplings:
                    key = f"{fit}+{coupling}"
                    raw.setdefault(key, {}).setdefault(
                        reg.name, {"err": [], "time": []},
                    )
                    err, elapsed = run_cell(fit, coupling, hmm, jpts, args, seed)
                    raw[key][reg.name]["err"].append(err)
                    raw[key][reg.name]["time"].append(elapsed)
                    done += 1
                    if done % 10 == 0 or done == n_jobs:
                        print(
                            f"  [{done}/{n_jobs}] {key:32s} "
                            f"{reg.name} seed={seed} C={err:.4f} ({elapsed:.1f}s)",
                            flush=True,
                        )

    # Aggregate
    summary: Dict[str, dict] = {}
    for key, by_reg in raw.items():
        reg_means = []
        reg_stds = []
        per_regime = {}
        for rname, cell in by_reg.items():
            errs = np.asarray(cell["err"], dtype=float)
            per_regime[rname] = {
                "mean": float(np.mean(errs)),
                "std": float(np.std(errs)),
                "median": float(np.median(errs)),
                "err": [float(x) for x in errs],
                "time_mean": float(np.mean(cell["time"])),
            }
            reg_means.append(per_regime[rname]["mean"])
            reg_stds.append(per_regime[rname]["std"])
        reg_means_a = np.asarray(reg_means, dtype=float)
        summary[key] = {
            "per_regime": per_regime,
            "mean_over_regimes": float(np.mean(reg_means_a)),
            "std_over_regimes": float(np.std(reg_means_a)),
            "worst_regime_mean": float(np.max(reg_means_a)),
            "best_regime_mean": float(np.min(reg_means_a)),
            "mean_within_regime_std": float(np.mean(reg_stds)),
        }

    # Per-fit ranking
    recommendations: Dict[str, List[dict]] = {}
    panel_default = {
        "cpd_als": "stacked_nnls",       # 1b
        "hybrid": "stacked_pinv",        # 2c
        "cpd_als_extrap": "stacked_pinv",  # 3c
    }
    lines: List[str] = []
    lines.append("Combo stability screen")
    lines.append(
        f"runs/regime={args.runs}  max_iter={args.max_iter}  "
        f"regimes={[r.name for r in DEFAULT_REGIMES]}"
    )
    lines.append("")
    lines.append(
        f"{'combo':28s} {'mean':>8s} {'worst':>8s} {'std_reg':>8s}  regimes→"
    )
    lines.append("-" * 100)

    for fit in fits:
        ranked = []
        for coupling in couplings:
            key = f"{fit}+{coupling}"
            ranked.append((key, summary[key]))
        ranked.sort(key=lambda kv: _rank_key(kv[1]))

        lines.append(f"\n# fit {fit}")
        recs = []
        for key, st in ranked:
            coup = key.split("+", 1)[1]
            tid = combo_id(fit, coup) if fit in FIT_BLOCK_ORDER else "?"
            mark = ""
            if panel_default.get(fit) == coup:
                mark = "  [panel default]"
            lines.append(
                f"{tid or '?':4s} {key:28s} "
                f"{st['mean_over_regimes']:8.4f} "
                f"{st['worst_regime_mean']:8.4f} "
                f"{st['std_over_regimes']:8.4f}{mark}"
            )
            # detail
            bits = " ".join(
                f"{rn}={st['per_regime'][rn]['mean']:.3f}"
                for rn in [r.name for r in DEFAULT_REGIMES]
            )
            lines.append(f"     {bits}")

        # Top-N couplings that are not soft_probe (known fragile) unless all bad
        picks = []
        for key, st in ranked:
            coup = key.split("+", 1)[1]
            if coup == "soft_probe":
                continue
            picks.append({
                "key": key,
                "coupling": coup,
                "id": combo_id(fit, coup),
                "legend": combo_legend(fit, coup),
                "mean_over_regimes": st["mean_over_regimes"],
                "worst_regime_mean": st["worst_regime_mean"],
                "is_panel_default": panel_default.get(fit) == coup,
            })
            if len(picks) >= args.top:
                break
        recommendations[fit] = picks
        lines.append("  → overnight spares / panel check: " + ", ".join(
            f"{p['id']} ({p['coupling']}, mean={p['mean_over_regimes']:.4f}, "
            f"worst={p['worst_regime_mean']:.4f})"
            for p in picks
        ))

    text = "\n".join(lines) + "\n"
    print("\n" + text, flush=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    payload = {
        "meta": {
            "runs": args.runs,
            "max_iter": args.max_iter,
            "seed": args.seed,
            "fits": fits,
            "couplings": couplings,
            "regimes": [r.__dict__ for r in DEFAULT_REGIMES],
            "elapsed_s": time.perf_counter() - t_all,
            "rank": "mean_over_regimes, then worst_regime_mean, then std_over_regimes",
            "panel_defaults": panel_default,
        },
        "summary": summary,
        "recommendations": recommendations,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote {txt_path}", flush=True)
    print(f"Wrote {json_path}", flush=True)
    print(f"Total wall {time.perf_counter() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
