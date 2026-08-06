"""
Focused panel: sync_cpd vs cpd_als across emission spread.

Uses the three best couplings from the mild combo benchmark
(probe_consensus, stacked_nnls, perm_joint).  Reports C_total, wall time,
and sync_apply_fraction (fraction of outer iters where pairwise sync ran).

Usage::

    python tests/smoke/smoke_sync_panel.py
    python tests/smoke/smoke_sync_panel.py --runs 5 --spread-values 1.0 1.25 1.5 1.75 2.0
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib.core.jpt import JPTBuilder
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
    add_jpt_cache_cli_args,
    default_data_dir,
    jpt_cache_kwargs_from_args,
    make_problem,
)

# Top couplings from mild combo (sync_cpd+probe_consensus best at ~0.0126).
PROMISING_COUPLINGS: Tuple[str, ...] = (
    "probe_consensus",
    "stacked_nnls",
    "perm_joint",
)


@dataclass(frozen=True)
class PanelConfig:
    fit: str
    coupling: str

    @property
    def label(self) -> str:
        return f"{self.fit}+{self.coupling}"


def default_configs() -> Tuple[PanelConfig, ...]:
    out: List[PanelConfig] = []
    for coupling in PROMISING_COUPLINGS:
        out.append(PanelConfig("cpd_als", coupling))
        out.append(PanelConfig("sync_cpd", coupling))
    return tuple(out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--K", type=int, default=SWEEP_DEFAULT_K)
    p.add_argument("--D", type=int, default=SWEEP_DEFAULT_D)
    p.add_argument("--N", type=int, default=SWEEP_DEFAULT_N)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=SWEEP_DEFAULT_EPSILON)
    p.add_argument(
        "--spread-values",
        type=float,
        nargs="+",
        default=[1.0, 1.25, 1.5, 1.75, 2.0],
    )
    p.add_argument("--max-iter", type=int, default=SWEEP_DEFAULT_MAX_ITER)
    p.add_argument("--tol", type=float, default=SWEEP_DEFAULT_TOL)
    p.add_argument("--perm-method", type=str, default="brute")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=str, default=None)
    add_jpt_cache_cli_args(p)
    return p.parse_args()


def run_one(
    cfg: PanelConfig,
    hmm,
    jpts,
    data,
    args: argparse.Namespace,
    seed: int,
    *,
    cross_pairs: Optional[np.ndarray] = None,
) -> Tuple[float, float, Optional[float], int]:
    """Return (C_total, elapsed_s, sync_apply_fraction, n_iter)."""
    rho = 0.85 if cfg.coupling in ("soft_probe", "probe_consensus", "soft_perm") else 0.0
    kw = dict(
        K=args.K,
        max_iter=args.max_iter,
        tol=args.tol,
        perm_method=args.perm_method,
        store_jpt_recon_history=False,
        verbose=False,
        rng=np.random.default_rng(seed + 20_000),
        alpha=0.95,
        rho=rho,
        sync_alpha=0.95,
    )
    if cfg.coupling == "perm_joint":
        kw["md_inner"] = 2
    solver = make_solver(cfg.fit, cfg.coupling, **kw)
    t0 = time.perf_counter()
    if cfg.fit == "sync_cpd":
        pairs = cross_pairs
        if pairs is None:
            pairs = JPTBuilder.cross_channel_pairs(data, D=args.D).M
        res = solver.fit(jpts, cross_pairs=pairs)
    else:
        res = solver.fit(jpts)
    elapsed = time.perf_counter() - t0
    aligned = align_fit_result(res, hmm, method=args.perm_method)
    err = float(hmm_error(hmm, aligned)["total"])
    sync_frac = None
    if res.sync_apply_history:
        sync_frac = float(np.mean(res.sync_apply_history))
    return err, elapsed, sync_frac, res.n_iter


def main() -> None:
    args = parse_args()
    cache_kw = jpt_cache_kwargs_from_args(args)
    configs = default_configs()
    results: Dict[str, Dict] = {}

    print(
        f"sync spread panel: K={args.K} D={args.D} N={args.N} m={args.m} "
        f"ε={args.epsilon} spreads={args.spread_values} runs={args.runs}"
    )
    print(f"{'config':<36} {'spread':>6} {'C_tot':>10} {'time':>8} "
          f"{'sync%':>7} {'iters':>6}")
    print("-" * 80)

    for spread in args.spread_values:
        for r in range(args.runs):
            seed = args.seed + r
            hmm, jpts, data, _ = make_problem(
                args.K, args.D, args.N, args.m,
                epsilon=args.epsilon,
                emission_spread=spread,
                seed=seed,
                **cache_kw,
            )
            cross_pairs = JPTBuilder.cross_channel_pairs(data, D=args.D).M
            for cfg in configs:
                err, elapsed, sync_frac, n_iter = run_one(
                    cfg, hmm, jpts, data, args, seed,
                    cross_pairs=cross_pairs,
                )
                key = cfg.label
                cell = results.setdefault(key, {
                    "fit": cfg.fit,
                    "coupling": cfg.coupling,
                    "by_spread": {},
                })
                bucket = cell["by_spread"].setdefault(str(spread), {
                    "err": [], "time": [], "sync_frac": [], "n_iter": [],
                })
                bucket["err"].append(err)
                bucket["time"].append(elapsed)
                if sync_frac is not None:
                    bucket["sync_frac"].append(sync_frac)
                bucket["n_iter"].append(n_iter)

        for cfg in configs:
            key = cfg.label
            bucket = results[key]["by_spread"][str(spread)]
            mean_err = float(np.mean(bucket["err"]))
            mean_time = float(np.mean(bucket["time"]))
            sync_fracs = bucket["sync_frac"]
            mean_sync = float(np.mean(sync_fracs)) if sync_fracs else None
            mean_iters = float(np.mean(bucket["n_iter"]))
            bucket.update({
                "mean_err": mean_err,
                "std_err": float(np.std(bucket["err"], ddof=0)),
                "mean_time": mean_time,
                "mean_sync_frac": mean_sync,
                "mean_iters": mean_iters,
            })
            sync_str = f"{100 * mean_sync:5.1f}" if mean_sync is not None else "   —"
            print(
                f"{key:<36} {spread:6.2f} {mean_err:10.4f} {mean_time:8.2f}s "
                f"{sync_str:>6}% {mean_iters:6.0f}"
            )

    out_path = args.output or os.path.join(
        default_data_dir("analysis"), "sync_spread_panel.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "meta": {
            "K": args.K,
            "D": args.D,
            "N": args.N,
            "m": args.m,
            "epsilon": args.epsilon,
            "spread_values": args.spread_values,
            "runs": args.runs,
            "seed": args.seed,
            "couplings": list(PROMISING_COUPLINGS),
        },
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
