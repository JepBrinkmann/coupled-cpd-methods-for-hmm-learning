"""
Noise panel: sync_cpd vs cpd_als under additive observation noise.

Continuous→bin protocol matching ``jpt_noise_tensors`` / ``jpt_noise_recovery``:
score vs clean O; axis is power SNR ``σ_sig²/σ_n²`` from ∞ down to 0.1.

Default SNR grid (∞ always included)::

    100, 50, 10, 5, 1, 0.5, 0.1

Usage::

    python tests/smoke/smoke_noise_sync_panel.py
    python tests/smoke/smoke_noise_sync_panel.py --runs 5 --snr-values 100 50 10 5 1 0.5 0.1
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
from hmm_lib.utils.emissions.continuous import (
    default_signal_std,
    noise_std_from_snr,
)
from hmm_lib.utils.matching.permutation import align_fit_result
from hmm_lib.utils.metrics import hmm_error
from tests.analysis.jpt_noise_tensors import DEFAULT_SNR_VALUES
from tests.common.sweep_common import (
    SWEEP_DEFAULT_D,
    SWEEP_DEFAULT_EPSILON,
    SWEEP_DEFAULT_K,
    SWEEP_DEFAULT_M,
    SWEEP_DEFAULT_MAX_ITER,
    SWEEP_DEFAULT_N,
    SWEEP_DEFAULT_TOL,
    default_data_dir,
)
from tests.sweeps.sweep_noise import make_noise_problem


@dataclass(frozen=True)
class NoiseConfig:
    fit: str
    coupling: str
    use_channel_weights: bool = False

    @property
    def label(self) -> str:
        w = "+w" if self.use_channel_weights else ""
        return f"{self.fit}+{self.coupling}{w}"


# Weights off by default (mild panel: rare basin flips, little gain).
DEFAULT_CONFIGS: Tuple[NoiseConfig, ...] = (
    NoiseConfig("cpd_als", "stacked_nnls"),
    NoiseConfig("sync_cpd", "stacked_nnls"),
    NoiseConfig("cpd_als", "perm_joint"),
    NoiseConfig("sync_cpd", "perm_joint"),
    NoiseConfig("cpd_als", "probe_consensus"),
    NoiseConfig("sync_cpd", "probe_consensus"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--K", type=int, default=SWEEP_DEFAULT_K)
    p.add_argument("--D", type=int, default=SWEEP_DEFAULT_D)
    p.add_argument("--N", type=int, default=SWEEP_DEFAULT_N)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=SWEEP_DEFAULT_EPSILON)
    p.add_argument(
        "--snr-values", type=float, nargs="+", default=None,
        help="Finite power-SNR grid (∞ always prepended). "
             f"Default: {list(DEFAULT_SNR_VALUES)}.",
    )
    p.add_argument("--include-weights", action="store_true",
                   help="Also run use_channel_weights=True variants.")
    p.add_argument("--max-iter", type=int, default=SWEEP_DEFAULT_MAX_ITER)
    p.add_argument("--tol", type=float, default=SWEEP_DEFAULT_TOL)
    p.add_argument("--perm-method", type=str, default="brute")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=str, default=None)
    return p.parse_args()


def run_one(
    cfg: NoiseConfig,
    hmm,
    jpts,
    data,
    args: argparse.Namespace,
    seed: int,
) -> Tuple[float, float, Optional[float]]:
    rho = 0.85 if cfg.coupling in ("soft_probe", "probe_consensus") else 0.0
    kw = dict(
        K=args.K,
        max_iter=args.max_iter,
        tol=args.tol,
        perm_method=args.perm_method,
        store_jpt_recon_history=False,
        verbose=False,
        rng=np.random.default_rng(seed + 40_000),
        alpha=0.95,
        rho=rho,
        use_channel_weights=cfg.use_channel_weights,
        sync_alpha=0.95,
    )
    if cfg.coupling == "perm_joint":
        kw["md_inner"] = 2
    solver = make_solver(cfg.fit, cfg.coupling, **kw)
    t0 = time.perf_counter()
    if cfg.fit == "sync_cpd":
        cross_pairs = JPTBuilder.cross_channel_pairs(data, D=args.D).M
        res = solver.fit(jpts, cross_pairs=cross_pairs)
    else:
        res = solver.fit(jpts)
    elapsed = time.perf_counter() - t0
    aligned = align_fit_result(res, hmm, method=args.perm_method)
    err = float(hmm_error(hmm, aligned)["total"])
    sync_frac = None
    if res.sync_apply_history:
        sync_frac = float(np.mean(res.sync_apply_history))
    return err, elapsed, sync_frac


def _snr_label(snr: float) -> str:
    if not np.isfinite(snr):
        return "inf"
    return f"{snr:g}"


def main() -> None:
    args = parse_args()
    signal_std = float(default_signal_std(args.K))
    finite = (
        list(args.snr_values) if args.snr_values is not None
        else list(DEFAULT_SNR_VALUES)
    )
    snr_axis = [float("inf")] + [float(s) for s in finite]
    noise_stds = [noise_std_from_snr(signal_std, s) for s in snr_axis]

    configs = list(DEFAULT_CONFIGS)
    if args.include_weights:
        extras = [
            NoiseConfig(c.fit, c.coupling, use_channel_weights=True)
            for c in DEFAULT_CONFIGS
        ]
        configs.extend(extras)

    print(
        f"noise sync panel: K={args.K} D={args.D} N={args.N} m={args.m} "
        f"σ_sig={signal_std:.4f} SNR=[{', '.join(_snr_label(s) for s in snr_axis)}] "
        f"runs={args.runs}"
    )
    print(f"{'config':<40} {'SNR':>8} {'C_tot':>10} {'time':>8} {'sync%':>7}")
    print("-" * 80)

    results: Dict[str, Dict] = {}
    for snr, noise_std in zip(snr_axis, noise_stds):
        for cfg in configs:
            key = cfg.label
            cell = results.setdefault(key, {
                "fit": cfg.fit,
                "coupling": cfg.coupling,
                "use_channel_weights": cfg.use_channel_weights,
                "by_snr": {},
            })
            errs: List[float] = []
            times: List[float] = []
            sync_fracs: List[float] = []
            for r in range(args.runs):
                seed = args.seed + r
                hmm, jpts, data = make_noise_problem(
                    K=args.K, D=args.D, N=args.N, m=args.m,
                    epsilon=args.epsilon,
                    signal_std=signal_std,
                    noise_std=noise_std,
                    seed=seed,
                )
                err, elapsed, sync_frac = run_one(
                    cfg, hmm, jpts, data, args, seed,
                )
                errs.append(err)
                times.append(elapsed)
                if sync_frac is not None:
                    sync_fracs.append(sync_frac)

            mean_err = float(np.mean(errs))
            mean_time = float(np.mean(times))
            mean_sync = float(np.mean(sync_fracs)) if sync_fracs else None
            cell["by_snr"][_snr_label(snr)] = {
                "snr": snr if np.isfinite(snr) else None,
                "noise_std": noise_std,
                "err": errs,
                "time": times,
                "sync_frac": sync_fracs,
                "mean_err": mean_err,
                "std_err": float(np.std(errs, ddof=0)),
                "mean_time": mean_time,
                "mean_sync_frac": mean_sync,
            }
            sync_str = f"{100 * mean_sync:5.1f}" if mean_sync is not None else "   —"
            print(
                f"{key:<40} {_snr_label(snr):>8} {mean_err:10.4f} "
                f"{mean_time:8.2f}s {sync_str:>6}%",
                flush=True,
            )

    out_path = args.output or os.path.join(
        default_data_dir("analysis"), "noise_sync_panel.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "meta": {
            "K": args.K,
            "D": args.D,
            "N": args.N,
            "m": args.m,
            "epsilon": args.epsilon,
            "signal_std": signal_std,
            "snr_values": [_snr_label(s) for s in snr_axis],
            "noise_stds": noise_stds,
            "runs": args.runs,
            "seed": args.seed,
            "score_target": "clean_O",
            "axis": "SNR = σ_sig²/σ_n²",
            "configs": [c.label for c in configs],
        },
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
