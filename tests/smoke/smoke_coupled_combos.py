"""
Benchmark every coupled fit × coupling combo (mild regime).

Defaults match overnight sweeps: K=4, D=30, N=5, m=1e6, ε=0.1,
emission_spread=2.0, max_iter=1000. Reports mean ± std of C_total and
wall time over ``--runs`` independent problem seeds.

Usage::

    python tests/smoke/smoke_coupled_combos.py
    python tests/smoke/smoke_coupled_combos.py --runs 5 --m 1000000
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib.solvers.coupled.registry import (
    COUPLING_BLOCK_EXPERIMENTAL,
    COUPLING_BLOCK_ORDER,
    COUPLING_BLOCKS,
    FIT_BLOCK_EXPERIMENTAL,
    FIT_BLOCK_ORDER,
    FIT_BLOCKS,
    make_solver,
)
from hmm_lib.core.jpt import JPTBuilder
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
    jpt_cache_kwargs_from_args,
    make_problem,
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
        "--emission-spread", type=float, default=SWEEP_DEFAULT_EMISSION_SPREAD,
    )
    p.add_argument("--max-iter", type=int, default=SWEEP_DEFAULT_MAX_ITER)
    p.add_argument("--tol", type=float, default=SWEEP_DEFAULT_TOL)
    p.add_argument("--perm-method", type=str, default="brute")
    p.add_argument(
        "--align-reference",
        type=str,
        default="prev_T",
        choices=("prev_T", "medoid", "first"),
        help="T-probe alignment reference (default: prev_T).",
    )
    p.add_argument("--seed", type=int, default=0, help="Base seed for runs.")
    p.add_argument(
        "--fits",
        nargs="*",
        default=None,
        help="Fit blocks to run (default: taxonomy order). E.g. --fits joint",
    )
    p.add_argument(
        "--couplings",
        nargs="*",
        default=None,
        help="Coupling blocks to run (default: all).",
    )
    p.add_argument(
        "--include-experimental",
        action="store_true",
        help="Also run FIT_BLOCK_EXPERIMENTAL fits (cyclic, form2_mm).",
    )
    p.add_argument(
        "--merge-json",
        type=str,
        default=None,
        help="Optional existing coupled_combo_mild.json to merge (skip done cells).",
    )
    p.add_argument(
        "--output", type=str, default=None,
        help="Optional path to write the summary table (default under tests/output/).",
    )
    add_jpt_cache_cli_args(p)
    return p.parse_args()


def run_combo(
    fit: str,
    coupling: str,
    hmm,
    jpts,
    data,
    args: argparse.Namespace,
    seed: int,
) -> Tuple[float, float]:
    """Return (C_total, elapsed_s)."""
    kw = dict(
        K=args.K,
        max_iter=args.max_iter,
        tol=args.tol,
        perm_method=args.perm_method,
        align_reference=args.align_reference,
        store_jpt_recon_history=False,
        verbose=False,
        rng=np.random.default_rng(seed + 10_000),
        alpha=0.95,
        rho=0.85 if coupling in ("soft_probe", "probe_consensus", "soft_perm") else 0.0,
    )
    if fit == "joint":
        kw.update(lambda_A=0.05, md_inner=1)
    elif fit == "cpd_als_extrap":
        kw.update(momentum_beta=0.1)
    elif fit == "cpd_cyclic":
        kw.update(o_passes=3)
    elif fit == "form2_mm":
        kw.update(md_step_O=0.1, md_inner=5)
    elif fit == "moment_em":
        kw.update(md_inner=1)
    if coupling == "struct_T":
        kw.update(lambda_T=0.05, lambda_A=0.1, md_step_T=0.2, md_inner=3)
    elif coupling == "em_bridge":
        kw.update(momentum_beta=0.0)
    elif coupling == "perm_joint":
        kw.update(md_inner=2)
    elif coupling == "soft_perm":
        kw.update(md_inner=3)
    solver = make_solver(fit, coupling, **kw)
    t0 = time.perf_counter()
    if fit == "sync_cpd":
        cross_pairs = JPTBuilder.cross_channel_pairs(data, D=args.D).M
        res = solver.fit(jpts, cross_pairs=cross_pairs)
    else:
        res = solver.fit(jpts)
    elapsed = time.perf_counter() - t0
    aligned = align_fit_result(res, hmm, method=args.perm_method)
    err = float(hmm_error(hmm, aligned)["total"])
    return err, elapsed


def _load_merge(path: Optional[str]) -> Dict[str, Dict[str, List[float]]]:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        blob = json.load(f)
    out: Dict[str, Dict[str, List[float]]] = {}
    for name, cell in blob.get("results", {}).items():
        out[name] = {
            "err": list(cell.get("err", [])),
            "time": list(cell.get("time", [])),
        }
    return out


def _write_json(
    path: str,
    meta: dict,
    prior: Dict[str, Dict[str, List[float]]],
    results: Dict[str, Dict[str, List[float]]],
) -> None:
    merged = dict(prior)
    merged.update(results)
    payload = {
        "meta": meta,
        "results": {
            name: {"err": cell["err"], "time": cell["time"]}
            for name, cell in merged.items()
            if cell.get("err")
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> int:
    args = parse_args()
    fits = list(args.fits) if args.fits else list(FIT_BLOCK_ORDER)
    if args.include_experimental:
        for f in FIT_BLOCK_EXPERIMENTAL:
            if f not in fits:
                fits.append(f)
    couplings = list(args.couplings) if args.couplings else list(COUPLING_BLOCK_ORDER)
    for f in fits:
        if f not in FIT_BLOCKS:
            raise SystemExit(
                f"unknown fit block {f!r}; choose from {sorted(FIT_BLOCKS)}"
            )
    for c in couplings:
        if c not in COUPLING_BLOCKS:
            raise SystemExit(
                f"unknown coupling block {c!r}; choose from {COUPLING_BLOCK_ORDER}"
            )
    combos = [(f, c) for f in fits for c in couplings]

    print(
        f"Mild regime combo benchmark: "
        f"K={args.K}, D={args.D}, N={args.N}, m={args.m}, "
        f"ε={args.epsilon}, spread={args.emission_spread}, "
        f"max_iter={args.max_iter}, runs={args.runs}, "
        f"align_reference={args.align_reference}"
    )
    print(f"{len(combos)} combos × {args.runs} runs "
          f"= {len(combos) * args.runs} fits\n")

    # Pre-generate problems so every combo sees the same seeds
    problems = []
    for r in range(args.runs):
        seed = args.seed + r
        print(f"Generating problem seed={seed} (m={args.m}) ...", flush=True)
        t0 = time.perf_counter()
        hmm, jpts, data, _jpt = make_problem(
            K=args.K, D=args.D, N=args.N, m=args.m,
            epsilon=args.epsilon, emission_spread=args.emission_spread,
            seed=seed,
            **jpt_cache_kwargs_from_args(args),
        )
        # Cache hit/miss is handled inside make_problem (tests/output/data/jpt_cache).
        print(f"  ready in {time.perf_counter() - t0:.1f}s", flush=True)
        problems.append((seed, hmm, jpts, data))

    merge_path = args.merge_json
    if merge_path is None:
        # Default: merge previous consolidated mild JSON if present.
        cand = os.path.join(default_data_dir("analysis"), "coupled_combo_mild.json")
        if os.path.isfile(cand):
            merge_path = cand
    prior = _load_merge(merge_path)
    if prior:
        print(f"Merged {len(prior)} prior combo cells from {merge_path}", flush=True)

    results: Dict[str, Dict[str, List[float]]] = {
        f"{f}+{c}": {"err": [], "time": []} for f, c in combos
    }
    for name, cell in prior.items():
        if name in results and len(cell["err"]) >= args.runs:
            results[name] = {
                "err": list(cell["err"][: args.runs]),
                "time": list(cell["time"][: args.runs]),
            }

    fails: List[str] = []
    out_dir = default_data_dir("analysis")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "coupled_combo_mild.json")
    meta = {
        "K": args.K,
        "D": args.D,
        "N": args.N,
        "m": args.m,
        "epsilon": args.epsilon,
        "emission_spread": args.emission_spread,
        "max_iter": args.max_iter,
        "runs": args.runs,
        "align_reference": args.align_reference,
        "seed": args.seed,
    }

    for fit, coupling in combos:
        name = f"{fit}+{coupling}"
        if len(results[name]["err"]) >= args.runs:
            print(f"\n=== {name} === (skip, {len(results[name]['err'])} runs cached)",
                  flush=True)
            continue
        print(f"\n=== {name} ===", flush=True)
        # Restart cell if partially filled.
        results[name] = {"err": [], "time": []}
        for seed, hmm, jpts, data in problems:
            try:
                err, elapsed = run_combo(
                    fit, coupling, hmm, jpts, data, args, seed=seed,
                )
                results[name]["err"].append(err)
                results[name]["time"].append(elapsed)
                print(
                    f"  seed={seed}: C_total={err:.4f}  time={elapsed:.2f}s",
                    flush=True,
                )
            except Exception as e:
                msg = f"{name} seed={seed}: {type(e).__name__}: {e}"
                print(f"  FAIL {msg}", flush=True)
                fails.append(msg)

        # Checkpoint after each combo so kills don't lose progress.
        _write_json(json_path, meta, prior, results)

    # Summary table (sorted by mean C_total)
    lines: List[str] = []
    header = (
        f"{'combo':40s}  {'C_total mean±std':22s}  "
        f"{'time mean±std (s)':22s}  n"
    )
    lines.append("=" * 88)
    lines.append(header)
    lines.append("-" * 88)

    rows = []
    for fit, coupling in combos:
        name = f"{fit}+{coupling}"
        errs = results[name]["err"]
        times = results[name]["time"]
        if not errs:
            lines.append(f"{name:40s}  {'FAILED':22s}  {'':22s}  0")
            continue
        em, es = float(np.mean(errs)), float(np.std(errs))
        tm, ts = float(np.mean(times)), float(np.std(times))
        rows.append((name, em, es, tm, ts, len(errs)))

    rows.sort(key=lambda r: r[1])
    for name, em, es, tm, ts, n in rows:
        lines.append(
            f"{name:40s}  {em:8.4f} ± {es:7.4f}     "
            f"{tm:8.2f} ± {ts:6.2f}      {n}"
        )

    if rows:
        lines.append("-" * 88)
        best_err = rows[0]
        best_time = min(rows, key=lambda r: r[3])
        lines.append(f"Best C_total: {best_err[0]}  ({best_err[1]:.4f})")
        lines.append(f"Fastest:      {best_time[0]}  ({best_time[3]:.2f}s)")

    summary = "\n".join(lines)
    print("\n" + summary)

    out = args.output
    if out is None:
        out = os.path.join(out_dir, "coupled_combo_mild.txt")

    meta_line = (
        f"K={args.K} D={args.D} N={args.N} m={args.m} "
        f"eps={args.epsilon} spread={args.emission_spread} "
        f"max_iter={args.max_iter} runs={args.runs} "
        f"align_reference={args.align_reference}"
    )
    with open(out, "w", encoding="utf-8") as f:
        f.write(meta_line + "\n\n")
        f.write(summary + "\n")
    print(f"\nWrote {out}")

    _write_json(json_path, meta, prior, results)
    print(f"Wrote {json_path}")

    if fails:
        print(f"\n{len(fails)} failures:")
        for f in fails:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
