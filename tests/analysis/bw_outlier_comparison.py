"""
tests.analysis.bw_outlier_comparison
------------------------------------
Diagnostic plots for BW_multistream good vs bad trials in a sweep checkpoint.

Compares BW to a reference CP method on the same trials, decomposes T/O error,
and renders loss curves + HMM heatmaps for representative outliers.

Usage::

    python -m tests.analysis.bw_outlier_comparison \\
        tests/output/data/sweeps/sweep_emissions.json

    python -m tests.analysis.bw_outlier_comparison \\
        tests/output/data/sweeps/sweep_emissions.json --D 130 --threshold 0.5
"""

from __future__ import annotations

import argparse
import os
import runpy
from typing import Any, Dict, List, Optional, Sequence, Tuple

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import matplotlib.pyplot as plt
import numpy as np

from hmm_lib.core.hmm import HMM
from hmm_lib.utils.metrics.scoring import FitResult
from hmm_lib.utils.plot.figures import plot_hmm_comparison
from hmm_lib.utils.plot.style import method_color
from tests.analysis.sweep_catalog import load_sweep_run
from tests.common.sweep_common import (
    BW_METHOD,
    configure_matplotlib,
    load_trial_fit_artifact,
    trial_fit_npz_path,
)


def _true_hmm_for_trial(
    meta: Dict[str, Any],
    *,
    D: int,
    problem_seed: int,
) -> HMM:
    """Regenerate the ground-truth HMM (no resampling)."""
    cfg = dict(meta.get("base_config") or meta)
    rng = np.random.default_rng(int(problem_seed))
    return HMM.random(
        K=int(cfg["K"]),
        D=int(D),
        N=int(cfg["N"]),
        epsilon=float(cfg.get("epsilon", 0.1)),
        emission_spread=float(cfg.get("emission_spread", 2.0)),
        rng=rng,
    )


def _as_list(key: str, art: Dict[str, Any]) -> Optional[List[float]]:
    val = art.get(key)
    if val is None:
        return None
    arr = np.asarray(val, dtype=float).ravel()
    return arr.tolist() if arr.size else []


def _fit_from_artifact(art: Dict[str, Any]) -> FitResult:
    return FitResult(
        T=np.asarray(art["T"], dtype=float),
        O=[np.asarray(o, dtype=float) for o in art["O"]],
        pi=np.asarray(art["pi"], dtype=float),
        loss_history=_as_list("loss_history", art),
        T_delta_history=_as_list("T_delta_history", art),
        n_iter=int(art.get("n_iter", 0)),
        converged=bool(art.get("converged", False)),
        elapsed_s=float(art.get("elapsed_s", 0.0)),
    )


def _trial_rows(
    run,
    *,
    value_idx: int,
    ref_method: str,
    threshold: float,
) -> List[Dict[str, Any]]:
    """Collect per-trial BW vs reference stats for one sweep point."""
    D = run.sweep_values[value_idx]
    bw_errs = run.summary[BW_METHOD]["trials"][value_idx]
    ref_errs = run.summary[ref_method]["trials"][value_idx]
    n = min(len(bw_errs), len(ref_errs))
    seeds = (run.meta.get("seeds") or list(range(n)))[:n]
    rows: List[Dict[str, Any]] = []
    for ti in range(n):
        bw_path = trial_fit_npz_path(run.fits_dir, value_idx, ti, BW_METHOD)
        ref_path = trial_fit_npz_path(run.fits_dir, value_idx, ti, ref_method)
        bw_art = load_trial_fit_artifact(bw_path) if os.path.isfile(bw_path) else None
        ref_art = load_trial_fit_artifact(ref_path) if os.path.isfile(ref_path) else None
        bw_e = float(bw_errs[ti])
        ref_e = float(ref_errs[ti])
        rows.append({
            "trial": ti,
            "seed": int(seeds[ti]) if ti < len(seeds) else ti,
            "D": D,
            "bw_total": bw_e,
            "ref_total": ref_e,
            "bw_T": float(bw_art["T_err"]) if bw_art else np.nan,
            "bw_O": float(bw_art["O_err"]) if bw_art else np.nan,
            "ref_T": float(ref_art["T_err"]) if ref_art else np.nan,
            "ref_O": float(ref_art["O_err"]) if ref_art else np.nan,
            "bw_iters": int(bw_art["n_iter"]) if bw_art else -1,
            "label": "bad" if bw_e >= threshold else "good",
            "bw_art": bw_art,
            "ref_art": ref_art,
        })
    return rows


def _value_idx_for_D(run, D: float) -> int:
    vals = [float(v) for v in run.sweep_values]
    target = float(D)
    for i, v in enumerate(vals):
        if abs(v - target) < 1e-9:
            return i
    raise ValueError(f"D={D} not in sweep grid {vals}")


def plot_bw_vs_reference_scatter(
    rows: Sequence[Dict[str, Any]],
    *,
    ref_method: str,
    title: str,
    save_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    colors = {"good": "#2ca02c", "bad": "#d62728"}
    for label in ("good", "bad"):
        sub = [r for r in rows if r["label"] == label]
        if not sub:
            continue
        ax.scatter(
            [r["ref_total"] for r in sub],
            [r["bw_total"] for r in sub],
            c=colors[label], s=70, alpha=0.85, edgecolors="white", linewidths=0.6,
            label=f"BW {label} (n={len(sub)})", zorder=3,
        )
        for r in sub:
            ax.annotate(
                str(r["trial"]),
                (r["ref_total"], r["bw_total"]),
                fontsize=7, alpha=0.75, xytext=(3, 3), textcoords="offset points",
            )
    lims = [
        min(ax.get_xlim()[0], ax.get_ylim()[0]),
        max(ax.get_xlim()[1], ax.get_ylim()[1]),
    ]
    ax.plot(lims, lims, "k--", lw=0.8, alpha=0.35, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"{ref_method} total error")
    ax.set_ylabel("BW_multistream total error")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_decomposition(
    rows: Sequence[Dict[str, Any]],
    *,
    title: str,
    save_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    x = np.arange(len(rows))
    w = 0.35
    bw_T = [r["bw_T"] for r in rows]
    bw_O = [r["bw_O"] for r in rows]
    ref_T = [r["ref_T"] for r in rows]
    ref_O = [r["ref_O"] for r in rows]
    colors = ["#d62728" if r["label"] == "bad" else "#2ca02c" for r in rows]

    for ax, t_vals, o_vals, name in (
        (axes[0], bw_T, bw_O, "BW_multistream"),
        (axes[1], ref_T, ref_O, "Reference"),
    ):
        ax.bar(x - w / 2, t_vals, width=w, label="T err", color="#4C72B0", alpha=0.9)
        ax.bar(x + w / 2, o_vals, width=w, label="O err", color="#DD8452", alpha=0.9)
        for i, c in enumerate(colors):
            ax.axvline(i, color=c, alpha=0.12, lw=6, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([str(r["trial"]) for r in rows], fontsize=8)
        ax.set_xlabel("trial index")
        ax.set_ylabel("Frobenius error")
        ax.set_title(name)
        ax.set_yscale("log")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(
    rows: Sequence[Dict[str, Any]],
    *,
    title: str,
    save_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for r in rows:
        art = r.get("bw_art")
        if not art:
            continue
        loss = art.get("loss_history")
        if loss is None:
            continue
        loss = np.asarray(loss, dtype=float)
        if loss.size == 0:
            continue
        color = "#d62728" if r["label"] == "bad" else "#2ca02c"
        ax.semilogy(
            np.arange(1, loss.size + 1), loss,
            color=color, lw=1.6, alpha=0.9,
            label=f"trial {r['trial']} ({r['label']}, err={r['bw_total']:.3f})",
        )
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("neg log-likelihood (loss)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_hmm_panels(
    run,
    rows: Sequence[Dict[str, Any]],
    *,
    meta: Dict[str, Any],
    value_idx: int,
    trials: Sequence[int],
    save_dir: str,
) -> List[str]:
    D = int(run.sweep_values[value_idx])
    paths: List[str] = []
    for ti in trials:
        row = next((r for r in rows if r["trial"] == ti), None)
        if row is None or not row.get("bw_art"):
            continue
        true_hmm = _true_hmm_for_trial(meta, D=D, problem_seed=row["seed"])
        est = _fit_from_artifact(row["bw_art"]).to_hmm()
        tag = row["label"]
        out = os.path.join(
            save_dir,
            f"bw_hmm_D{D}_trial{ti:02d}_{tag}.png",
        )
        plot_hmm_comparison(
            true_hmm, est,
            method_name=f"BW ({tag}, err={row['bw_total']:.3f})",
            channels=[0, min(2, true_hmm.N - 1)],
            show_diff=True,
            show=False,
            save_path=out,
        )
        paths.append(out)
    return paths


def plot_outlier_rate_by_D(
    run,
    *,
    ref_method: str,
    threshold: float,
    title: str,
    save_path: str,
) -> None:
    D_vals, rates, n_bad, n_tot = [], [], [], []
    for vi, D in enumerate(run.sweep_values):
        bw_trials = run.summary.get(BW_METHOD, {}).get("trials", [])
        if vi >= len(bw_trials) or bw_trials[vi].size == 0:
            continue
        errs = [float(e) for e in bw_trials[vi]]
        bad = sum(e >= threshold for e in errs)
        D_vals.append(float(D))
        rates.append(bad / len(errs))
        n_bad.append(bad)
        n_tot.append(len(errs))

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.bar(range(len(D_vals)), rates, color=method_color(BW_METHOD), alpha=0.85)
    ax.set_xticks(range(len(D_vals)))
    ax.set_xticklabels([f"{int(d)}" if d == int(d) else f"{d:g}" for d in D_vals],
                       rotation=45, ha="right", fontsize=8)
    for i, (b, t) in enumerate(zip(n_bad, n_tot)):
        if b:
            ax.text(i, rates[i] + 0.02, f"{b}/{t}", ha="center", fontsize=7)
    ax.set_ylim(0, min(1.05, max(rates + [0.05]) * 1.25))
    ax.set_ylabel(f"fraction with BW err ≥ {threshold}")
    ax.set_xlabel(run.param_name)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_summary_table(rows: Sequence[Dict[str, Any]], ref_method: str) -> None:
    print(f"\n{'trial':>5} {'seed':>5} {'BW tot':>8} {'BW T':>8} {'BW O':>8} "
          f"{ref_method[:8]:>8} {'iters':>5}  tag")
    print("-" * 62)
    for r in rows:
        print(
            f"{r['trial']:5d} {r['seed']:5d} "
            f"{r['bw_total']:8.4f} {r['bw_T']:8.4f} {r['bw_O']:8.4f} "
            f"{r['ref_total']:8.4f} {r['bw_iters']:5d}  {r['label']}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_json", type=str)
    p.add_argument("--D", type=float, default=None,
                   help="Focus diagnostics on this sweep value (default: worst BW point).")
    p.add_argument("--ref", type=str, default="Coupled",
                   help="Reference CP method for scatter/decomposition (default Coupled).")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="BW total error above which a trial is 'bad' (default 0.5).")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Directory for PNGs (default: <json_stem>_bw_diag/).")
    p.add_argument("--hmm-trials", type=int, nargs="*", default=None,
                   help="Trial indices for HMM heatmaps (default: one good + one bad).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    run = load_sweep_run(args.results_json)
    if BW_METHOD not in run.methods:
        raise SystemExit(f"{BW_METHOD} not in {args.results_json}")
    if args.ref not in run.methods:
        raise SystemExit(f"Reference method {args.ref!r} not in sweep")

    base, _ = os.path.splitext(args.results_json)
    out_dir = args.output_dir or (base + "_bw_diag")
    os.makedirs(out_dir, exist_ok=True)

    # Pick focus D: user override or highest bad-rate among completed points.
    if args.D is not None:
        vi = _value_idx_for_D(run, args.D)
    else:
        worst_rate, vi = -1.0, 0
        for i, D in enumerate(run.sweep_values):
            raw = run.summary[BW_METHOD]["trials"][i]
            if raw.size == 0:
                continue
            rate = sum(float(e) >= args.threshold for e in raw) / raw.size
            if rate > worst_rate:
                worst_rate, vi = rate, i

    D_focus = run.sweep_values[vi]
    rows = _trial_rows(
        run, value_idx=vi, ref_method=args.ref, threshold=args.threshold,
    )
    print_summary_table(rows, args.ref)

    stem = os.path.basename(base)
    plot_bw_vs_reference_scatter(
        rows, ref_method=args.ref,
        title=f"{stem}: BW vs {args.ref}  ({run.param_name}={D_focus})",
        save_path=os.path.join(out_dir, f"{stem}_bw_scatter_D{int(D_focus)}.png"),
    )
    plot_error_decomposition(
        rows,
        title=f"T vs O error decomposition  D={D_focus}",
        save_path=os.path.join(out_dir, f"{stem}_bw_T_O_D{int(D_focus)}.png"),
    )
    plot_loss_curves(
        rows,
        title=f"BW EM loss histories  D={D_focus}",
        save_path=os.path.join(out_dir, f"{stem}_bw_loss_D{int(D_focus)}.png"),
    )
    plot_outlier_rate_by_D(
        run, ref_method=args.ref, threshold=args.threshold,
        title=f"{stem}: BW outlier rate vs {run.param_name}",
        save_path=os.path.join(out_dir, f"{stem}_bw_outlier_rate.png"),
    )

    bad_trials = [r["trial"] for r in rows if r["label"] == "bad"]
    good_trials = [r["trial"] for r in rows if r["label"] == "good"]
    if args.hmm_trials:
        hmm_trials = list(args.hmm_trials)
    else:
        hmm_trials = []
        if bad_trials:
            hmm_trials.append(bad_trials[0])
        if good_trials:
            hmm_trials.append(good_trials[0])

    hmm_paths = plot_hmm_panels(
        run, rows, meta=run.meta, value_idx=vi, trials=hmm_trials, save_dir=out_dir,
    )

    print(f"\nWrote diagnostics to {out_dir}/")
    for name in (
        f"{stem}_bw_scatter_D{int(D_focus)}.png",
        f"{stem}_bw_T_O_D{int(D_focus)}.png",
        f"{stem}_bw_loss_D{int(D_focus)}.png",
        f"{stem}_bw_outlier_rate.png",
        *[os.path.basename(p) for p in hmm_paths],
    ):
        print(f"  - {name}")


if __name__ == "__main__":
    main()
