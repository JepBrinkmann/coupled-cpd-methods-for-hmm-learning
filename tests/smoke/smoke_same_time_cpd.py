#!/usr/bin/env python3
"""
Smoke: dense same-time D^N joint → order-N CP-ALS → emission recovery.

Prints a storage / parameter budget and a sample-size recommendation, then
**cancels** if D^N exceeds ``--max-entries`` (default 2e6 ≈ 16 MiB float64).

Writes true-vs-recovered ``O`` / ``π`` comparison plots under
``tests/output/plots/analysis/``.

``K`` requirements
------------------
* ``K ≤ D`` — each emission factor is ``D×K``; full column rank needs this.
* ``K < N`` is **not** required.  Larger ``N`` *helps* unique recovery of
  larger ``K`` (Kruskal-type conditions on order-``N`` CPD).  ``N = 2`` is
  only a matrix factorization (non-unique without extra constraints).

Example::

    python tests/smoke/smoke_same_time_cpd.py
    python tests/smoke/smoke_same_time_cpd.py --D 20 --N 4 --K 4
    python tests/smoke/smoke_same_time_cpd.py --D 30 --N 5   # cancels
"""

from __future__ import annotations

import argparse
import os
import runpy
import time
from pathlib import Path

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import matplotlib.pyplot as plt
import numpy as np

from hmm_lib import HMM
from hmm_lib.core.jpt import (
    analytical_same_time_joint,
    memory_report,
    recommended_samples,
    same_time_budget,
    stream_same_time_joint_stationary,
)
from hmm_lib.utils.cpd import fit_same_time_cpd
from hmm_lib.utils.matching.permutation import (
    find_best_permutation_joint_emission_brute,
)

OUT_DIR = (
    Path(__file__).resolve().parent / "output" / "plots" / "analysis"
)


def _mean_O_error(O_true, O_hat, perm) -> float:
    errs = []
    for n in range(len(O_true)):
        On = O_hat[n][:, perm]
        denom = max(float(np.linalg.norm(O_true[n])), 1e-15)
        errs.append(float(np.linalg.norm(O_true[n] - On) / denom))
    return float(np.mean(errs))


def _per_channel_O_errors(O_true, O_hat, perm) -> list[float]:
    out = []
    for n in range(len(O_true)):
        On = O_hat[n][:, perm]
        denom = max(float(np.linalg.norm(O_true[n])), 1e-15)
        out.append(float(np.linalg.norm(O_true[n] - On) / denom))
    return out


def plot_O_pi_comparison(
    O_true: list[np.ndarray],
    pi_true: np.ndarray,
    O_hat: list[np.ndarray],
    pi_hat: np.ndarray,
    perm: np.ndarray,
    *,
    title: str,
    save_path: Path,
    C_O: float,
    C_pi: float,
) -> Path:
    """Rows = channels; cols = true O | hat O | |diff|. Bottom: π bars."""
    N = len(O_true)
    K = O_true[0].shape[1]
    O_al = [O_hat[n][:, perm] for n in range(N)]
    # ``perm`` aligns hat columns onto true order
    pi_al = pi_hat[perm]
    chan_errs = _per_channel_O_errors(O_true, O_hat, perm)

    vmax = max(
        float(np.max(np.abs(O))) for O in list(O_true) + O_al
    )
    vmax = max(vmax, 1e-12)
    diffs = [np.abs(O_true[n] - O_al[n]) for n in range(N)]
    dmax = max(float(np.max(d)) for d in diffs)
    # Shared |Δ| scale — per-panel autoscale made tiny residuals look "bad"
    dmax_plot = max(dmax, 1e-3 * vmax)

    fig_h = 1.6 * N + 2.2
    fig, axes = plt.subplots(
        N + 1, 3,
        figsize=(10.5, fig_h),
        gridspec_kw={"height_ratios": [1.0] * N + [0.55]},
    )

    for n in range(N):
        panels = (
            (O_true[n], f"true $O^{{({n})}}$", "viridis", 0.0, vmax),
            (O_al[n], f"CPD $\\hat O^{{({n})}}$", "viridis", 0.0, vmax),
            (
                diffs[n],
                f"$|\\Delta|$  (rel={chan_errs[n]:.2e})",
                "magma",
                0.0,
                dmax_plot,
            ),
        )
        for j, (mat, lab, cmap, vmin, vmax_j) in enumerate(panels):
            ax = axes[n, j]
            im = ax.imshow(
                mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax_j,
            )
            ax.set_title(lab, fontsize=10)
            ax.set_xlabel("state $k$")
            ax.set_ylabel("symbol" if j == 0 else "")
            ax.set_xticks(range(K))
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # π row: true | hat | overlay bar
    ax0, ax1, ax2 = axes[N, 0], axes[N, 1], axes[N, 2]
    ks = np.arange(K)
    ax0.bar(ks, pi_true, color="#3A7CA5", edgecolor="k", linewidth=0.4)
    ax0.set_title(r"true $\pi$")
    ax0.set_ylim(0, max(float(np.max(pi_true)), float(np.max(pi_al))) * 1.15)
    ax0.set_xticks(ks)
    ax0.set_xlabel("state $k$")

    ax1.bar(ks, pi_al, color="#F2A65A", edgecolor="k", linewidth=0.4)
    ax1.set_title(r"CPD $\hat\pi$ (aligned)")
    ax1.set_ylim(0, max(float(np.max(pi_true)), float(np.max(pi_al))) * 1.15)
    ax1.set_xticks(ks)
    ax1.set_xlabel("state $k$")

    w = 0.35
    ax2.bar(ks - w / 2, pi_true, width=w, label="true", color="#3A7CA5",
            edgecolor="k", linewidth=0.4)
    ax2.bar(ks + w / 2, pi_al, width=w, label="CPD", color="#F2A65A",
            edgecolor="k", linewidth=0.4)
    ax2.set_title(rf"$\pi$ overlay  ($C_\pi$={C_pi:.2e})")
    ax2.set_xticks(ks)
    ax2.set_xlabel("state $k$")
    ax2.legend(fontsize=8, frameon=False)

    fig.suptitle(
        title + rf"   |   $C_O$={C_O:.3e},  $C_\pi$={C_pi:.3e}",
        fontsize=12, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=20)
    p.add_argument("--N", type=int, default=4)
    p.add_argument(
        "--m", type=int, default=None,
        help="Sequence length (default: recommended_samples heuristic)",
    )
    p.add_argument("--epsilon", type=float, default=0.15)
    p.add_argument("--emission-spread", type=float, default=2.5)
    p.add_argument("--max-entries", type=int, default=2_000_000)
    p.add_argument("--max-iter", type=int, default=100)
    p.add_argument("--n-inits", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--c-hist", type=float, default=25.0)
    p.add_argument("--c-param", type=float, default=200.0)
    p.add_argument(
        "--chunk", type=int, default=2_000_000,
        help="Streaming i.i.d. chunk size for empirical M",
    )
    p.add_argument(
        "--skip-empirical",
        action="store_true",
        help="Only fit the analytical (population) joint",
    )
    p.add_argument(
        "--out-dir", type=Path, default=OUT_DIR,
        help="Directory for comparison PNGs",
    )
    args = p.parse_args()

    # --- K requirements ---
    print("K requirements:")
    print(f"  K={args.K}, D={args.D}, N={args.N}")
    if args.K > args.D:
        print(f"  WARN: K > D — emission factors D×K cannot have full column rank.")
    else:
        print(f"  OK: K ≤ D (full column rank of each O^(n) is possible).")
    print(
        "  K < N is NOT required.  Larger N helps unique CPD of larger K; "
        "N=2 is only a matrix factorization."
    )
    if args.N < 3:
        print("  WARN: N < 3 — order-2 factorization is not essentially unique.")

    budget = same_time_budget(
        args.D, args.N, args.K, max_entries=args.max_entries,
    )
    print(budget)
    print(
        f"  compare: CP params={budget.n_cp_params:,}  vs  "
        f"dense entries={budget.n_entries:,}  "
        f"(ratio entries/params="
        f"{budget.n_entries / max(budget.n_cp_params, 1):.1f})"
    )
    if not budget.ok:
        print("CANCELLED — increase --max-entries only if you really mean it.")
        return 2

    rec = recommended_samples(
        args.D, args.N, args.K,
        c_hist=args.c_hist, c_param=args.c_param,
    )
    m = args.m if args.m is not None else int(rec["m"])
    print("Sample scaling heuristic:")
    print(
        f"  m_hist = c_hist · D^N / K = {args.c_hist:g} · "
        f"{rec['n_entries']:,} / {args.K} = {rec['m_hist']:,}"
    )
    print(
        f"  m_param = c_param · (N·D·K+K) = {args.c_param:g} · "
        f"{rec['n_cp_params']:,} = {rec['m_param']:,}"
    )
    print(
        f"  recommended m = max(...) = {rec['m']:,}  "
        f"(binding={rec['binding']})"
    )
    print(f"  using m = {m:,}")
    print(memory_report(args.D, args.N, args.K, m))
    print(
        "Population M := exact CP from true (O,π).  "
        "Empirical M := streaming i.i.d. stationary draws "
        "(same law as HMM same-time marginal)."
    )
    print(
        "Permutation: CPD shares one latent index across channels "
        "(inter-channel locked).  Eval uses one joint brute perm "
        "minimising ∑_n ‖O_true[n]−Ô[n][:,perm]‖_F vs ground truth."
    )

    rng = np.random.default_rng(args.seed)
    hmm = HMM.random(
        K=args.K, D=args.D, N=args.N,
        epsilon=args.epsilon,
        emission_spread=args.emission_spread,
        rng=rng,
    )
    print(
        f"HMM: K={args.K} D={args.D} N={args.N} m={m} "
        f"spread={args.emission_spread} eps={args.epsilon}"
    )

    tag = f"D{args.D}_N{args.N}_K{args.K}_m{m}_s{args.seed}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pop = analytical_same_time_joint(
        hmm.O, hmm.pi, max_entries=args.max_entries,
    )
    t_pop = time.perf_counter() - t0
    print(
        f"analytical M: sum={pop.M.sum():.6f}  "
        f"build={t_pop*1e3:.1f} ms"
    )

    t0 = time.perf_counter()
    fit_pop = fit_same_time_cpd(
        pop.M, args.K,
        max_iter=args.max_iter,
        n_inits=args.n_inits,
        rng=rng,
    )
    t_fit_pop = time.perf_counter() - t0
    perm_p = find_best_permutation_joint_emission_brute(hmm.O, fit_pop.O)
    C_O_pop = _mean_O_error(hmm.O, fit_pop.O, perm_p)
    pi_err_pop = float(
        np.linalg.norm(hmm.pi - fit_pop.pi[perm_p])
        / max(float(np.linalg.norm(hmm.pi)), 1e-15)
    )
    print(
        f"CPD on population M:  C_O={C_O_pop:.4e}  "
        f"C_pi={pi_err_pop:.4e}  rec={fit_pop.rec_error:.4e}  "
        f"iters={fit_pop.n_iter}  time={t_fit_pop:.2f}s"
    )
    print(
        "  per-channel C_O: "
        + ", ".join(
            f"{e:.3e}" for e in _per_channel_O_errors(
                hmm.O, fit_pop.O, perm_p,
            )
        )
    )
    path_pop = plot_O_pi_comparison(
        hmm.O, hmm.pi, fit_pop.O, fit_pop.pi, perm_p,
        title=f"Same-time CPD — population $M$ ({tag})",
        save_path=out_dir / f"same_time_cpd_pop_{tag}.png",
        C_O=C_O_pop, C_pi=pi_err_pop,
    )
    print(f"  wrote {path_pop}")

    if args.skip_empirical:
        return 0

    t0 = time.perf_counter()
    emp = stream_same_time_joint_stationary(
        hmm.O, hmm.pi, m,
        chunk=args.chunk,
        rng=rng,
        max_entries=args.max_entries,
    )
    t_emp = time.perf_counter() - t0
    nnz = int(np.count_nonzero(emp.M))
    print(
        f"empirical M (streamed i.i.d.): nnz={nnz}/{emp.n_entries}  "
        f"fill={nnz / emp.n_entries:.3%}  build={t_emp:.2f}s"
    )

    t0 = time.perf_counter()
    fit_emp = fit_same_time_cpd(
        emp.M, args.K,
        max_iter=args.max_iter,
        n_inits=args.n_inits,
        rng=rng,
    )
    t_fit_emp = time.perf_counter() - t0
    perm_e = find_best_permutation_joint_emission_brute(hmm.O, fit_emp.O)
    C_O_emp = _mean_O_error(hmm.O, fit_emp.O, perm_e)
    pi_err_emp = float(
        np.linalg.norm(hmm.pi - fit_emp.pi[perm_e])
        / max(float(np.linalg.norm(hmm.pi)), 1e-15)
    )
    print(
        f"CPD on empirical M:   C_O={C_O_emp:.4e}  "
        f"C_pi={pi_err_emp:.4e}  rec={fit_emp.rec_error:.4e}  "
        f"iters={fit_emp.n_iter}  time={t_fit_emp:.2f}s"
    )
    path_emp = plot_O_pi_comparison(
        hmm.O, hmm.pi, fit_emp.O, fit_emp.pi, perm_e,
        title=f"Same-time CPD — empirical $M$ ({tag})",
        save_path=out_dir / f"same_time_cpd_emp_{tag}.png",
        C_O=C_O_emp, C_pi=pi_err_emp,
    )
    print(f"  wrote {path_emp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
