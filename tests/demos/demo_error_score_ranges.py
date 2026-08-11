"""
Didactic gallery: what does paper HMM error C_total look like?

Builds one ground-truth HMM, then synthetic estimates at target
C_total = C(T)+C(O) levels by mixing truth with a fixed distractor and
projecting back to column-stochastic matrices.  This is not a solver
run — it illustrates the visual scale of scores reported for coupled
methods after alignment.

Usage:
    python tests/demos/demo_error_score_ranges.py
    python tests/demos/demo_error_score_ranges.py --show
    python tests/demos/demo_error_score_ranges.py --out tests/output/plots/demos/error_score_ranges
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

from hmm_lib.core.hmm import HMM
from hmm_lib.utils.math.projections import proj_col_stochastic
from hmm_lib.utils.metrics import hmm_error
from hmm_lib.utils.metrics.scoring import FitResult
from hmm_lib.utils.plot.figures import plot_hmm, plot_hmm_comparison


TARGETS = (0.01, 0.05, 0.1, 0.5, 1.0, 2.0)


def _stationary(T: np.ndarray) -> np.ndarray:
    K = T.shape[0]
    A = np.vstack([T - np.eye(K), np.ones((1, K))])
    b = np.zeros(K + 1)
    b[-1] = 1.0
    pi, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    pi = np.maximum(pi, 0.0)
    s = pi.sum()
    return pi / s if s > 1e-12 else np.ones(K) / K


def _far_hmm(true: HMM, rng: np.random.Generator) -> HMM:
    """
    Maximally uninformative distractor: nearly-uniform T and flat emissions.

    Needed so high targets (C_total ≳ 1.5) remain reachable; mixing two
    peaked random HMMs plateaus below that.
    """
    K, D, N = true.K, true.D, true.N
    # Mild sticky noise so T is a valid Markov kernel, but far from truth.
    T = proj_col_stochastic(np.ones((K, K)) / K + 0.05 * rng.random((K, K)))
    O = [np.ones((D, K)) / D for _ in range(N)]
    return HMM.from_matrices(T, O, _stationary(T))


def make_estimate_at_cost(
    true: HMM,
    distractor: HMM,
    target_total: float,
    *,
    tol: float = 1e-3,
    max_iter: int = 60,
) -> FitResult:
    """
    Binary-search mix weight so hmm_error(true, est)['total'] ≈ target_total.

    Uses the same alpha on T and every O[n] so C(T) and C(O) both grow.
    Alpha may exceed 1 (extrapolation past the distractor, then project).
    """
    def build(alpha: float, other: HMM) -> FitResult:
        T = proj_col_stochastic((1.0 - alpha) * true.T + alpha * other.T)
        O = [
            proj_col_stochastic((1.0 - alpha) * true.O[n] + alpha * other.O[n])
            for n in range(true.N)
        ]
        return FitResult(T=T, O=O, pi=_stationary(T))

    if target_total <= 0:
        return build(0.0, distractor)

    # Prefer the ordinary distractor for mild errors; switch to a flat
    # far-point when that cannot reach the target.
    candidates = [distractor, _far_hmm(true, np.random.default_rng(0))]
    other = distractor
    alpha_hi = 1.0
    for cand in candidates:
        # Push alpha past 1 if needed (extrapolate then project).
        for a_hi in (1.0, 1.5, 2.0, 3.0, 5.0):
            err = hmm_error(true, build(a_hi, cand))["total"]
            if err >= target_total - tol:
                other = cand
                alpha_hi = a_hi
                break
        else:
            continue
        break
    else:
        # Still short — return the farthest candidate we can build.
        best = build(5.0, candidates[-1])
        return best

    lo, hi = 0.0, alpha_hi
    best = build(0.0, other)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        est = build(mid, other)
        err = hmm_error(true, est)["total"]
        best = est
        if abs(err - target_total) <= tol:
            return est
        if err < target_total:
            lo = mid
        else:
            hi = mid
    return best


def _fmt_target(c: float) -> str:
    s = f"{c:g}"
    return s.replace(".", "p")


def run(
    out_dir: str,
    *,
    K: int = 4,
    D: int = 15,
    N: int = 3,
    epsilon: float = 0.1,
    emission_spread: float = 2.0,
    seed: int = 42,
    show: bool = False,
    save: bool = True,
) -> None:
    if save:
        os.makedirs(out_dir, exist_ok=True)
    true = HMM.random(
        K=K, D=D, N=N,
        epsilon=epsilon,
        emission_spread=emission_spread,
        rng=seed,
    )
    distractor = HMM.random(
        K=K, D=D, N=N,
        epsilon=epsilon,
        emission_spread=emission_spread,
        rng=seed + 7,
    )

    truth_path = os.path.join(out_dir, "00_ground_truth_hmm.png") if save else None
    plot_hmm(
        true,
        title=f"Ground-truth HMM  (K={K}, D={D}, N={N}, ε={epsilon}, spread={emission_spread})",
        save_path=truth_path,
        show=show,
    )
    if save:
        print(f"Saved {truth_path}")

    rows = []
    estimates = []
    for target in TARGETS:
        est = make_estimate_at_cost(true, distractor, target)
        err = hmm_error(true, est)
        tag = _fmt_target(target)
        path = os.path.join(out_dir, f"C_total_{tag}.png") if save else None
        label = (
            f"synthetic est  "
            f"C_total={err['total']:.3f}  "
            f"(target {target:g}; C(T)={err['T']:.3f}, C(O)={err['O']:.3f})"
        )
        plot_hmm_comparison(
            true, est,
            method_name=label,
            show_diff=True,
            save_path=path,
            show=show,
        )
        if save:
            print(
                f"Saved {path}  "
                f"C_total={err['total']:.4f}  C(T)={err['T']:.4f}  C(O)={err['O']:.4f}"
            )
        else:
            print(
                f"C_total={err['total']:.4f}  C(T)={err['T']:.4f}  C(O)={err['O']:.4f}"
            )
        rows.append((target, err["T"], err["O"], err["total"], path or ""))
        estimates.append(est)

    # Compact T-only strip: truth + each target (quick visual scale).
    import seaborn as sns

    n = 1 + len(TARGETS)
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 3.2))
    fig.suptitle(
        r"Transition $T$: ground truth vs synthetic estimates at target "
        r"$C_{\mathrm{total}}$",
        fontsize=12,
        fontweight="bold",
    )
    vmax = true.T.max()
    sns.heatmap(
        true.T, ax=axes[0], cmap="Blues", vmin=0, vmax=vmax,
        cbar=False, annot=K <= 6, fmt=".2f", linewidths=0.3,
    )
    axes[0].set_title("truth", fontsize=10)
    axes[0].set_xlabel("from")
    axes[0].set_ylabel("to")

    for ax, (target, cT, cO, cTot, _), est in zip(axes[1:], rows, estimates):
        sns.heatmap(
            est.T, ax=ax, cmap="Blues", vmin=0, vmax=vmax,
            cbar=False, annot=K <= 6, fmt=".2f", linewidths=0.3,
        )
        ax.set_title(f"C≈{cTot:.2f}\n(target {target:g})", fontsize=9)
        ax.set_xlabel("from")
        ax.set_ylabel("")

    plt.tight_layout()
    strip_path = os.path.join(out_dir, "01_T_strip_by_C_total.png")
    if save:
        fig.savefig(strip_path, dpi=150, bbox_inches="tight")
        print(f"Saved {strip_path}")
    if show:
        plt.show()
    plt.close(fig)

    if not save:
        return

    summary = os.path.join(out_dir, "summary.txt")
    with open(summary, "w", encoding="utf-8") as f:
        f.write(
            f"Ground truth: K={K} D={D} N={N} epsilon={epsilon} "
            f"emission_spread={emission_spread} seed={seed}\n"
        )
        f.write(
            "Estimates are mixes toward a distractor (peaked random HMM for "
            "mild targets; flat T/O for large targets), then column-stochastic "
            "projected — not coupled-solver fits. Tuned so C_total hits each "
            "target after hmm_error (same metric used for coupled methods).\n\n"
        )
        f.write(f"{'target':>8}  {'C(T)':>8}  {'C(O)':>8}  {'C_total':>8}\n")
        for target, cT, cO, cTot, _ in rows:
            f.write(f"{target:8g}  {cT:8.4f}  {cO:8.4f}  {cTot:8.4f}\n")
    print(f"Wrote {summary}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--show",
        action="store_true",
        help="Open matplotlib plot windows (default: save PNGs only).",
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write PNGs or summary.txt.",
    )
    p.add_argument(
        "--out",
        default=os.path.join(
            "tests", "output", "plots", "demos", "error_score_ranges",
        ),
        help="Output directory for PNGs",
    )
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=15)
    p.add_argument("--N", type=int, default=3)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    run(
        args.out,
        K=args.K,
        D=args.D,
        N=args.N,
        epsilon=args.epsilon,
        emission_spread=args.emission_spread,
        seed=args.seed,
        show=args.show,
        save=not args.no_save,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
