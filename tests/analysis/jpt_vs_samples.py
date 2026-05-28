"""
tests.analysis.jpt_vs_samples
--------------------
Empirical JPT estimation error  ||P_emp - P_true||_F  versus the number of
sampled observations m, with one line per alphabet size D.

Both tensors are normalised to sum to 1, so the curves directly measure how
fast the empirical joint distribution converges to the analytical one as
more data is collected.

A fast in-script sampler is used (vectorised emission generation per
state) so that m = 1e8 is feasible.

Usage::

    python -m tests.analysis.jpt_vs_samples
    python -m tests.analysis.jpt_vs_samples --D-values 10 20 30 50 100 200 300 --m-max 100000000 --n-points 20

Large run (D = 10..200, m from 1e2 to 1e10, 20 points)::

    python -m tests.analysis.jpt_vs_samples --D-values 10 20 30 50 100 200 --m-min 100 --m-max 10000000000 --n-points 20 --n-trials 1
"""

from __future__ import annotations

import argparse
import os
import runpy
import time
from typing import List, Tuple

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np
from tqdm.auto import tqdm

from hmm_lib import HMM
from hmm_lib.core.jpt import make_jpt_single

from tests.common.sweep_common import configure_matplotlib, default_output_dir


# ---------------------------------------------------------------------------
# Fast sampler (single channel, vectorised emission generation)
# ---------------------------------------------------------------------------

def sample_states(
    T: np.ndarray, pi: np.ndarray, m: int, rng: np.random.Generator,
) -> np.ndarray:
    """Sequential Markov sampler.  K small => Python loop cost stays modest."""
    K = T.shape[0]
    T_cum = np.cumsum(T, axis=0)
    pi_cum = np.cumsum(pi)
    states = np.empty(m, dtype=np.int32)
    u = rng.random(m)
    states[0] = np.searchsorted(pi_cum, u[0])
    for t in range(1, m):
        states[t] = np.searchsorted(T_cum[:, states[t - 1]], u[t])
    return states


def sample_observations(
    states: np.ndarray, O: np.ndarray, rng: np.random.Generator,
) -> np.ndarray:
    """
    Vectorised per-state emission sampling.

    O has shape (D, K); we draw all observations with x_t = k in one call
    to rng.choice with ``p = O[:, k]``.
    """
    D, K = O.shape
    obs = np.empty(states.shape[0], dtype=np.int32)
    for k in range(K):
        mask = (states == k)
        n_k = int(mask.sum())
        if n_k == 0:
            continue
        obs[mask] = rng.choice(D, size=n_k, p=O[:, k])
    return obs


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--D-values", type=int, nargs="+",
                   default=[10, 20, 30, 50, 100, 200])
    p.add_argument("--K", type=int, default=4,
                   help="Number of hidden states (kept small for speed).")
    p.add_argument("--m-min", type=float, default=1e2)
    p.add_argument("--m-max", type=float, default=1e8)
    p.add_argument("--n-points", type=int, default=13,
                   help="Number of log-spaced sample sizes between m-min and m-max.")
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-trials", type=int, default=1,
                   help="Number of HMM realisations averaged per (D, m).")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-progress", action="store_true",
                   help="Disable the tqdm progress bar.")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def build_m_grid(m_min: float, m_max: float, n_points: int) -> np.ndarray:
    return np.unique(
        np.round(np.geomspace(m_min, m_max, n_points)).astype(np.int64)
    )


def _run_one_D(
    T: np.ndarray, pi: np.ndarray, states: np.ndarray,
    D: int, K: int, epsilon: float, emission_spread: float,
    m_grid: np.ndarray, rng_D: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run all m's for a single D and return (abs_err, rel_err, m_max_abs)."""
    D_hmm = HMM.random(
        K=K, D=D, N=1, epsilon=epsilon, emission_spread=emission_spread,
        rng=rng_D,
    )
    D_hmm = HMM(T=T, O=D_hmm.O, pi=pi)
    obs = sample_observations(states, D_hmm.O[0], rng_D)
    P_true = D_hmm.true_jpt(n=0)
    denom = max(float(np.linalg.norm(P_true)), 1e-15)
    abs_err = np.zeros(len(m_grid))
    rel_err = np.zeros(len(m_grid))
    for i, m in enumerate(m_grid):
        P_emp = make_jpt_single(obs[:int(m)], D=D, normalise=True)
        diff = float(np.linalg.norm(P_emp - P_true))
        abs_err[i] = diff
        rel_err[i] = diff / denom
    return abs_err, rel_err, float(abs_err[-1])


def run_sweep(args: argparse.Namespace) -> Tuple[np.ndarray, dict, dict]:
    """
    Outer loop over trials, inner loop over D values.

    (T, pi) and a single length-m_max state trajectory are sampled once per
    trial.  All D's then share that state sequence (each gets its own
    emission matrix) so the dominant Python-loop cost (Markov sampling) is
    paid once, not once per D.

    Progress is reported with a single tqdm bar over ``n_trials * |D-values|``
    units.  Disable with ``--no-progress``.
    """
    m_grid = build_m_grid(args.m_min, args.m_max, args.n_points)
    print(f"m grid : {list(m_grid)}")
    print(f"D values: {args.D_values}")
    print(f"K={args.K}, eps={args.epsilon}, spread={args.emission_spread}, "
          f"n_trials={args.n_trials}")

    abs_results: dict[int, np.ndarray] = {
        D: np.zeros((args.n_trials, len(m_grid))) for D in args.D_values
    }
    rel_results: dict[int, np.ndarray] = {
        D: np.zeros((args.n_trials, len(m_grid))) for D in args.D_values
    }

    total = args.n_trials * len(args.D_values)
    bar = tqdm(
        total=total,
        desc=f"jpt_vs_samples[K={args.K},m_max={int(m_grid.max()):,}]",
        unit="combo",
        disable=getattr(args, "no_progress", False),
        leave=True,
    )
    m_max = int(m_grid.max())
    for j in range(args.n_trials):
        seed = args.seed + j
        rng = np.random.default_rng(seed)

        # Sample T, pi and the shared state sequence once per trial.
        base_hmm = HMM.random(
            K=args.K, D=args.D_values[0], N=1,
            epsilon=args.epsilon, emission_spread=args.emission_spread,
            rng=rng,
        )
        T, pi = base_hmm.T, base_hmm.pi

        t0 = time.time()
        states = sample_states(T, pi, m_max, rng)
        t_states = time.time() - t0
        bar.set_postfix_str(
            f"trial={j+1}/{args.n_trials}  states={t_states:.1f}s",
            refresh=True,
        )

        for D in args.D_values:
            rng_D = np.random.default_rng(rng.integers(0, 2**31 - 1))
            abs_err, rel_err, last_abs = _run_one_D(
                T, pi, states, D=D, K=args.K,
                epsilon=args.epsilon,
                emission_spread=args.emission_spread,
                m_grid=m_grid, rng_D=rng_D,
            )
            abs_results[D][j] = abs_err
            rel_results[D][j] = rel_err
            bar.set_postfix_str(
                f"trial={j+1}/{args.n_trials}  D={D}  "
                f"abs(m_max)={last_abs:.2e}",
                refresh=False,
            )
            bar.update(1)
    bar.close()
    return m_grid, abs_results, rel_results


def print_table(m_grid, results, label: str) -> None:
    print()
    print("=" * 78)
    print(f"  {label}  ||P_emp - P_true||_F  (mean over trials)")
    print("=" * 78)
    header = f"{'D \\ m':>8s} | " + " ".join(f"{int(m):>10d}" for m in m_grid)
    print(header)
    print("-" * len(header))
    for D, arr in results.items():
        mean_err = arr.mean(axis=0)
        row = f"{D:>8d} | " + " ".join(f"{e:>10.3e}" for e in mean_err)
        print(row)


def _plot_panel(
    ax, m_grid, results, *, ylabel: str, title: str,
    show_ref_slope: bool = True,
) -> None:
    """One log-log panel: one curve per D + mean-shaded band + 1/sqrt(m) slope."""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("viridis")
    Ds = sorted(results.keys())
    colors = cmap(np.linspace(0.0, 0.95, len(Ds)))

    for D, color in zip(Ds, colors):
        arr = results[D]
        mean_err = arr.mean(axis=0)
        ax.plot(m_grid, mean_err, "-o", color=color, lw=1.8, ms=4,
                label=f"D = {D}")
        if arr.shape[0] > 1:
            std = arr.std(axis=0)
            ax.fill_between(m_grid, mean_err - std, mean_err + std,
                            color=color, alpha=0.15)

    if show_ref_slope and len(m_grid) >= 2:
        anchor_idx = len(m_grid) // 4
        m_anchor = float(m_grid[anchor_idx])
        e_anchor = float(np.median(
            [results[D].mean(axis=0)[anchor_idx] for D in Ds]
        ))
        ref = e_anchor * np.sqrt(m_anchor / m_grid.astype(float))
        ax.plot(m_grid, ref, "--", color="gray", lw=1.0, alpha=0.7,
                label=r"$\propto 1/\sqrt{m}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of HMM samples  m")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(framealpha=0.9, fontsize=9)


def plot(m_grid, abs_results, rel_results, args, save_path: str | None) -> None:
    """Side-by-side absolute and normalised (relative) JPT error panels."""
    import matplotlib.pyplot as plt

    fig, (ax_abs, ax_rel) = plt.subplots(1, 2, figsize=(14, 5.5))
    _plot_panel(
        ax_abs, m_grid, abs_results,
        ylabel=r"$\|P_{\mathrm{emp}} - P_{\mathrm{true}}\|_F$",
        title="Absolute JPT error",
    )
    _plot_panel(
        ax_rel, m_grid, rel_results,
        ylabel=(r"$\|P_{\mathrm{emp}} - P_{\mathrm{true}}\|_F / "
                r"\|P_{\mathrm{true}}\|_F$"),
        title="Normalised JPT error",
    )

    fig.suptitle(
        f"JPT estimation error vs sample size  "
        f"(K={args.K}, eps={args.epsilon}, spread={args.emission_spread})",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved {save_path}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    out_dir = args.output_dir or default_output_dir("analysis")
    os.makedirs(out_dir, exist_ok=True)

    m_grid, abs_results, rel_results = run_sweep(args)
    print_table(m_grid, abs_results, "absolute")
    print_table(m_grid, rel_results, "normalised")

    if not args.no_plot:
        plot(m_grid, abs_results, rel_results, args,
             save_path=os.path.join(out_dir, "jpt_vs_samples.png"))


if __name__ == "__main__":
    main()
