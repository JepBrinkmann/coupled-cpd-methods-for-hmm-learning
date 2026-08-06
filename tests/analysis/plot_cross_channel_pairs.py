"""
Plot same-time cross-channel pair matrices and a data example.

Standard mild defaults: K=4, D=30, N=5, m=1e6, ε=0.1, spread=2.0.

Produces:
  - ``cross_channel_pairs.png``              empirical M^(n,n')
  - ``cross_channel_pairs_analytical.png``   population O diag(π) O'ᵀ
  - ``cross_channel_pairs_data_example.png`` where the mass comes from
    in the raw multi-channel observations

Usage::

    python -m tests.analysis.plot_cross_channel_pairs
    python -m tests.analysis.plot_cross_channel_pairs --seed 1
"""

from __future__ import annotations

import argparse
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from hmm_lib import HMM, JPTBuilder, sample_hmm_fast
from tests.common.sweep_common import (
    SWEEP_DEFAULT_D,
    SWEEP_DEFAULT_EMISSION_SPREAD,
    SWEEP_DEFAULT_EPSILON,
    SWEEP_DEFAULT_K,
    SWEEP_DEFAULT_M,
    SWEEP_DEFAULT_N,
    configure_matplotlib,
    default_plot_dir,
)


def plot_cross_channel_grid(
    M: np.ndarray,
    *,
    title: str | None = None,
    cmap: str = "viridis",
    figsize_scale: float = 1.6,
) -> plt.Figure:
    """``M`` shape ``(N, N, D, D)``. Diagonal axes left empty / labelled."""
    N = int(M.shape[0])
    fig, axes = plt.subplots(
        N, N,
        figsize=(figsize_scale * N, figsize_scale * N),
        squeeze=False,
    )
    vmax = float(np.max(M)) if np.any(M > 0) else 1.0
    im = None
    for i in range(N):
        for j in range(N):
            ax = axes[i, j]
            if i == j:
                ax.set_facecolor("#f0f0f0")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(
                    0.5, 0.5, f"ch {i}",
                    ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="#666666",
                )
                for spine in ax.spines.values():
                    spine.set_visible(False)
                continue
            im = ax.imshow(
                M[i, j], origin="lower", aspect="equal",
                cmap=cmap, vmin=0.0, vmax=vmax,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if i == N - 1:
                ax.set_xlabel(f"ch {j}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"ch {i}", fontsize=8)
    fig.subplots_adjust(right=0.88, wspace=0.15, hspace=0.15)
    cax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    if im is not None:
        fig.colorbar(im, cax=cax)
    if title:
        fig.suptitle(title, fontsize=12, y=0.98)
    return fig


def plot_data_example(
    hmm: HMM,
    data: list[np.ndarray],
    M_emp: np.ndarray,
    M_pop: np.ndarray,
    *,
    pair: tuple[int, int] = (0, 1),
    t0: int = 0,
    window: int = 200,
    seed: int = 0,
) -> plt.Figure:
    """
    Connect raw multi-channel symbols to one pair matrix M^(n,n').

    Layout:
      (A) short raster of Y_t across channels (+ hidden state if available)
      (B) emission columns O^(n), O^(n') — the analytical ingredients
      (C) empirical vs analytical M for the chosen pair
      (D) scatter of (Y^(n), Y^(n')) over a longer subsample of times
    """
    n, n_prime = pair
    N = len(data)
    D = int(hmm.O[0].shape[0])
    K = int(hmm.K)
    m = int(data[0].shape[0])
    t1 = min(m, t0 + window)

    # Longer subsample for the scatter (cap for plotting cost).
    rng = np.random.default_rng(seed + 7)
    n_scatter = min(m, 50_000)
    idx = rng.choice(m, size=n_scatter, replace=False)
    y_n = data[n][idx].astype(int)
    y_np = data[n_prime][idx].astype(int)

    fig = plt.figure(figsize=(14.5, 9.5))
    gs = GridSpec(
        3, 4, figure=fig,
        height_ratios=[1.1, 1.0, 1.15],
        width_ratios=[1.15, 1.15, 1.0, 1.0],
        hspace=0.45, wspace=0.35,
        left=0.06, right=0.98, top=0.90, bottom=0.07,
    )

    # --- (A) observation raster ------------------------------------------------
    ax_r = fig.add_subplot(gs[0, :])
    block = np.stack([data[c][t0:t1] for c in range(N)], axis=0)
    im_r = ax_r.imshow(
        block, aspect="auto", interpolation="nearest",
        cmap="viridis", vmin=0, vmax=D - 1,
        extent=(t0, t1, N - 0.5, -0.5),
    )
    ax_r.set_yticks(range(N))
    ax_r.set_yticklabels([f"ch {c}" for c in range(N)])
    ax_r.set_xlabel("time t")
    ax_r.set_title(
        "(A) Raw symbols Y_t^(n)  ·  window [%d, %d)  ·  "
        "same t across channels → one sample of M" % (t0, t1)
    )
    # Highlight the pair used below
    for c in (n, n_prime):
        ax_r.axhline(c, color="white", lw=0.8, alpha=0.5)
    cbar = fig.colorbar(im_r, ax=ax_r, fraction=0.015, pad=0.01)
    cbar.set_label("symbol ∈ {0,…,D−1}")

    # Annotate a few co-occurring times for the chosen pair
    for t in range(t0, min(t0 + 40, t1), 8):
        a, b = int(data[n][t]), int(data[n_prime][t])
        ax_r.annotate(
            f"({a},{b})",
            xy=(t + 0.5, n),
            xytext=(t + 0.5, -1.35),
            fontsize=7, color="0.25", ha="center",
            arrowprops=dict(arrowstyle="-", color="0.5", lw=0.5),
            annotation_clip=False,
        )

    # --- (B) emissions for the pair -------------------------------------------
    ax_o0 = fig.add_subplot(gs[1, 0])
    ax_o1 = fig.add_subplot(gs[1, 1])
    vmax_o = max(float(hmm.O[n].max()), float(hmm.O[n_prime].max()))
    im0 = ax_o0.imshow(
        hmm.O[n], origin="lower", aspect="auto",
        cmap="magma", vmin=0, vmax=vmax_o,
    )
    ax_o0.set_title("(B) O^(%d)  (D×K)" % n)
    ax_o0.set_xlabel("state k")
    ax_o0.set_ylabel("symbol a")
    ax_o0.set_xticks(range(K))
    im1 = ax_o1.imshow(
        hmm.O[n_prime], origin="lower", aspect="auto",
        cmap="magma", vmin=0, vmax=vmax_o,
    )
    ax_o1.set_title("(B) O^(%d)  (D×K)" % n_prime)
    ax_o1.set_xlabel("state k")
    ax_o1.set_ylabel("symbol b")
    ax_o1.set_xticks(range(K))
    fig.colorbar(im0, ax=ax_o0, fraction=0.046, pad=0.04)
    fig.colorbar(im1, ax=ax_o1, fraction=0.046, pad=0.04)

    # --- (C) empirical vs analytical M ----------------------------------------
    ax_me = fig.add_subplot(gs[1, 2])
    ax_ma = fig.add_subplot(gs[1, 3])
    vmax_m = max(float(M_emp[n, n_prime].max()), float(M_pop[n, n_prime].max()))
    ax_me.imshow(
        M_emp[n, n_prime], origin="lower", aspect="equal",
        cmap="viridis", vmin=0, vmax=vmax_m,
    )
    ax_me.set_title("(C) M_emp^(%d,%d)" % (n, n_prime))
    ax_me.set_xlabel("b = Y^(%d)" % n_prime)
    ax_me.set_ylabel("a = Y^(%d)" % n)
    ax_ma.imshow(
        M_pop[n, n_prime], origin="lower", aspect="equal",
        cmap="viridis", vmin=0, vmax=vmax_m,
    )
    ax_ma.set_title(
        "(C) M_pop = O^(%d) diag(π) O^(%d)ᵀ" % (n, n_prime)
    )
    ax_ma.set_xlabel("b = Y^(%d)" % n_prime)
    ax_ma.set_ylabel("a = Y^(%d)" % n)

    # Mark top-mass cells
    flat = M_pop[n, n_prime].ravel()
    top = np.argsort(flat)[-3:][::-1]
    for rank, flat_i in enumerate(top):
        a, b = divmod(int(flat_i), D)
        for ax in (ax_me, ax_ma):
            ax.scatter(
                [b], [a], s=40, facecolors="none",
                edgecolors=["white", "#ffcc00", "#ff6666"][rank],
                linewidths=1.4, zorder=5,
            )

    # --- (D) scatter of co-occurring symbols ----------------------------------
    ax_sc = fig.add_subplot(gs[2, :2])
    # Jitter so discrete mass is visible
    jitter = 0.35
    ax_sc.scatter(
        y_np + rng.uniform(-jitter, jitter, size=n_scatter),
        y_n + rng.uniform(-jitter, jitter, size=n_scatter),
        s=2, alpha=0.12, c="#1f4e79", rasterized=True,
    )
    ax_sc.set_xlim(-1, D)
    ax_sc.set_ylim(-1, D)
    ax_sc.set_aspect("equal")
    ax_sc.set_xlabel("Y_t^(%d)  (jittered)" % n_prime)
    ax_sc.set_ylabel("Y_t^(%d)  (jittered)" % n)
    ax_sc.set_title(
        "(D) Same-time pairs (Y^(%d), Y^(%d)), %s random times — dense blobs = high M[a,b]"
        % (n, n_prime, f"{n_scatter:,}")
    )
    for rank, flat_i in enumerate(top):
        a, b = divmod(int(flat_i), D)
        ax_sc.scatter(
            [b], [a], s=80, facecolors="none",
            edgecolors=["0.2", "#c49a00", "#cc3333"][rank],
            linewidths=1.6, zorder=5,
            label="top-%d pop mass @ (%d,%d)" % (rank + 1, a, b),
        )
    ax_sc.legend(loc="upper right", fontsize=8, frameon=True)

    # Marginal counts for the pair
    ax_h0 = fig.add_subplot(gs[2, 2])
    ax_h1 = fig.add_subplot(gs[2, 3])
    counts_n = np.bincount(data[n].astype(int), minlength=D).astype(float)
    counts_np = np.bincount(data[n_prime].astype(int), minlength=D).astype(float)
    counts_n /= counts_n.sum()
    counts_np /= counts_np.sum()
    ax_h0.bar(np.arange(D), counts_n, width=1.0, color="#4c78a8", alpha=0.85)
    ax_h0.set_title("marginal P(Y^(%d))" % n)
    ax_h0.set_xlabel("symbol a")
    ax_h0.set_ylabel("freq")
    ax_h1.bar(np.arange(D), counts_np, width=1.0, color="#f58518", alpha=0.85)
    ax_h1.set_title("marginal P(Y^(%d))" % n_prime)
    ax_h1.set_xlabel("symbol b")

    fig.suptitle(
        f"Where cross-channel pairs live in the data   "
        f"(K={K}, D={D}, N={N}, m={m:,}, pair ch{n}–ch{n_prime})",
        fontsize=13, y=0.98,
    )
    fig.text(
        0.5, 0.005,
        r"At each $t$: hidden $x_t$ → independent symbols $Y_t^{(n)}\!\sim\!O^{(n)}_{:x_t}$. "
        r"Counting $(Y_t^{(n)}, Y_t^{(n')})$ over $t$ builds $M^{(n,n')}$; "
        r"population law is $O^{(n)}\mathrm{diag}(\pi)(O^{(n')})^\top$.",
        ha="center", fontsize=9, color="0.3",
    )
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--K", type=int, default=SWEEP_DEFAULT_K)
    p.add_argument("--D", type=int, default=SWEEP_DEFAULT_D)
    p.add_argument("--N", type=int, default=SWEEP_DEFAULT_N)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=SWEEP_DEFAULT_EPSILON)
    p.add_argument(
        "--emission-spread", type=float, default=SWEEP_DEFAULT_EMISSION_SPREAD,
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pair", type=int, nargs=2, default=[0, 1],
                   metavar=("N", "NPRIME"))
    p.add_argument("--window", type=int, default=200)
    args = p.parse_args()

    configure_matplotlib()
    rng = np.random.default_rng(args.seed)
    hmm = HMM.random(
        K=args.K, D=args.D, N=args.N,
        epsilon=args.epsilon,
        emission_spread=args.emission_spread,
        rng=rng,
    )
    obs = sample_hmm_fast(hmm, args.m, rng=rng)
    if isinstance(obs, np.ndarray):
        obs = [obs]
    pairs = JPTBuilder.cross_channel_pairs(obs, D=args.D, normalise=True)
    pop = JPTBuilder.analytical_cross_channel_pairs(hmm.O, hmm.pi)

    n_unique = args.N * (args.N - 1) // 2
    out_dir = default_plot_dir("analysis")
    os.makedirs(out_dir, exist_ok=True)

    fig = plot_cross_channel_grid(
        pairs.M,
        title=(
            f"Cross-channel pairs (empirical)  "
            f"K={args.K}, D={args.D}, N={args.N}, m={args.m:,}, "
            f"ε={args.epsilon}, spread={args.emission_spread}  "
            f"({n_unique} unique / {args.N * (args.N - 1)} off-diag)"
        ),
    )
    path = os.path.join(out_dir, "cross_channel_pairs.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    print(f"  {pairs}")

    fig2 = plot_cross_channel_grid(
        pop.M,
        title=(
            f"Cross-channel pairs (analytical)  "
            f"K={args.K}, D={args.D}, N={args.N}, "
            f"ε={args.epsilon}, spread={args.emission_spread}  "
            r"$M=O\,\mathrm{diag}(\pi)\,O'^{\top}$"
        ),
    )
    path2 = os.path.join(out_dir, "cross_channel_pairs_analytical.png")
    fig2.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"wrote {path2}")

    gaps = []
    for i, j, _ in pairs.unique_upper():
        gaps.append(float(np.linalg.norm(pairs.M[i, j] - pop.M[i, j])))
    print(f"  mean ‖M_emp − M_pop‖_F over unique pairs: {np.mean(gaps):.4e}")
    if args.N >= 2:
        err = float(np.linalg.norm(pairs.M[0, 1] - pairs.M[1, 0].T))
        print(f"  ||M[0,1] − M[1,0].T||_F = {err:.3e}")

    n, n_prime = int(args.pair[0]), int(args.pair[1])
    fig3 = plot_data_example(
        hmm, obs, pairs.M, pop.M,
        pair=(n, n_prime),
        t0=0, window=args.window, seed=args.seed,
    )
    path3 = os.path.join(out_dir, "cross_channel_pairs_data_example.png")
    fig3.savefig(path3, dpi=150, bbox_inches="tight")
    plt.close(fig3)
    print(f"wrote {path3}")


if __name__ == "__main__":
    main()
