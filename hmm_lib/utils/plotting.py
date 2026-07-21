"""
hmm_lib.utils.plotting
----------------------
Visualisation utilities for HMMs and solver diagnostics.

Functions
---------
plot_hmm                  Heatmap grid of T, O[n], pi for one HMM
plot_hmm_comparison       Side-by-side heatmaps of true vs estimated HMM
plot_convergence          Loss / error vs iteration for one solver
plot_convergence_multi    Overlaid convergence curves for multiple solvers
plot_error_bars           Bar chart comparing final errors across methods
plot_jpt_slice            2-D slice of a JPT tensor (fix middle index b)
plot_jpt_unfold_comparison  Side-by-side mode-n unfolding of true vs empirical JPT
plot_jpt_unfold_all_modes All three unfoldings in one figure
plot_jpt_convergence      ||P^m - P^inf||_F vs m for multiple D values
plot_emission_overlap     Pairwise cosine similarity matrix of O columns
"""

from __future__ import annotations

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import seaborn as sns
from typing import List, Optional, Dict, Tuple, Union


# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------

_PALETTE = [
    "#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4",
    "#795548", "#607D8B",
]
_CMAP_PROB  = "Blues"      # for probability matrices (0 to 1)
_CMAP_DIFF  = "RdBu_r"    # for difference matrices
_FIGSIZE_SINGLE = (10, 4)
_FIGSIZE_COMPARE = (14, 5)


def _clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# HMM parameter heatmaps
# ---------------------------------------------------------------------------

def plot_hmm(
    hmm,
    title: str = "HMM Parameters",
    channels: Optional[List[int]] = None,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot the full parameter set of an HMM as heatmaps.

    Shows: transition matrix T, initial distribution pi (as bar),
    and emission matrices O[n] for selected channels.

    Parameters
    ----------
    hmm      : HMM or FitResult  (must have .T, .O, .pi)
    title    : figure title
    channels : which channels to plot (default: all, max 4)
    """
    channels = channels or list(range(min(hmm.N, 4)))
    n_cols = 2 + len(channels)   # T + pi + O channels
    fig_w = figsize[0] if figsize else max(12, 3 * n_cols)
    fig_h = figsize[1] if figsize else 4

    fig, axes = plt.subplots(1, n_cols, figsize=(fig_w, fig_h))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # --- Transition matrix ---
    ax = axes[0]
    sns.heatmap(
        hmm.T, ax=ax, cmap=_CMAP_PROB, vmin=0, vmax=1,
        annot=hmm.K <= 8, fmt=".2f", linewidths=0.4,
        cbar_kws={"shrink": 0.8, "label": "prob"},
    )
    ax.set_title("Transition T", fontsize=10)
    ax.set_xlabel("From state")
    ax.set_ylabel("To state")

    # --- Initial distribution ---
    ax = axes[1]
    ax.bar(range(hmm.K), hmm.pi, color=_PALETTE[0], alpha=0.85)
    ax.set_xlim(-0.5, hmm.K - 0.5)
    ax.set_ylim(0, max(hmm.pi) * 1.25)
    ax.set_xticks(range(hmm.K))
    ax.set_xlabel("State")
    ax.set_title("Initial dist. π", fontsize=10)
    _clean_axes(ax)

    # --- Emission matrices ---
    for i, n in enumerate(channels):
        ax = axes[2 + i]
        On = hmm.O[n] if hasattr(hmm.O[n], '__len__') else hmm.O[n]
        sns.heatmap(
            On, ax=ax, cmap=_CMAP_PROB, vmin=0, vmax=On.max(),
            annot=False, linewidths=0,
            cbar_kws={"shrink": 0.8, "label": "prob"},
        )
        ax.set_title(f"Emission O[{n}]", fontsize=10)
        ax.set_xlabel("State k")
        ax.set_ylabel("Symbol d")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_hmm_comparison(
    true_hmm,
    estimated,
    method_name: str = "Estimated",
    channels: Optional[List[int]] = None,
    show_diff: bool = True,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Side-by-side heatmaps: true HMM vs estimated, with optional difference panels.

    Shows T, pi, and all (or selected) emission matrices O[n].
    """
    N = true_hmm.N
    channels = list(range(N)) if channels is None else channels
    n_rows = 2 + len(channels)   # T + pi + emission rows
    n_cols = 3 if show_diff else 2

    fig_w = figsize[0] if figsize else max(14, 4 * n_cols)
    fig_h = figsize[1] if figsize else max(6, 2.2 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    fig.suptitle(f"True vs {method_name}", fontsize=13, fontweight="bold")

    col_labels = ["True", method_name] + (["Difference"] if show_diff else [])
    for j, lbl in enumerate(col_labels):
        axes[0, j].set_title(lbl, fontsize=11, pad=8)

    def _heatmap(ax, data, vmin, vmax, cmap, label=""):
        sns.heatmap(
            data, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
            annot=False, cbar_kws={"shrink": 0.7, "label": label},
            linewidths=0,
        )

    def _pi_bars(ax, pi, color, ylim_top):
        ax.bar(range(len(pi)), pi, color=color, alpha=0.85)
        ax.set_xlim(-0.5, len(pi) - 0.5)
        ax.set_ylim(0, ylim_top)
        ax.set_xticks(range(len(pi)))
        ax.set_xlabel("State")
        _clean_axes(ax)

    row = 0
    # --- Transition matrix ---
    T_true = true_hmm.T
    T_est = estimated.T
    T_diff = T_true - T_est
    vmax_T = max(T_true.max(), T_est.max())
    vabs_T = np.abs(T_diff).max()

    _heatmap(axes[row, 0], T_true, 0, vmax_T, _CMAP_PROB)
    axes[row, 0].set_ylabel("T", fontsize=10, rotation=0, labelpad=12)
    _heatmap(axes[row, 1], T_est, 0, vmax_T, _CMAP_PROB)
    if show_diff:
        _heatmap(axes[row, 2], T_diff, -vabs_T, vabs_T, _CMAP_DIFF, "Δ")
        _add_frob_label(axes[row, 2], T_true, T_est)

    # --- Initial distribution ---
    row = 1
    pi_true = true_hmm.pi
    pi_est = estimated.pi
    pi_diff = pi_true - pi_est
    pi_ylim = max(pi_true.max(), pi_est.max()) * 1.25

    axes[row, 0].set_ylabel("π", fontsize=10, rotation=0, labelpad=12)
    _pi_bars(axes[row, 0], pi_true, _PALETTE[0], pi_ylim)
    _pi_bars(axes[row, 1], pi_est, _PALETTE[1], pi_ylim)
    if show_diff:
        vabs_pi = max(np.abs(pi_diff).max(), 1e-12)
        sns.heatmap(
            pi_diff.reshape(1, -1), ax=axes[row, 2], cmap=_CMAP_DIFF,
            vmin=-vabs_pi, vmax=vabs_pi, annot=True, fmt=".2f",
            cbar_kws={"shrink": 0.7, "label": "Δ"},
            linewidths=0,
        )
        axes[row, 2].set_yticks([])
        axes[row, 2].set_xlabel("State")
        _add_frob_label(axes[row, 2], pi_true, pi_est)

    # --- Emission matrices ---
    for i, n in enumerate(channels):
        row = i + 2
        O_true = true_hmm.O[n]
        O_est = estimated.O[n]
        O_diff = O_true - O_est
        vmax_O = max(O_true.max(), O_est.max())
        vabs_O = np.abs(O_diff).max()

        _heatmap(axes[row, 0], O_true, 0, vmax_O, _CMAP_PROB)
        axes[row, 0].set_ylabel(f"O[{n}]", fontsize=10, rotation=0, labelpad=18)
        _heatmap(axes[row, 1], O_est, 0, vmax_O, _CMAP_PROB)
        if show_diff:
            _heatmap(axes[row, 2], O_diff, -vabs_O, vabs_O, _CMAP_DIFF, "Δ")
            _add_frob_label(axes[row, 2], O_true, O_est)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def _add_frob_label(ax, A, B):
    """Overlay normalised Frobenius error as text on a heatmap axes."""
    err = np.linalg.norm((A - B).ravel()) / max(np.linalg.norm(A.ravel()), 1e-15)
    ax.text(
        0.97, 0.03, f"rel err: {err:.3f}",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8, color="black",
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=2),
    )


# ---------------------------------------------------------------------------
# Convergence / residual curves
# ---------------------------------------------------------------------------

def plot_convergence(
    loss_history: List[float],
    method_name: str = "Solver",
    xlabel: str = "Iteration",
    ylabel: str = "Loss",
    log_y: bool = True,
    color: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot the loss / residual curve for a single solver.
    """
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=_FIGSIZE_SINGLE)

    color = color or _PALETTE[0]
    iters = np.arange(1, len(loss_history) + 1)
    ax.plot(iters, loss_history, color=color, lw=1.8, label=method_name)
    if log_y and all(v > 0 for v in loss_history):
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{method_name} — convergence")
    ax.legend()
    _clean_axes(ax)
    plt.tight_layout()

    if save_path and fig:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show and fig:
        plt.show()
    return fig or ax.figure


def plot_convergence_multi(
    histories: Dict[str, List[float]],
    xlabel: str = "Iteration",
    ylabel: str = "Loss",
    log_y: bool = True,
    title: str = "Convergence Comparison",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Overlay convergence curves for multiple solvers on one axes.

    Parameters
    ----------
    histories : dict mapping method_name -> list of loss values
    """
    fig, ax = plt.subplots(figsize=figsize or _FIGSIZE_SINGLE)

    for i, (name, hist) in enumerate(histories.items()):
        if not hist:
            continue
        color = _PALETTE[i % len(_PALETTE)]
        iters = np.arange(1, len(hist) + 1)
        ax.plot(iters, hist, color=color, lw=1.8, label=name, alpha=0.9)

    if log_y:
        vals = [v for h in histories.values() for v in h if v > 0]
        if vals:
            ax.set_yscale("log")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(framealpha=0.9)
    _clean_axes(ax)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_jpt_convergence_normalized(
    histories_true_ref: Dict[str, List[float]],
    histories_emp_ref: Dict[str, List[float]],
    *,
    floor_true: float,
    xlabel: str = "Iteration",
    ylabel: str = (
        r"$\sum_n \|P_{\mathrm{ref}}^{(n)} - P_{\mathrm{rec}}^{(n)}\|_F"
        r"\;/\; \sum_n \|P_{\mathrm{ref}}^{(n)}\|_F$"
    ),
    title_top: str = r"vs true $P$",
    title_bottom: str = r"vs empirical $\hat P^{(m)}$",
    floor_label: str = "Sampled JPT floor",
    log_y: bool = True,
    log_x: bool = True,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Normalized HMM JPT mismatch over iterations (2×1 grid).

    **Top** — ``histories_true_ref`` ($P_{\\mathrm{ref}} = P_{\\mathrm{true}}$).

    **Bottom** — ``histories_emp_ref`` ($P_{\\mathrm{ref}} = \\hat P^{(m)}$);
    dashed line at ``floor_true`` $= \\|\\hat P^{(m)} - P_{\\mathrm{true}}\\|/\\|P_{\\mathrm{true}}\\|$.

    See ``docs/jpt_convergence_and_floor.md``.
    """
    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=figsize or (8, 9), sharex=True, sharey=True,
    )

    def _plot_panel(ax, histories, title, *, show_floor: bool = False):
        for i, (name, hist) in enumerate(histories.items()):
            if not hist:
                continue
            color = _PALETTE[i % len(_PALETTE)]
            iters = np.arange(1, len(hist) + 1)
            ax.plot(iters, hist, color=color, lw=1.8, label=name, alpha=0.9)
        if show_floor:
            ax.axhline(
                floor_true, color="0.35", ls="--", lw=1.5,
                label=floor_label,
            )
        if log_y:
            vals = [v for h in histories.values() for v in h if v > 0]
            if show_floor and floor_true > 0:
                vals.append(floor_true)
            if vals:
                ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(framealpha=0.9, fontsize=8)
        _clean_axes(ax)
        ax.grid(True, which="both", ls=":", alpha=0.35)

    _plot_panel(ax_top, histories_true_ref, title_top)
    _plot_panel(ax_bottom, histories_emp_ref, title_bottom, show_floor=True)

    if log_x:
        max_len = max(
            (
                len(h)
                for hist in (histories_true_ref, histories_emp_ref)
                for h in hist.values() if h
            ),
            default=1,
        )
        if max_len >= 1:
            for ax in fig.axes:
                ax.set_xscale("log")

    for ax in fig.axes:
        ax.set_xlabel(xlabel)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_error_over_iterations(
    hmm_true,
    results_with_intermediate: Dict[str, List[Dict]],
    error_key: str = "total",
    title: str = "HMM Error vs Iteration",
    log_y: bool = True,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot HMM parameter error (C(T,T_hat,O,O_hat)) vs iteration,
    for methods that record intermediate results.

    Parameters
    ----------
    hmm_true : HMM
    results_with_intermediate : dict mapping name -> list of FitResult
        (one FitResult per recorded iteration checkpoint)
    error_key : 'T', 'O', or 'total'
    """
    from hmm_lib.utils.metrics import hmm_error

    fig, ax = plt.subplots(figsize=figsize or _FIGSIZE_SINGLE)

    for i, (name, checkpoints) in enumerate(results_with_intermediate.items()):
        errors = [hmm_error(hmm_true, r)[error_key] for r in checkpoints]
        ax.plot(
            range(1, len(errors) + 1), errors,
            color=_PALETTE[i % len(_PALETTE)],
            lw=1.8, label=name, alpha=0.9,
        )

    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Iteration checkpoint")
    ax.set_ylabel(f"C({error_key})")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(framealpha=0.9)
    _clean_axes(ax)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Bar / box comparison plots
# ---------------------------------------------------------------------------

def plot_error_bars(
    error_dicts: Dict[str, Dict[str, float]],
    keys: List[str] = ("T", "O", "total"),
    title: str = "HMM Estimation Error by Method",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Grouped bar chart comparing errors across methods.

    Parameters
    ----------
    error_dicts : dict mapping method_name -> {key: value}
        e.g. {"BaumWelch": {"T": 0.2, "O": 0.3, "total": 0.5}, ...}
    keys : which error components to show
    """
    methods = list(error_dicts.keys())
    n_methods = len(methods)
    n_keys = len(keys)
    x = np.arange(n_keys)
    width = 0.7 / n_methods

    fig, ax = plt.subplots(figsize=figsize or (max(8, 2 * n_keys), 5))

    for i, name in enumerate(methods):
        vals = [error_dicts[name].get(k, 0) for k in keys]
        offset = (i - n_methods / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=name,
            color=_PALETTE[i % len(_PALETTE)],
            alpha=0.85, edgecolor="white", linewidth=0.5,
        )
        # Value labels on bars
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([_key_label(k) for k in keys], fontsize=10)
    ax.set_ylabel("Normalised Frobenius error")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(framealpha=0.9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    _clean_axes(ax)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_time_bars(
    times: Dict[str, float],
    title: str = "Computation Time by Method",
    log_y: bool = True,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Bar chart of wall-clock times."""
    methods = list(times.keys())
    vals = [times[m] for m in methods]

    fig, ax = plt.subplots(figsize=figsize or (max(6, len(methods) * 1.5), 4))
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(methods))]
    bars = ax.bar(methods, vals, color=colors, alpha=0.85,
                  edgecolor="white", linewidth=0.5)

    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * (1.05 if log_y else 1.02),
            f"{v:.2f}s", ha="center", va="bottom", fontsize=9,
        )

    if log_y and all(v > 0 for v in vals):
        ax.set_yscale("log")
    ax.set_ylabel("Time (s)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    _clean_axes(ax)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_error_boxplot(
    all_errors: Dict[str, List[float]],
    ylabel: str = "Total HMM Error",
    title: str = "Error Distribution Across Runs",
    log_y: bool = True,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Box plot of error distributions across multiple runs.

    Parameters
    ----------
    all_errors : dict mapping method_name -> list of scalar error values
    """
    fig, ax = plt.subplots(figsize=figsize or (max(6, len(all_errors) * 1.5), 5))

    methods = list(all_errors.keys())
    data = [all_errors[m] for m in methods]

    bp = ax.boxplot(
        data, labels=methods, patch_artist=True,
        medianprops=dict(color="black", lw=2),
        whiskerprops=dict(lw=1.2),
        capprops=dict(lw=1.2),
    )
    for patch, color in zip(bp["boxes"], _PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    if log_y:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    _clean_axes(ax)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# JPT visualisation
# ---------------------------------------------------------------------------

def plot_jpt_slice(
    P: np.ndarray,
    b: Optional[int] = None,
    title: str = "JPT slice P[:, b, :]",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot a 2-D slice P[:, b, :] of a D×D×D JPT.

    Parameters
    ----------
    P : (D, D, D) array
    b : middle index (default: D//2)
    """
    D = P.shape[0]
    b = b if b is not None else D // 2

    fig, ax = plt.subplots(figsize=figsize or (6, 5))
    slice_2d = P[:, b, :]
    im = ax.imshow(slice_2d, cmap=_CMAP_PROB, aspect="auto",
                   interpolation="nearest")
    plt.colorbar(im, ax=ax, label="probability")
    ax.set_title(f"{title}  (b={b})", fontsize=11)
    ax.set_xlabel("c  (y_{t+1})")
    ax.set_ylabel("a  (y_{t-1})")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_jpt_comparison(
    P_true: np.ndarray,
    P_est: np.ndarray,
    b: Optional[int] = None,
    title: str = "JPT Comparison",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Side-by-side slices of true and estimated JPT plus difference."""
    D = P_true.shape[0]
    b = b if b is not None else D // 2

    fig, axes = plt.subplots(1, 3, figsize=figsize or (14, 4))
    fig.suptitle(f"{title}  (slice b={b})", fontsize=12, fontweight="bold")

    vmax = max(P_true[:, b, :].max(), P_est[:, b, :].max())
    diff = P_true[:, b, :] - P_est[:, b, :]
    vabs = np.abs(diff).max()

    for ax, data, cmap, vmin, ttl in [
        (axes[0], P_true[:, b, :], _CMAP_PROB, 0,     "True"),
        (axes[1], P_est[:, b, :],  _CMAP_PROB, 0,     "Estimated"),
        (axes[2], diff,             _CMAP_DIFF, -vabs, "Difference"),
    ]:
        im = ax.imshow(data, cmap=cmap, vmin=vmin,
                       vmax=(vmax if cmap == _CMAP_PROB else vabs),
                       aspect="auto", interpolation="nearest")
        plt.colorbar(im, ax=ax, shrink=0.85)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("c")
        ax.set_ylabel("a")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_jpt_unfold_comparison(
    P_true: np.ndarray,
    P_est: np.ndarray,
    mode: int = 1,
    title: str = "JPT Unfolding Comparison",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Stacked mode-n unfoldings: true, empirical, difference (3×1)."""
    from hmm_lib.core.jpt import unfold

    U_true = unfold(P_true, mode)
    U_est = unfold(P_est, mode)
    diff = U_true - U_est
    vmax = max(U_true.max(), U_est.max())
    vabs = np.abs(diff).max()
    if vmax <= 0:
        vmax = 1.0

    mode_labels = {
        0: "mode-1  P_(1)  rows: a",
        1: "mode-2  P_(2)  rows: b",
        2: "mode-3  P_(3)  rows: c",
    }

    fig_h = figsize[1] if figsize else 9
    fig_w = figsize[0] if figsize else 18
    fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_h))
    fig.suptitle(
        f"{title}  ({mode_labels.get(mode, f'mode {mode}')})",
        fontsize=12,
        fontweight="bold",
    )

    for ax, data, cmap, vmin, ttl in [
        (axes[0], U_true, _CMAP_PROB, 0, "True"),
        (axes[1], U_est, _CMAP_PROB, 0, "Empirical"),
        (axes[2], diff, _CMAP_DIFF, -vabs, "Difference"),
    ]:
        im = ax.imshow(
            data,
            cmap=cmap,
            vmin=vmin,
            vmax=(vmax if cmap == _CMAP_PROB else vabs),
            aspect="auto",
            interpolation="nearest",
        )
        plt.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
        ax.set_title(ttl, fontsize=10, loc="left")
        ax.set_xlabel("flattened modes")
        ax.set_ylabel("row index")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_jpt_unfold_all_modes(
    P_true: np.ndarray,
    P_est: np.ndarray,
    title: str = "JPT Unfoldings (all modes)",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Three rows (one per mode) comparing true vs empirical unfoldings."""
    from hmm_lib.core.jpt import unfold

    fig, axes = plt.subplots(3, 3, figsize=figsize or (14, 10))
    fig.suptitle(title, fontsize=12, fontweight="bold")
    mode_labels = ["mode 1", "mode 2", "mode 3"]

    for mode in range(3):
        U_true = unfold(P_true, mode)
        U_est = unfold(P_est, mode)
        diff = U_true - U_est
        vmax = max(U_true.max(), U_est.max(), 1e-12)
        vabs = max(np.abs(diff).max(), 1e-12)

        for col, (data, cmap, vmin, vmax_use, ttl) in enumerate([
            (U_true, _CMAP_PROB, 0, vmax, "True"),
            (U_est, _CMAP_PROB, 0, vmax, "Empirical"),
            (diff, _CMAP_DIFF, -vabs, vabs, "Difference"),
        ]):
            ax = axes[mode, col]
            im = ax.imshow(
                data,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax_use,
                aspect="auto",
                interpolation="nearest",
            )
            if mode == 0:
                ax.set_title(ttl, fontsize=10)
            if col == 0:
                ax.set_ylabel(mode_labels[mode], fontsize=10)
            plt.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_jpt_convergence(
    m_values: np.ndarray,
    errors_by_D: Dict[int, List[float]],
    title: str = "JPT Convergence: ||P^m − P^∞||_F",
    bounds_by_D: Optional[Dict[int, List[float]]] = None,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Reproduce the convergence plot from the supplementary notes.

    Parameters
    ----------
    m_values    : array of sample counts (x-axis)
    errors_by_D : dict mapping D -> list of ||P^m - P^inf||_F values
    bounds_by_D : optional dict mapping D -> theoretical bound values
    """
    fig, ax = plt.subplots(figsize=figsize or (9, 5))

    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(errors_by_D)))

    for (D_val, errors), color in zip(sorted(errors_by_D.items()), colors):
        ax.plot(m_values[:len(errors)], errors,
                color=color, lw=1.8, label=f"D = {D_val}", alpha=0.9)
        if bounds_by_D and D_val in bounds_by_D:
            ax.plot(m_values[:len(bounds_by_D[D_val])], bounds_by_D[D_val],
                    color=color, lw=1.0, ls="--", alpha=0.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of samples m", fontsize=11)
    ax.set_ylabel(r"$\|\hat{P}^m - \hat{P}^\infty\|_F$", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(title="Alphabet size", framealpha=0.9)
    _clean_axes(ax)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Emission overlap / structure
# ---------------------------------------------------------------------------

def plot_emission_overlap(
    hmm,
    channel: int = 0,
    title: Optional[str] = None,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Pairwise cosine similarity matrix of emission matrix columns.
    High similarity = states are hard to distinguish.
    """
    O = hmm.O[channel]
    norms = np.linalg.norm(O, axis=0)
    norms = np.where(norms < 1e-15, 1.0, norms)
    O_norm = O / norms[np.newaxis, :]
    gram = O_norm.T @ O_norm   # (K, K) cosine similarities

    fig, ax = plt.subplots(figsize=figsize or (5, 4))
    sns.heatmap(
        gram, ax=ax, cmap="YlOrRd", vmin=0, vmax=1,
        annot=True, fmt=".2f", linewidths=0.5,
        cbar_kws={"label": "cosine similarity"},
    )
    ax.set_title(title or f"Emission overlap — channel {channel}", fontsize=11)
    ax.set_xlabel("State k")
    ax.set_ylabel("State k'")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Full benchmark summary figure
# ---------------------------------------------------------------------------

def plot_benchmark_summary(
    error_dicts: Dict[str, Dict[str, float]],
    times: Dict[str, float],
    title: str = "Benchmark Summary",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
    footnote: Optional[str] = None,
) -> plt.Figure:
    """
    Combined figure: error bars (left) + time bars (right).

    Parameters
    ----------
    footnote :
        Optional note drawn under the figure (e.g. why errors look similar).
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=figsize or (14, 5.8)
    )
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # --- Error bars ---
    keys = ["T", "O", "total"]
    methods = list(error_dicts.keys())
    n_methods = len(methods)
    x = np.arange(len(keys))
    width = 0.72 / max(n_methods, 1)

    all_vals = [
        error_dicts[name].get(k, 0.0)
        for name in methods
        for k in keys
    ]
    ymax = max(all_vals) if all_vals else 1.0
    ymax = max(ymax, 1e-12)
    positive = [v for v in all_vals if v > 0]
    ymin = min(positive) if positive else 1e-4
    y0 = ymin * 0.5
    y1 = ymax * 1.35

    ax1.set_yscale("log")
    ax1.set_ylim(y0, y1)

    for i, name in enumerate(methods):
        vals = [error_dicts[name].get(k, 0) for k in keys]
        offset = (i - n_methods / 2 + 0.5) * width
        bars = ax1.bar(
            x + offset, vals, width,
            label=name, color=_PALETTE[i % len(_PALETTE)],
            alpha=0.85, edgecolor="white",
        )
        for bar, v in zip(bars, vals):
            if v <= 0:
                continue
            y_text = float(np.exp(0.5 * (np.log(y0) + np.log(v))))
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                y_text,
                f"{v:.3f}",
                ha="center", va="center",
                rotation=90,
                fontsize=6.5,
                color="black",
                clip_on=True,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([_key_label(k) for k in keys])
    ax1.set_ylabel("Normalised Frobenius error")
    ax1.set_title("Parameter Error")
    ax1.legend(fontsize=7.5, framealpha=0.9, loc="best")
    _set_plain_log_ticks(ax1)
    _clean_axes(ax1)

    # --- Time bars ---
    t_methods = list(times.keys())
    t_vals = [times[m] for m in t_methods]
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(t_methods))]
    bars = ax2.bar(t_methods, t_vals, color=colors, alpha=0.85,
                   edgecolor="white")
    use_log_t = (
        all(v > 0 for v in t_vals)
        and (max(t_vals) / max(min(t_vals), 1e-12) > 5)
    )
    if use_log_t:
        ax2.set_yscale("log")
        t0 = min(t_vals) * 0.45
        t1 = max(t_vals) * 1.35
        ax2.set_ylim(t0, t1)
        for bar, v in zip(bars, t_vals):
            y_text = float(np.exp(0.5 * (np.log(t0) + np.log(v))))
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                y_text,
                f"{v:.2f}s",
                ha="center", va="center",
                rotation=90,
                fontsize=8,
                color="black",
                clip_on=True,
            )
        _set_plain_log_ticks(ax2)
    else:
        for bar, v in zip(bars, t_vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                max(v, 0) * 0.5,
                f"{v:.2f}s",
                ha="center", va="center",
                rotation=90,
                fontsize=8,
                color="black",
                clip_on=True,
            )
    ax2.set_ylabel("Time (s)")
    ax2.set_title("Computation Time")
    ax2.tick_params(axis="x", labelrotation=25)
    _clean_axes(ax2)

    if footnote:
        fig.text(
            0.5, 0.01, footnote,
            ha="center", va="bottom", fontsize=8.5,
            style="italic", wrap=True,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="wheat",
                      alpha=0.55, edgecolor="0.7"),
        )
        fig.tight_layout(rect=(0, 0.10, 1, 1))
    else:
        plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _plain_log_tick(val, _pos=None) -> str:
    """Format log-axis ticks as plain decimals (0.001, 0.01, 1, …)."""
    if val is None or not np.isfinite(val) or val <= 0:
        return ""
    if val >= 1000:
        return f"{val:.0f}"
    if val >= 1:
        rounded = round(val)
        if abs(val - rounded) < 1e-9 * val:
            return str(int(rounded))
        return f"{val:.3g}"
    decimals = max(0, int(np.ceil(-np.log10(val))))
    text = f"{val:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _set_plain_log_ticks(ax) -> None:
    ax.yaxis.set_major_locator(
        LogLocator(base=10.0, subs=(1.0, 2.0, 5.0), numticks=16)
    )
    ax.yaxis.set_major_formatter(FuncFormatter(_plain_log_tick))
    ax.yaxis.set_minor_locator(
        LogLocator(base=10.0, subs=np.arange(2, 10), numticks=40)
    )
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="major", labelsize=8)
    ax.grid(True, which="major", axis="y", ls=":", alpha=0.35)


def _key_label(k: str) -> str:
    labels = {
        "T": "C(T, T̂)",
        "O": "C(O, Ô)",
        "total": "Total",
        "pi": "C(π, π̂)",
    }
    return labels.get(k, k)
