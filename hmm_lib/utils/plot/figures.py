"""
hmm_lib.utils.plot.figures
----------------------
Visualisation utilities for HMMs and solver diagnostics.

Functions
---------
plot_hmm                  Heatmap grid: π (K×1) | T | O[n] for one HMM
plot_hmm_comparison       Side-by-side heatmaps of true vs estimated HMM
plot_convergence          Loss / error vs iteration for one solver
plot_convergence_multi    Overlaid convergence curves for multiple solvers
plot_error_bars           Bar chart comparing final errors across methods
plot_jpt_slice            2-D slice of a JPT tensor (fix middle index b)
plot_tensor_slice_explorer  Interactive 3-way slice browser with marginals
plot_hmm_sequence_diagram Multichannel HMM generative block diagram
plot_cpd_rank1_decomposition  Volumetric CPD: factors + P = Σ π_k A⊗B⊗C
plot_jpt_3d               Public 3-D volumetric view of a cubic JPT
plot_jpt_noise_gallery    Noise gallery: columns=SNR, rows=PDF|3-D|unfold
plot_emission_spread_gallery  Spread gallery: columns=spread, rows=PDF|O|overlap
plot_hmm_data_overview    Multichannel emissions + data + T + state path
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
from typing import List, Optional, Dict, Tuple, Union, Sequence

from hmm_lib.utils.plot.style import (
    MATLAB_LINES,
    method_color,
    method_linestyle,
    method_marker,
    pale_color,
)
from hmm_lib.solvers.coupled.naming import method_legend



# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------

# MATLAB ColorOrder — used for anonymous series / heatmaps bars.
_PALETTE = list(MATLAB_LINES)
_CMAP_PROB  = "Blues"      # for probability matrices (0 to 1)
_CMAP_AMP   = "jet"        # amplitude: blue (low) → red (high)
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

    Layout (left → right): stationary $\\pi$ as a $K\\times 1$ heatmap,
    transition matrix $T$, then emission matrices $O[n]$ for selected
    channels.

    Parameters
    ----------
    hmm      : HMM or FitResult  (must have .T, .O, .pi)
    title    : figure title
    channels : which channels to plot (default: all, max 4)
    """
    channels = channels or list(range(min(hmm.N, 4)))
    n_cols = 2 + len(channels)   # pi + T + O channels
    fig_w = figsize[0] if figsize else max(12, 2.8 * n_cols + 0.8)
    fig_h = figsize[1] if figsize else 4

    # Narrow column for π, square-ish for T / O.
    width_ratios = [0.55, 1.35] + [1.2] * len(channels)
    fig, axes = plt.subplots(
        1, n_cols, figsize=(fig_w, fig_h),
        gridspec_kw={"width_ratios": width_ratios},
    )
    if n_cols == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # --- Stationary π (K×1 heatmap, left of T) ---
    ax = axes[0]
    pi_col = np.asarray(hmm.pi, dtype=float).reshape(-1, 1)
    sns.heatmap(
        pi_col, ax=ax, cmap=_CMAP_PROB, vmin=0, vmax=1,
        annot=True, fmt=".2f", linewidths=0.4,
        cbar=False,
        xticklabels=[r"$\pi$"],
        yticklabels=[str(k) for k in range(hmm.K)],
    )
    ax.set_title(r"Stationary $\pi$", fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("State")

    # --- Transition matrix ---
    ax = axes[1]
    sns.heatmap(
        hmm.T, ax=ax, cmap=_CMAP_PROB, vmin=0, vmax=1,
        annot=hmm.K <= 8, fmt=".2f", linewidths=0.4,
        cbar_kws={"shrink": 0.8, "label": "prob"},
    )
    ax.set_title("Transition T", fontsize=10)
    ax.set_xlabel("From state")
    ax.set_ylabel("To state")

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
        plt.close(fig)
        return None  # avoid Jupyter double-display of the returned Figure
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

    Shows T, π (1×K heatmap), and all (or selected) emission matrices O[n].
    Each heatmap is drawn with a thin outer outline.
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

    def _heatmap(ax, data, vmin, vmax, cmap, label="", annot=False, fmt=".2f"):
        arr = np.asarray(data, dtype=float)
        sns.heatmap(
            arr, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
            annot=annot, fmt=fmt,
            cbar_kws={"shrink": 0.7, "label": label},
            linewidths=0,
        )
        # Seaborn heatmaps use x in [0, ncols], y in [0, nrows] (y-axis inverted).
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        left, right = min(x0, x1), max(x0, x1)
        low, high = min(y0, y1), max(y0, y1)
        ax.plot(
            [left, right, right, left, left],
            [low, low, high, high, low],
            color="0.25", linewidth=1.0, clip_on=False, zorder=10,
        )

    def _pi_row(pi: np.ndarray) -> np.ndarray:
        return np.asarray(pi, dtype=float).reshape(1, -1)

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

    # --- Initial distribution (flat 1×K heatmaps) ---
    row = 1
    pi_true = true_hmm.pi
    pi_est = estimated.pi
    pi_diff = pi_true - pi_est
    pi_vmax = max(pi_true.max(), pi_est.max(), 1e-12)

    axes[row, 0].set_ylabel("π", fontsize=10, rotation=0, labelpad=12)
    _heatmap(axes[row, 0], _pi_row(pi_true), 0, pi_vmax, _CMAP_PROB, annot=True)
    axes[row, 0].set_yticks([])
    _heatmap(axes[row, 1], _pi_row(pi_est), 0, pi_vmax, _CMAP_PROB, annot=True)
    axes[row, 1].set_yticks([])
    if show_diff:
        vabs_pi = max(np.abs(pi_diff).max(), 1e-12)
        _heatmap(
            axes[row, 2], _pi_row(pi_diff), -vabs_pi, vabs_pi,
            _CMAP_DIFF, "Δ", annot=True,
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
        color = method_color(name, i)
        ls = method_linestyle(name, i)
        iters = np.arange(1, len(hist) + 1)
        # Lines + dashes only: dense per-iter markers hide the stroke.
        ax.plot(
            iters, hist, color=color, ls=ls, lw=1.8,
            label=method_legend(name), alpha=0.9,
        )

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
        r"$\sum_n \|\underline{\mathbf{P}}_{\mathrm{ref}}^{(n)}"
        r" - \widehat{\underline{\mathbf{P}}}^{(n)}\|_F"
        r"\;/\; \sum_n \|\underline{\mathbf{P}}_{\mathrm{ref}}^{(n)}\|_F$"
    ),
    title_top: str = r"vs ${}^{\infty}\underline{\mathbf{P}}$",
    title_bottom: str = r"vs ${}^{(m)}\underline{\mathbf{P}}$",
    floor_label: str = (
        r"Sampling floor "
        r"$\|{}^{(m)}\underline{\mathbf{P}}-{}^{\infty}\underline{\mathbf{P}}\|"
        r"/\|{}^{\infty}\underline{\mathbf{P}}\|$"
    ),
    log_y: bool = True,
    log_x: bool = True,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Normalized HMM JPT mismatch over iterations (2×1 grid).

    **Top** — ``histories_true_ref``
    ($\\underline{\\mathbf{P}}_{\\mathrm{ref}} = {}^{\\infty}\\underline{\\mathbf{P}}$).

    **Bottom** — ``histories_emp_ref``
    ($\\underline{\\mathbf{P}}_{\\mathrm{ref}} = {}^{(m)}\\underline{\\mathbf{P}}$);
    dashed line at ``floor_true``
    $= \\|{}^{(m)}\\underline{\\mathbf{P}} - {}^{\\infty}\\underline{\\mathbf{P}}\\|_F
    / \\|{}^{\\infty}\\underline{\\mathbf{P}}\\|_F$.

    See ``docs/theory/jpt.md`` / ``docs/theory/notation.md``.
    """
    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=figsize or (8, 9), sharex=True, sharey=True,
    )

    def _plot_panel(ax, histories, title, *, show_floor: bool = False):
        for i, (name, hist) in enumerate(histories.items()):
            if not hist:
                continue
            color = method_color(name, i)
            ls = method_linestyle(name, i)
            iters = np.arange(1, len(hist) + 1)
            ax.plot(
                iters, hist, color=color, ls=ls, lw=1.8,
                label=method_legend(name), alpha=0.9,
            )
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
        color = method_color(name, i)
        ls = method_linestyle(name, i)
        ax.plot(
            range(1, len(errors) + 1), errors,
            color=color, ls=ls, lw=1.8, label=method_legend(name), alpha=0.9,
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
            label=method_legend(name),
            color=method_color(name, i),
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
    colors = [method_color(m, i) for i, m in enumerate(methods)]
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
        showfliers=False,
    )
    for i, (patch, name) in enumerate(zip(bp["boxes"], methods)):
        color = method_color(name, i)
        marker = method_marker(name, i)
        patch.set_facecolor(pale_color(color, mix=0.55))
        patch.set_alpha(0.78)
        patch.set_edgecolor(color)
        # Overlay trial points with method markers (colourblind cue).
        vals = np.asarray(all_errors[name], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        jitter = (np.linspace(-0.12, 0.12, vals.size)
                  if vals.size > 1 else np.zeros(1))
        ax.plot(
            np.full(vals.size, i + 1) + jitter, vals,
            linestyle="none", marker=marker, markersize=6,
            color=color, alpha=0.9, markeredgecolor="white",
            markeredgewidth=0.5, zorder=3,
        )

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
    *,
    fixed_mode: Optional[int] = None,
    fixed_index: Optional[int] = None,
) -> Optional[plt.Figure]:
    """
    Plot a 2-D slice P[:, b, :] of a D×D×D JPT.

    Parameters
    ----------
    P : (D, D, D) array
    b : middle index (default: D//2)
    fixed_mode, fixed_index :
        Legacy aliases. ``fixed_index`` sets ``b``; ``fixed_mode`` is
        accepted for old notebooks but only mode 1 (middle index) is plotted.
    """
    D = P.shape[0]
    if b is None and fixed_index is not None:
        b = int(fixed_index)
    b = b if b is not None else D // 2
    if fixed_mode is not None and int(fixed_mode) != 1:
        raise ValueError(
            "plot_jpt_slice only supports the middle-index slice P[:, b, :] "
            f"(fixed_mode=1); got fixed_mode={fixed_mode}"
        )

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
        plt.close(fig)
        return None
    return fig


# Mode names for JPT / CPD tensors P[a,b,c] with factors A, B, C.
_TENSOR_MODE_NAMES = ("a", "b", "c")
_TENSOR_MODE_DESC = (
    r"$Y_{t-1}$ (factor $A$)",
    r"$Y_t$ (factor $B$)",
    r"$Y_{t+1}$ (factor $C$)",
)


def _tensor_slice_axes(mode: int) -> Tuple[int, int]:
    """Return the two kept axes (row_axis, col_axis) when slicing ``mode``."""
    kept = [i for i in range(3) if i != int(mode)]
    return kept[0], kept[1]


def _tensor_mode_marginal(P: np.ndarray, mode: int) -> np.ndarray:
    """Sum ``P`` over all axes except ``mode`` → 1-D profile for the slider."""
    other = tuple(i for i in range(P.ndim) if i != int(mode))
    return np.asarray(P, dtype=float).sum(axis=other)


def plot_tensor_slice_explorer(
    P: np.ndarray,
    *,
    mode: int = 2,
    index: Optional[int] = None,
    A: Optional[np.ndarray] = None,
    B: Optional[np.ndarray] = None,
    C: Optional[np.ndarray] = None,
    title: Optional[str] = None,
    cmap: Optional[str] = None,
    log: bool = False,
    interactive: bool = True,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
):
    """
    Browse slices of a 3-way tensor with edge marginals.

    Layout
    ------
    - **Centre**: heatmap of the current 2-D slice ``P`` with one index fixed.
    - **Top**: column sums of that slice (sum over rows).
    - **Left**: row sums of that slice (sum over columns).
    - **Bottom**: full 1-D marginal along the sliced mode
      (sum over the other two axes).  This profile is the slider track:
      the highlighted bar marks the active index.

    Parameters
    ----------
    P : (D0, D1, D2) array
        Tensor to explore (typically a JPT).
    mode : {0, 1, 2}
        Axis to slide along.  Default ``2`` → slices ``P[:, :, k]``
        (JPT index ``c`` / factor ``C``).
    index : int, optional
        Initial / static slice index (default: argmax of the mode marginal).
    A, B, C : optional factor matrices
        If given, the bottom panel also shows the selected row of the
        factor tied to ``mode`` (``A[k]``, ``B[k]``, or ``C[k]``).
    interactive : bool
        If True and ``ipywidgets`` is available, return an interactive
        widget with a slider.  Otherwise draw a single static figure.
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 3:
        raise ValueError(f"P must be 3-D; got shape {P.shape}")
    mode = int(mode)
    if mode not in (0, 1, 2):
        raise ValueError(f"mode must be 0, 1, or 2; got {mode}")

    D_mode = P.shape[mode]
    row_ax, col_ax = _tensor_slice_axes(mode)
    mode_marg = _tensor_mode_marginal(P, mode)
    if index is None:
        index = int(np.argmax(mode_marg)) if mode_marg.size else 0
    index = int(np.clip(index, 0, max(D_mode - 1, 0)))

    factors = (A, B, C)
    factor = factors[mode]
    if factor is not None:
        factor = np.asarray(factor, dtype=float)
        if factor.shape[0] != D_mode:
            raise ValueError(
                f"Factor for mode {mode} has {factor.shape[0]} rows, "
                f"expected {D_mode}"
            )

    row_name = _TENSOR_MODE_NAMES[row_ax]
    col_name = _TENSOR_MODE_NAMES[col_ax]
    mode_name = _TENSOR_MODE_NAMES[mode]
    if title is None:
        title = (
            f"Tensor slice explorer — fix {mode_name} "
            f"({_TENSOR_MODE_DESC[mode]})"
        )

    cmap = cmap or _CMAP_AMP
    vmin = float(P.min())
    vmax = float(P.max())
    if vmax <= vmin:
        vmax = vmin + 1e-15
    norm = None
    if log:
        pos = P[P > 0]
        floor = float(pos.min()) if pos.size else 1e-15
        norm = LogNorm(vmin=max(floor, 1e-15), vmax=max(vmax, floor * 10))

    def _draw(k: int) -> plt.Figure:
        from mpl_toolkits.axes_grid1 import make_axes_locatable

        k = int(np.clip(k, 0, D_mode - 1))
        sl = np.take(P, k, axis=mode)
        row_sums = sl.sum(axis=1)   # one value per heatmap row
        col_sums = sl.sum(axis=0)   # one value per heatmap column
        slice_mass = float(sl.sum())
        n_row, n_col = sl.shape

        # Outer grid: [heatmap+edge marginals] over [slider track]
        fig = plt.figure(figsize=figsize or (7.0, 7.4))
        gs = fig.add_gridspec(
            2, 1,
            height_ratios=[1.0, 0.30],
            hspace=0.28,
            left=0.10, right=0.96, top=0.90, bottom=0.08,
        )
        ax_heat = fig.add_subplot(gs[0])
        ax_slider = fig.add_subplot(gs[1])

        # Edge marginals + colorbar locked to the heatmap box so their
        # lengths match the heatmap borders exactly.
        divider = make_axes_locatable(ax_heat)
        ax_top = divider.append_axes("top", size="18%", pad=0.06, sharex=ax_heat)
        ax_left = divider.append_axes("left", size="18%", pad=0.06, sharey=ax_heat)
        ax_cbar = divider.append_axes("right", size="4%", pad=0.08)

        # --- heatmap fills its axes box so edge marginals share exact borders ---
        im_kw = dict(
            cmap=cmap, aspect="auto", interpolation="nearest",
            origin="upper",
            extent=(-0.5, n_col - 0.5, n_row - 0.5, -0.5),
        )
        if norm is not None:
            im = ax_heat.imshow(sl, norm=norm, **im_kw)
        else:
            im = ax_heat.imshow(sl, vmin=vmin, vmax=vmax, **im_kw)
        ax_heat.set_xlim(-0.5, n_col - 0.5)
        ax_heat.set_ylim(n_row - 0.5, -0.5)
        ax_heat.set_xlabel(f"{col_name}  (axis {col_ax})")
        ax_heat.set_ylabel(f"{row_name}  (axis {row_ax})")
        ax_heat.tick_params(labelsize=7)
        cbar = fig.colorbar(im, cax=ax_cbar)
        cbar.set_label("value" if not log else "value (log)", fontsize=9)

        # --- top: column sums, x locked to heatmap ---
        ax_top.bar(
            np.arange(n_col), col_sums,
            width=1.0, color=_PALETTE[0], align="center",
            edgecolor="none",
        )
        ax_top.set_xlim(-0.5, n_col - 0.5)
        ax_top.set_ylabel(r"$\sum$" + f" {row_name}", fontsize=8)
        ax_top.tick_params(labelbottom=False, labelsize=7)
        ax_top.set_title(
            f"{title}\n"
            f"slice {mode_name}={k}   ·   "
            f"slice mass $\\sum$={slice_mass:.4g}",
            fontsize=11, fontweight="bold", pad=6,
        )
        _clean_axes(ax_top)

        # --- left: row sums, flipped so bars grow toward the heatmap ---
        ax_left.barh(
            np.arange(n_row), row_sums,
            height=1.0, color=_PALETTE[1], align="center",
            edgecolor="none",
        )
        ax_left.set_ylim(n_row - 0.5, -0.5)
        ax_left.invert_xaxis()  # base flush with heatmap, bars to the left
        ax_left.set_xlabel(r"$\sum$" + f" {col_name}", fontsize=8)
        ax_left.tick_params(labelleft=False, labelsize=7)
        # Spine against the heatmap edge
        ax_left.spines["right"].set_visible(True)
        ax_left.spines["left"].set_visible(False)
        ax_left.spines["top"].set_visible(False)

        # --- bottom: mode marginal = slider track ---
        xs = np.arange(D_mode)
        face = [_PALETTE[3] if i == k else "#b0b0b0" for i in xs]
        ax_slider.bar(xs, mode_marg, width=0.9, color=face, align="center")
        ax_slider.axvline(k, color=_PALETTE[3], lw=1.4, alpha=0.9)
        ax_slider.set_xlim(-0.5, D_mode - 0.5)
        ax_slider.set_xlabel(
            f"slice index {mode_name}  "
            f"(slider · $\\sum_{{{row_name},{col_name}}} P$)",
            fontsize=9,
        )
        ax_slider.set_ylabel("mass", fontsize=8)
        ax_slider.tick_params(labelsize=7)
        _clean_axes(ax_slider)

        if factor is not None:
            row_f = np.asarray(factor[k], dtype=float).ravel()
            loadings = ", ".join(f"{v:.2g}" for v in row_f[:6])
            more = "…" if row_f.size > 6 else ""
            ax_slider.text(
                0.99, 0.95,
                f"factor {_TENSOR_MODE_NAMES[mode].upper()}[{k},:] "
                f"= [{loadings}{more}]",
                transform=ax_slider.transAxes,
                ha="right", va="top", fontsize=7, color="0.25",
                bbox=dict(
                    boxstyle="round,pad=0.25", fc="white", ec="0.8", alpha=0.9,
                ),
            )

        return fig

    # ---- interactive widget path ----
    if interactive:
        try:
            import ipywidgets as widgets
            from IPython.display import display, clear_output
        except ImportError:
            interactive = False

    if interactive:
        # Avoid inline backend auto-displaying every intermediate figure.
        was_interactive = plt.isinteractive()
        plt.ioff()
        out = widgets.Output()
        slider = widgets.IntSlider(
            value=index,
            min=0,
            max=max(D_mode - 1, 0),
            step=1,
            description=f"{mode_name}=",
            continuous_update=False,  # redraw once per release (less flicker)
            layout=widgets.Layout(width="70%"),
            style={"description_width": "initial"},
        )

        def _render(k: int) -> None:
            # Render to PNG so the inline backend cannot also auto-display
            # the live Figure (that was causing duplicate outputs).
            from IPython.display import Image
            import io

            with out:
                clear_output(wait=True)
                fig = _draw(int(k))
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
                plt.close(fig)
                display(Image(buf.getvalue()))

        def _on_change(change) -> None:
            if change.get("name") != "value":
                return
            _render(change["new"])

        _render(index)
        slider.observe(_on_change, names="value")

        ui = widgets.VBox([
            widgets.HTML(
                "<b>Drag the slider</b> to move along the bottom marginal "
                f"(sum over {row_name},{col_name})."
            ),
            slider,
            out,
        ])
        if was_interactive:
            plt.ion()
        if show:
            display(ui)
            return None  # avoid Jupyter auto-displaying the returned widget again
        return ui

    # ---- static figure ----
    fig = _draw(index)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig


def _jpt_volume_3d(
    ax,
    P: np.ndarray,
    *,
    vmax: float,
    threshold_frac: float = 0.12,
    cmap: str = _CMAP_AMP,
    gamma: float = 0.35,
    alpha_max: float = 0.55,
    point_size: float = 70.0,
) -> None:
    """
    Semi-transparent volumetric view of a JPT (white background, jet cmap).

    Low amplitude → blue, high → red.  Near-white cells are suppressed by
    the threshold so filled markers stay coloured.

    Uses a robust (high-percentile) scale when a few outlier cells dominate
    ``P.max()`` (e.g. edge-clipped noisy tensors), so the cloud remains
    visible instead of only corner spikes.
    """
    D = P.shape[0]
    P = np.asarray(P, dtype=float)
    peak = max(float(P.max()), 1e-15)
    # If max/mean is huge, a handful of cells own the colour scale — fall
    # back to a high percentile so the diffuse mass still draws.
    mean = float(P.mean())
    if peak / max(mean, 1e-15) > 80.0:
        vmax = max(float(np.quantile(P, 0.999)), 1e-15)
    else:
        vmax = max(float(vmax), 1e-15)
    thr = threshold_frac * vmax
    mask = P >= thr
    if not np.any(mask):
        flat = P.ravel()
        n_keep = min(400, flat.size)
        idx = np.argpartition(flat, -n_keep)[-n_keep:]
        mask = np.zeros_like(P, dtype=bool)
        mask.ravel()[idx] = True

    a, b, c = np.where(mask)
    vals = P[a, b, c]
    # Draw low → high so red peaks sit on top of the blue haze
    order = np.argsort(vals)
    a, b, c, vals = a[order], b[order], c[order], vals[order]

    # Map onto [0.20, 1] of jet so shown cells stay away from pale cyan/white
    normed = np.clip(vals / vmax, 0.0, 1.0)
    cmap_u = 0.20 + 0.80 * normed
    colors = plt.get_cmap(cmap)(cmap_u)
    colors[:, 3] = np.clip(0.12 + alpha_max * np.power(normed, gamma), 0.0, 0.75)

    ax.set_facecolor("white")
    ax.xaxis.pane.fill = True
    ax.yaxis.pane.fill = True
    ax.zaxis.pane.fill = True
    pane = (0.96, 0.96, 0.96, 1.0)
    ax.xaxis.pane.set_facecolor(pane)
    ax.yaxis.pane.set_facecolor(pane)
    ax.zaxis.pane.set_facecolor(pane)
    ax.xaxis.pane.set_edgecolor((0.7, 0.7, 0.7, 0.8))
    ax.yaxis.pane.set_edgecolor((0.7, 0.7, 0.7, 0.8))
    ax.zaxis.pane.set_edgecolor((0.7, 0.7, 0.7, 0.8))
    ax.tick_params(colors="0.25", labelsize=7)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_color("0.2")
        axis.label.set_size(8)

    ax.scatter(
        a, b, c,
        c=colors, s=point_size * (0.6 + 0.8 * normed), marker="s",
        linewidths=0, depthshade=False,
    )
    for s, e in (
        ((0, 0, 0), (D - 1, 0, 0)), ((0, 0, 0), (0, D - 1, 0)),
        ((0, 0, 0), (0, 0, D - 1)), ((D - 1, D - 1, D - 1), (0, D - 1, D - 1)),
        ((D - 1, D - 1, D - 1), (D - 1, 0, D - 1)),
        ((D - 1, D - 1, D - 1), (D - 1, D - 1, 0)),
        ((D - 1, 0, 0), (D - 1, D - 1, 0)), ((D - 1, 0, 0), (D - 1, 0, D - 1)),
        ((0, D - 1, 0), (D - 1, D - 1, 0)), ((0, D - 1, 0), (0, D - 1, D - 1)),
        ((0, 0, D - 1), (D - 1, 0, D - 1)), ((0, 0, D - 1), (0, D - 1, D - 1)),
    ):
        ax.plot(*zip(s, e), color=(0.55, 0.55, 0.55, 0.85), lw=0.7)

    ax.set_xlim(0, D - 1)
    ax.set_ylim(0, D - 1)
    ax.set_zlim(0, D - 1)
    ax.set_xlabel("a")
    ax.set_ylabel("b")
    ax.set_zlabel("c")
    ax.view_init(elev=22, azim=125)  # +90° about the c-axis vs prior view
    # Axes3D leaves large empty margins by default — zoom the cube to fill
    # most of the subplot (this is the main “white space” source).
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0), zoom=1.35)
    except TypeError:  # pragma: no cover — older matplotlib
        ax.set_box_aspect((1.0, 1.0, 1.0))
        if hasattr(ax, "dist"):
            ax.dist = 8.0


def _side_title(
    ax,
    text: str,
    *,
    fontsize: float = 9,
    x: float = -0.22,
) -> None:
    """Place a plot title vertically along the left side of the axes."""
    if not text:
        return
    # Axes3D.text expects (x,y,z,s); use text2D for figure-plane labels.
    text_fn = getattr(ax, "text2D", None)
    if text_fn is not None:
        text_fn(
            x, 0.5, text,
            transform=ax.transAxes,
            rotation=90, va="center", ha="center",
            fontsize=fontsize, color="0.15",
            clip_on=False,
        )
    else:
        ax.text(
            x, 0.5, text,
            transform=ax.transAxes,
            rotation=90, va="center", ha="center",
            fontsize=fontsize, color="0.15",
            clip_on=False,
        )


def _plot_emission_pdfs(
    ax,
    O: np.ndarray,
    *,
    n_factor: int = 2,
    title: Optional[str] = "Emission PDFs",
    title_loc: str = "top",
    title_fontsize: float = 11,
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Emission distributions as PDF-style curves.

    Curves are evaluated on ``n_factor * D`` points (default 2×D) by
    interpolating the D-bin emission matrix, so every panel uses the same
    dense grid while tensors stay at alphabet size D.

    ``title_loc``: ``"top"`` (default), ``"side"``, or ``"none"``.
    ``ylim``: optional shared ``(ymin, ymax)`` (e.g. from the clean True
    panel so noisy peaks visibly flatten).
    """
    D, K = O.shape
    n_pts = max(n_factor, 1) * D
    x_base = np.arange(D, dtype=float)
    x_fine = np.linspace(0.0, D - 1.0, n_pts)
    colors = plt.get_cmap("tab10")(np.linspace(0, 0.8, K))
    ymax = 0.0
    for k in range(K):
        y = np.interp(x_fine, x_base, O[:, k])
        ymax = max(ymax, float(y.max()))
        ax.plot(
            x_fine, y, "-", color=colors[k], lw=1.8,
            label=rf"$k={k}$",
        )
    ax.set_xlim(-0.5, D - 0.5)
    ax.set_xticks(np.linspace(0, D - 1, num=min(7, D), dtype=int))
    if ylim is not None:
        ax.set_ylim(ylim)
    else:
        ax.set_ylim(0.0, ymax * 1.15 if ymax > 0 else 1.0)
    ax.set_xlabel("bin")
    ax.set_ylabel("probability")
    if title and title_loc == "side":
        _side_title(ax, title, fontsize=title_fontsize, x=-0.28)
    elif title and title_loc == "top":
        ax.set_title(title, fontsize=title_fontsize, fontweight="bold", pad=8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, framealpha=0.9, loc="upper right")
    _clean_axes(ax)


def plot_hmm_data_overview(
    *,
    emissions: List[np.ndarray],
    series: List[np.ndarray],
    T: np.ndarray,
    states: np.ndarray,
    title: str = "Multichannel HMM: emissions, data, and hidden chain",
    epsilon: Optional[float] = None,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Schematic-style overview of a multichannel HMM.

    Layout (``N`` channels)::

        Emission PDFs_n  |  Data — channel n     (× N rows)
        Transition T     |  State path over time

    ``emissions[n]`` is ``(D, K)`` (discrete ``O`` or binned continuous
    Gaussians).  ``series[n]`` is length-``m`` observations (continuous or
    discrete).  ``states`` is the shared hidden path.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.gridspec import GridSpec

    N = len(series)
    if len(emissions) != N:
        raise ValueError("emissions and series must have the same length N")
    m = int(series[0].size)
    K = int(T.shape[0])
    t = np.arange(m)

    n_rows = N + 1
    fig_w, fig_h = figsize or (14.0, 2.15 * n_rows + 0.8)
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    fig.suptitle(title, fontsize=12, fontweight="bold", color="0.1", y=0.995)

    gs = GridSpec(
        n_rows, 2, figure=fig,
        width_ratios=[1.05, 3.4],
        height_ratios=[1.0] * n_rows,
        left=0.06, right=0.98, top=0.93, bottom=0.07,
        wspace=0.18, hspace=0.35,
    )

    # Shared y-lim for emission PDFs (first channel's peak scale).
    o0 = np.asarray(emissions[0], dtype=float)
    pdf_ylim = (0.0, float(o0.max()) * 1.15)
    # Shared y-lim for continuous series across channels.
    y_all = np.concatenate([np.asarray(s, dtype=float).ravel() for s in series])
    y_lo, y_hi = float(np.min(y_all)), float(np.max(y_all))
    y_pad = 0.06 * (y_hi - y_lo + 1e-12)
    series_ylim = (y_lo - y_pad, y_hi + y_pad)

    state_colors = plt.get_cmap("tab10")(np.linspace(0, 0.8, K))
    # Dark colours for observation traces (readable on white).
    state_colors_dark = state_colors.copy()
    state_colors_dark[:, :3] *= 0.55

    for n in range(N):
        ax_pdf = fig.add_subplot(gs[n, 0])
        _plot_emission_pdfs(
            ax_pdf, emissions[n],
            title="Emission PDFs", title_loc="side", ylim=pdf_ylim,
        )
        ax_pdf.set_ylabel(f"ch {n + 1}", fontsize=9)
        if ax_pdf.get_legend() is not None and n > 0:
            ax_pdf.get_legend().remove()

        ax_y = fig.add_subplot(gs[n, 1])
        ax_y.set_facecolor("white")
        y = np.asarray(series[n], dtype=float).ravel()
        # Connected polyline; each segment coloured by the state at t.
        pts = np.column_stack([t.astype(float), y])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        seg_colors = [state_colors_dark[int(states[i])] for i in range(m - 1)]
        ax_y.add_collection(LineCollection(
            segs, colors=seg_colors, linewidths=0.95, alpha=0.95, zorder=2,
        ))
        ax_y.set_xlim(0, m - 1)
        ax_y.set_ylim(series_ylim)
        ax_y.set_ylabel("obs", fontsize=9)
        ax_y.set_title(
            f"Data — channel {n + 1}",
            fontsize=11 if n == 0 else 10,
            fontweight="bold" if n == 0 else "normal",
            pad=6 if n == 0 else 4,
        )
        if n < N - 1:
            ax_y.set_xticklabels([])
        ax_y.grid(True, alpha=0.22, color="0.75")
        _clean_axes(ax_y)

    # Transition matrix: each column maps probability → white → state colour.
    ax_T = fig.add_subplot(gs[N, 0])
    rgba = np.ones((K, K, 4), dtype=float)
    for j in range(K):
        c = state_colors[j, :3]
        for i in range(K):
            v = float(np.clip(T[i, j], 0.0, 1.0))
            rgba[i, j, :3] = (1.0 - v) * 1.0 + v * c
            rgba[i, j, 3] = 1.0
    ax_T.imshow(rgba, aspect="equal", interpolation="nearest")
    ax_T.set_xticks(range(K))
    ax_T.set_yticks(range(K))
    ax_T.set_xticklabels([str(k) for k in range(K)])
    ax_T.set_yticklabels([str(k) for k in range(K)])
    for k, tick in enumerate(ax_T.get_xticklabels()):
        tick.set_color(state_colors[k])
        tick.set_fontweight("bold")
    for k, tick in enumerate(ax_T.get_yticklabels()):
        tick.set_color(state_colors[k])
        tick.set_fontweight("bold")
    ax_T.set_xlabel(r"from $x_t$", fontsize=9)
    ax_T.set_ylabel(r"to $x_{t+1}$", fontsize=9)
    ax_T.set_title("Transition $T$", fontsize=11, fontweight="bold", pad=6)
    for i in range(K):
        for j in range(K):
            v = float(T[i, j])
            ax_T.text(
                j, i, f"{v:.3f}",
                ha="center", va="center",
                fontsize=7,
                color="white" if v > 0.45 else "0.15",
            )

    # State path — one coloured step polyline (no background fill overlay).
    ax_s = fig.add_subplot(gs[N, 1])
    ax_s.set_facecolor("white")
    states = np.asarray(states, dtype=int).ravel()
    if states.size != m:
        raise ValueError(f"states length {states.size} != series length {m}")

    from matplotlib.lines import Line2D

    segs: List = []
    seg_colors: List = []
    for i in range(m - 1):
        si = int(states[i])
        segs.append([(float(i), float(si)), (float(i + 1), float(si))])
        seg_colors.append(state_colors[si])
        sj = int(states[i + 1])
        if sj != si:
            segs.append([(float(i + 1), float(si)), (float(i + 1), float(sj))])
            seg_colors.append(state_colors[sj])
    ax_s.add_collection(LineCollection(
        segs, colors=seg_colors, linewidths=2.0,
        capstyle="butt", zorder=2,
    ))
    ax_s.set_xlim(-0.5, m - 0.5)
    ax_s.set_ylim(-0.5, K - 0.5)
    ax_s.set_yticks(range(K))
    ax_s.set_ylabel("state", fontsize=9)
    ax_s.set_xlabel("time $t$", fontsize=10)
    ax_s.set_title("State path over time", fontsize=11, fontweight="bold", pad=6)
    ax_s.grid(True, axis="x", alpha=0.22, color="0.75")
    ax_s.legend(
        handles=[
            Line2D([0], [0], color=state_colors[k], lw=2.0, label=rf"$k={k}$")
            for k in range(K)
        ],
        fontsize=7, loc="upper right", ncol=min(K, 4), framealpha=0.95,
    )
    _clean_axes(ax_s)

    n_trans = int(np.sum(states[1:] != states[:-1]))
    diag = np.diag(T)
    eps_txt = (
        rf", $\varepsilon={epsilon:g}$ ($T\propto I+\varepsilon|Z|$, $Z\sim\mathcal{{N}}$)"
        if epsilon is not None else ""
    )
    fig.text(
        0.5, 0.01,
        rf"$K={K}$, $N={N}$ channels, window $m={m}${eps_txt}, "
        rf"$\mathrm{{diag}}(T)\in[{diag.min():.2f},{diag.max():.2f}]$, "
        rf"transitions $= {n_trans}$",
        ha="center", fontsize=8, style="italic", color="0.35",
    )

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    if show:
        plt.show()
        plt.close(fig)
        return None  # avoid Jupyter double-display of the returned Figure
    return fig


def _format_gallery_snr(snr: float) -> str:
    """Compact SNR string for gallery row labels."""
    if not np.isfinite(snr) or snr <= 0:
        return r"SNR $=\infty$"
    log10 = float(np.log10(snr))
    if abs(log10 - round(log10)) < 1e-9:
        e = int(round(log10))
        if e == 0:
            return r"SNR $=1$"
        return rf"SNR $=10^{{{e}}}$"
    # Prefer plain integers when close (e.g. 20).
    if abs(snr - round(snr)) < 1e-9 and 1 <= snr < 1000:
        return rf"SNR $={int(round(snr))}$"
    return rf"SNR $={snr:.3g}$"


def _gallery_row_kind_snr(row) -> tuple[str, str]:
    """
    Normalize a gallery row to (kind_title, snr_text).

    Accepts either the new dict form
    ``{"kind": "true"|"empirical", "snr": float, "P": ...}``
    or the legacy ``(label, P)`` tuple.
    """
    if isinstance(row, dict):
        kind = str(row.get("kind", "empirical")).lower()
        kind_title = "True" if kind.startswith("true") else "Empirical"
        snr = float(row.get("snr", float("inf")))
        return kind_title, _format_gallery_snr(snr)
    # Legacy: (label, P)
    label = str(row[0])
    low = label.lower()
    kind_title = "True" if "true" in low else "Empirical"
    # Try to reuse SNR substring from the old label.
    if "snr" in low or r"\infty" in label or "inf" in low:
        # Keep the math SNR fragment if present after '(' .
        if "(" in label and ")" in label:
            inner = label[label.find("(") + 1:label.rfind(")")]
            return kind_title, inner.strip()
    return kind_title, label


def plot_jpt_noise_gallery(
    tensors,
    *,
    emissions: Optional[List[np.ndarray]] = None,
    unfold_mode: int = 1,
    threshold_frac: float = 0.12,
    title: str = "JPT tensors under additive noise",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Gallery of JPT tensors under noise (transposed layout).

    **Columns** = noise conditions (True / Empirical + SNR).
    **Rows** = Emission PDFs | volumetric 3-D | mode unfolding.

    ``tensors`` may be a list of dicts ``{"kind", "snr", "P"}`` or legacy
    ``(label, P)`` tuples.
    """
    from hmm_lib.core.jpt import unfold
    from matplotlib.colors import LogNorm
    from matplotlib.gridspec import GridSpec

    if not tensors:
        raise ValueError("tensors must be non-empty")
    if emissions is not None and len(emissions) != len(tensors):
        raise ValueError("emissions must match tensors length")

    n = len(tensors)  # noise columns
    Ps = []
    for row in tensors:
        if isinstance(row, dict):
            Ps.append(np.asarray(row["P"], dtype=float))
        else:
            Ps.append(np.asarray(row[1], dtype=float))

    unfoldings = [unfold(P, unfold_mode) for P in Ps]
    uvmax = max(float(U.max()) for U in unfoldings)
    uvmax = max(uvmax, 1e-15)
    positive = [float(U[U > 0].min()) for U in unfoldings if np.any(U > 0)]
    uvmin = max(min(positive) if positive else uvmax * 1e-6, uvmax * 1e-5)

    has_pdf = emissions is not None
    n_view = 3 if has_pdf else 2
    # Wide figure: one column per noise level, with breathing room.
    fig_w = figsize[0] if figsize else max(2.85 * n + 2.0, 18.0)
    fig_h = figsize[1] if figsize else (9.4 if has_pdf else 6.8)
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    fig.suptitle(title, fontsize=12, fontweight="bold", color="0.1", y=0.98)

    # Col 0 = row labels; remaining = noise conditions.
    width_ratios = [0.55] + [1.0] * n
    if has_pdf:
        height_ratios = [1.0, 1.35, 1.05]
        view_names = [
            "Emission PDFs",
            "JPT (3-D)",
            f"mode-{unfold_mode} unfolding (log)",
        ]
    else:
        height_ratios = [1.35, 1.05]
        view_names = [
            "JPT (3-D)",
            f"mode-{unfold_mode} unfolding (log)",
        ]

    gs = GridSpec(
        n_view, n + 1, figure=fig,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        left=0.03, right=0.91, top=0.88, bottom=0.07,
        wspace=0.22, hspace=0.32,
    )

    log_norm = LogNorm(vmin=uvmin, vmax=uvmax)
    im = None
    col_meta = [_gallery_row_kind_snr(row) for row in tensors]
    peak_means = [
        float(P.max()) / max(float(P.mean()), 1e-15) for P in Ps
    ]

    # Shared PDF y-axis from the True (first) emission matrix so noisy
    # panels show flattening instead of auto-rescaling.
    pdf_ylim = None
    if has_pdf:
        o0 = np.asarray(emissions[0], dtype=float)
        pdf_ylim = (0.0, float(o0.max()) * 1.15)

    for v in range(n_view):
        # --- left row label ---
        ax_lab = fig.add_subplot(gs[v, 0])
        ax_lab.set_axis_off()
        ax_lab.text(
            0.5, 0.5, view_names[v],
            transform=ax_lab.transAxes,
            ha="center", va="center",
            fontsize=13, fontweight="bold", color="0.1",
            rotation=90,
        )

        for j in range(n):
            kind_title, snr_text = col_meta[j]
            col_title = f"{kind_title}\n{snr_text}"
            col_sub = f"max/mean={peak_means[j]:.1f}"

            if has_pdf and v == 0:
                ax = fig.add_subplot(gs[v, j + 1])
                _plot_emission_pdfs(
                    ax, emissions[j],
                    title=None,
                    title_loc="none",
                    ylim=pdf_ylim,
                )
                # Legend only on the first noise column.
                if j > 0 and ax.get_legend() is not None:
                    ax.get_legend().remove()
                if j == 0:
                    ax.set_ylabel("probability")
                else:
                    ax.set_ylabel("")
                ax.set_title(
                    col_title, fontsize=11, fontweight="bold", pad=6,
                )
                ax.text(
                    0.98, 0.98, col_sub,
                    transform=ax.transAxes,
                    ha="right", va="top",
                    fontsize=7.5, style="italic", color="0.4",
                )

            elif (has_pdf and v == 1) or (not has_pdf and v == 0):
                ax = fig.add_subplot(
                    gs[v, j + 1], projection="3d", facecolor="white",
                )
                _jpt_volume_3d(
                    ax, Ps[j],
                    vmax=max(float(Ps[j].max()), 1e-15),
                    threshold_frac=threshold_frac,
                    cmap=_CMAP_AMP,
                )
                if not has_pdf:
                    ax.set_title(
                        col_title, fontsize=11, fontweight="bold", pad=6,
                    )
                    ax.text2D(
                        0.98, 0.98, col_sub,
                        transform=ax.transAxes,
                        ha="right", va="top",
                        fontsize=7.5, style="italic", color="0.4",
                    )

            else:
                ax = fig.add_subplot(gs[v, j + 1])
                U_plot = np.maximum(unfoldings[j], uvmin)
                im = ax.imshow(
                    U_plot, cmap=_CMAP_AMP, norm=log_norm,
                    aspect="auto", interpolation="nearest",
                )
                ax.set_xlabel("flattened modes", fontsize=8)
                if j == 0:
                    ax.set_ylabel("row index", fontsize=8)
                else:
                    ax.set_ylabel("")

    if im is not None:
        cax = fig.add_axes([0.925, 0.10, 0.012, 0.28])
        fig.colorbar(im, cax=cax, label="probability (log scale)")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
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
    titles: Optional[Tuple[str, ...]] = None,
    *,
    show_diff: bool = True,
    log: bool = False,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """Stacked mode-n unfoldings: true vs estimated (optional difference).

    Parameters
    ----------
    titles :
        Optional labels for the first two (or all three) panels; defaults
        are ``True``, ``Empirical``, ``Difference``.
    show_diff :
        If False, only the two factor panels are drawn (no difference row).
    log :
        If True, colour both probability panels with a shared ``LogNorm``
        so faint mass is visible.
    """
    from matplotlib.colors import LogNorm
    from hmm_lib.core.jpt import unfold

    U_true = unfold(P_true, mode)
    U_est = unfold(P_est, mode)
    vmax = float(max(U_true.max(), U_est.max()))
    if vmax <= 0:
        vmax = 1.0

    mode_labels = {
        0: "mode-1  P_(1)  rows: a",
        1: "mode-2  P_(2)  rows: b",
        2: "mode-3  P_(3)  rows: c",
    }
    panel = ["True", "Empirical", "Difference"]
    if titles is not None:
        for i, lab in enumerate(titles[:3]):
            panel[i] = str(lab)

    n_rows = 3 if show_diff else 2
    fig_h = figsize[1] if figsize else (9.0 if show_diff else 6.2)
    fig_w = figsize[0] if figsize else 18
    fig, axes = plt.subplots(n_rows, 1, figsize=(fig_w, fig_h))
    if n_rows == 1:
        axes = [axes]
    fig.suptitle(
        f"{title}  ({mode_labels.get(mode, f'mode {mode}')})",
        fontsize=12,
        fontweight="bold",
    )

    if log:
        pos = np.concatenate([U_true.ravel(), U_est.ravel()])
        pos = pos[pos > 0]
        vmin_log = float(pos.min()) if pos.size else vmax * 1e-6
        # Floor so near-zeros don't dominate the log range.
        vmin_log = max(vmin_log, vmax * 1e-5)
        norm = LogNorm(vmin=vmin_log, vmax=vmax)
        for ax, data, ttl in (
            (axes[0], U_true, panel[0]),
            (axes[1], U_est, panel[1]),
        ):
            im = ax.imshow(
                np.ma.masked_less_equal(data, 0.0),
                cmap=_CMAP_PROB, norm=norm,
                aspect="auto", interpolation="nearest",
            )
            plt.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
            ax.set_title(ttl, fontsize=10, loc="left")
            ax.set_xlabel("flattened modes")
            ax.set_ylabel("row index")
    else:
        for ax, data, ttl in (
            (axes[0], U_true, panel[0]),
            (axes[1], U_est, panel[1]),
        ):
            im = ax.imshow(
                data, cmap=_CMAP_PROB, vmin=0, vmax=vmax,
                aspect="auto", interpolation="nearest",
            )
            plt.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
            ax.set_title(ttl, fontsize=10, loc="left")
            ax.set_xlabel("flattened modes")
            ax.set_ylabel("row index")

    if show_diff:
        diff = U_true - U_est
        vabs = float(np.abs(diff).max()) or 1.0
        im = axes[2].imshow(
            diff, cmap=_CMAP_DIFF, vmin=-vabs, vmax=vabs,
            aspect="auto", interpolation="nearest",
        )
        plt.colorbar(im, ax=axes[2], shrink=0.85, pad=0.01)
        axes[2].set_title(panel[2], fontsize=10, loc="left")
        axes[2].set_xlabel("flattened modes")
        axes[2].set_ylabel("row index")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None  # avoid Jupyter double-display of the returned Figure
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
    channel: Optional[Union[int, Sequence[int]]] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Pairwise cosine similarity of emission-matrix columns.

    High similarity = states are hard to distinguish.

    Parameters
    ----------
    channel :
        ``None`` (default) → one panel per channel.
        ``int`` → that channel only.
        sequence of ints → those channels in order.
    """
    N = len(hmm.O)
    if channel is None:
        channels = list(range(N))
    elif isinstance(channel, (int, np.integer)):
        channels = [int(channel)]
    else:
        channels = [int(c) for c in channel]
    if not channels:
        raise ValueError("channel list is empty")
    for c in channels:
        if c < 0 or c >= N:
            raise ValueError(f"channel {c} out of range for N={N}")

    def _gram(O: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(O, axis=0)
        norms = np.where(norms < 1e-15, 1.0, norms)
        O_norm = O / norms[np.newaxis, :]
        return O_norm.T @ O_norm

    n = len(channels)
    ncols = 1
    nrows = 1
    if n == 1:
        fig_w, fig_h = figsize or (5.6, 4.2)
        fig = plt.figure(figsize=(fig_w, fig_h))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.12)
        axes = [fig.add_subplot(gs[0, 0])]
        cax = fig.add_subplot(gs[0, 1])
    else:
        ncols = min(n, 5)
        nrows = int(np.ceil(n / ncols))
        fig_w = figsize[0] if figsize else max(3.4 * ncols + 1.2, 7.0)
        fig_h = figsize[1] if figsize else max(3.1 * nrows + 0.4, 3.8)
        fig = plt.figure(figsize=(fig_w, fig_h))
        gs = fig.add_gridspec(
            nrows, ncols + 1,
            width_ratios=[1.0] * ncols + [0.055],
            wspace=0.40, hspace=0.40,
            left=0.06, right=0.91, top=0.88, bottom=0.12,
        )
        axes = [
            fig.add_subplot(gs[i // ncols, i % ncols])
            for i in range(n)
        ]
        # Colorbar spans all rows in the last column.
        cax = fig.add_subplot(gs[:, -1])

    last_hm = None
    for i, c in enumerate(channels):
        ax = axes[i]
        gram = _gram(np.asarray(hmm.O[c], dtype=float))
        last_hm = sns.heatmap(
            gram, ax=ax, cmap="YlOrRd", vmin=0, vmax=1,
            annot=True, fmt=".2f", linewidths=0.5,
            cbar=False,
        )
        ax.set_title(f"channel {c}", fontsize=10)
        ax.set_xlabel("State k")
        ax.set_ylabel("State k'" if (i % ncols) == 0 else "")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    elif n == 1:
        axes[0].set_title(f"Emission overlap — channel {channels[0]}", fontsize=11)
    else:
        fig.suptitle("Emission overlap (cosine similarity)", fontsize=12, fontweight="bold")

    if last_hm is not None:
        fig.colorbar(
            last_hm.collections[0], cax=cax, label="cosine similarity",
        )

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None  # avoid Jupyter double-display of the returned Figure
    return fig


def plot_emission_spread_gallery(
    spreads: List[float],
    *,
    K: int = 4,
    D: int = 24,
    epsilon: float = 0.1,
    seed: int = 0,
    channel: int = 0,
    title: str = "Emissions under different emission_spread",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """
    Gallery of categorical emissions as ``emission_spread`` varies.

    Layout mirrors ``plot_jpt_noise_gallery`` (columns = conditions), but the
    dial is **spread** rather than SNR:

    **Columns** = ``emission_spread`` values (small → hard / overlapped;
    large → easy / peaked).
    **Rows** = emission PDF curves | $O$ heatmap | cosine-overlap matrix.

    Each column uses ``HMM.random(..., emission_spread=s, rng=seed)`` so the
    random layout is comparable across columns (same seed); only bump width
    changes with spread.
    """
    from matplotlib.gridspec import GridSpec

    if not spreads:
        raise ValueError("spreads must be non-empty")

    # Import here to avoid a circular import at module load.
    from hmm_lib.core.hmm.model import HMM
    from hmm_lib.utils.metrics.bounds import overlap_norm_metric

    n = len(spreads)
    Os: List[np.ndarray] = []
    grams: List[np.ndarray] = []
    scores: List[float] = []
    for s in spreads:
        hmm = HMM.random(
            K=K, D=D, N=max(channel + 1, 1),
            epsilon=epsilon, emission_spread=float(s),
            rng=np.random.default_rng(seed),
        )
        O = np.asarray(hmm.O[channel], dtype=float)
        Os.append(O)
        norms = np.linalg.norm(O, axis=0)
        norms = np.where(norms < 1e-15, 1.0, norms)
        On = O / norms[np.newaxis, :]
        grams.append(On.T @ On)
        scores.append(overlap_norm_metric(O))

    # Shared PDF y-lim from the *largest* spread (sharpest peaks) so wide
    # bumps look flatter in comparison — same idea as clean-O in the noise gallery.
    sharp = Os[int(np.argmax(spreads))]
    pdf_ylim = (0.0, float(sharp.max()) * 1.15)

    fig_w = figsize[0] if figsize else max(2.7 * n + 1.8, 14.0)
    fig_h = figsize[1] if figsize else 8.6
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    fig.suptitle(title, fontsize=12, fontweight="bold", color="0.1", y=0.98)

    width_ratios = [0.55] + [1.0] * n
    gs = GridSpec(
        3, n + 1, figure=fig,
        width_ratios=width_ratios,
        height_ratios=[1.05, 1.15, 1.05],
        left=0.04, right=0.98, top=0.90, bottom=0.06,
        wspace=0.28, hspace=0.38,
    )

    row_names = [
        "Emission PDFs",
        r"Emission $O$ (heatmap)",
        "Cosine overlap",
    ]
    for r, name in enumerate(row_names):
        ax = fig.add_subplot(gs[r, 0])
        ax.set_axis_off()
        ax.text(
            0.95, 0.5, name, transform=ax.transAxes,
            ha="right", va="center", fontsize=10, fontweight="bold",
            color="0.2",
        )

    for j, (s, O, G, score) in enumerate(zip(spreads, Os, grams, scores)):
        # --- PDF curves ---
        ax = fig.add_subplot(gs[0, j + 1])
        _plot_emission_pdfs(
            ax, O,
            title=rf"spread$={s:g}$" + "\n" + rf"$\phi={score:.3f}$",
            title_loc="top",
            title_fontsize=10, ylim=pdf_ylim,
        )
        if j > 0:
            ax.set_ylabel("")

        # --- O heatmap ---
        ax = fig.add_subplot(gs[1, j + 1])
        sns.heatmap(
            O, ax=ax, cmap=_CMAP_PROB, vmin=0, vmax=float(sharp.max()),
            cbar=(j == n - 1),
            cbar_kws={"shrink": 0.75, "label": "prob"} if j == n - 1 else None,
            xticklabels=range(K), yticklabels=False,
        )
        ax.set_xlabel("state $k$")
        ax.set_ylabel("symbol $d$" if j == 0 else "")
        ax.set_title(rf"$O$ @ spread$={s:g}$", fontsize=10, pad=4)

        # --- overlap ---
        ax = fig.add_subplot(gs[2, j + 1])
        sns.heatmap(
            G, ax=ax, cmap="YlOrRd", vmin=0, vmax=1,
            annot=K <= 6, fmt=".2f", linewidths=0.4,
            cbar=(j == n - 1),
            cbar_kws={"shrink": 0.75, "label": "cosine"} if j == n - 1 else None,
            xticklabels=range(K), yticklabels=range(K),
        )
        ax.set_xlabel("state $k$")
        ax.set_ylabel("state $k'$" if j == 0 else "")
        ax.set_title("overlap", fontsize=10, pad=4)

    fig.text(
        0.5, 0.01,
        r"$\phi=\|G-I\|_F/\sqrt{K(K-1)}$ (Frobenius column overlap). "
        r"Larger emission_spread $\Rightarrow$ narrower bumps $\Rightarrow$ smaller $\phi$.",
        ha="center", fontsize=9, color="0.35",
    )

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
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
            label=method_legend(name), color=method_color(name, i),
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
    t_labels = [method_legend(m) for m in t_methods]
    t_vals = [times[m] for m in t_methods]
    colors = [method_color(m, i) for i, m in enumerate(t_methods)]
    bars = ax2.bar(t_labels, t_vals, color=colors, alpha=0.85,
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
    ax2.tick_params(axis="x", labelrotation=30)
    for tick in ax2.get_xticklabels():
        tick.set_ha("right")
        tick.set_fontsize(8)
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
# Math-foundations diagrams (HMM sequence, JPT volume, CPD rank-1 sum)
# ---------------------------------------------------------------------------

def plot_hmm_sequence_diagram(
    *,
    n_steps: int = 4,
    n_channels: int = 3,
    title: str = "Multichannel HMM generative story",
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """
    Block diagram of a multichannel HMM path.

    Shared hidden chain (T, pi); at each time, N channel emissions
    O^(n) produce Y_t^(n).
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    if n_steps < 2:
        raise ValueError("n_steps must be >= 2")
    if n_channels < 1:
        raise ValueError("n_channels must be >= 1")

    # Layout in axes fractions; keep padding so patches / labels stay in-frame.
    x_pitch = 1.55
    x0 = 1.55
    y_x = 0.82
    y_obs0 = 0.52
    y_gap = 0.13
    y_min = y_obs0 - (n_channels - 1) * y_gap - 0.16
    fig_w = figsize[0] if figsize else max(9.0, 1.7 * n_steps + 2.5)
    fig_h = figsize[1] if figsize else max(4.0, 3.0 + 0.55 * n_channels)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(-0.05, x0 + (n_steps - 1) * x_pitch + 1.55)
    ax.set_ylim(y_min, 1.08)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)

    def _box(x, y, text, *, fc, tw=0.85, th=0.085, fs=9):
        ax.add_patch(FancyBboxPatch(
            (x - tw / 2, y - th / 2), tw, th,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=fc, edgecolor="0.25", linewidth=1.2, zorder=2,
            clip_on=True,
        ))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                fontweight="bold", zorder=3, clip_on=True)

    def _arrow(x0_, y0_, x1_, y1_, label=None, *, color="0.3", fs=8):
        ax.add_patch(FancyArrowPatch(
            (x0_, y0_), (x1_, y1_), arrowstyle="-|>", mutation_scale=10,
            lw=1.2, color=color, zorder=1, clip_on=True,
        ))
        if label is not None:
            ax.text(
                0.5 * (x0_ + x1_), 0.5 * (y0_ + y1_) + (0.03 if abs(y0_ - y1_) < 1e-9 else 0.0),
                label, ha="center", va="bottom" if abs(y0_ - y1_) < 1e-9 else "center",
                fontsize=fs, color=color, clip_on=True,
            )

    _box(0.45, y_x, r"$\pi$", fc="#e8f1ff", tw=0.55, th=0.08)
    _arrow(0.75, y_x, 1.10, y_x)

    xs = [x0 + i * x_pitch for i in range(n_steps)]
    for i, x in enumerate(xs):
        t = i + 1
        _box(x, y_x, rf"$X_{{{t}}}$", fc="#d9ecff", tw=0.9, th=0.09, fs=10)
        if i < n_steps - 1:
            _arrow(x + 0.48, y_x, xs[i + 1] - 0.48, y_x, r"$T$", fs=9)
        # one bracket arrow from X down, label O^{(n)} beside the stack
        y_last = y_obs0 - (n_channels - 1) * y_gap
        _arrow(x, y_x - 0.055, x, y_obs0 + 0.05, None, color="0.45")
        ax.text(
            x + 0.48, 0.5 * (y_x + y_obs0),
            r"$O^{(n)}$", fontsize=8, color="0.4", ha="left", va="center",
            clip_on=True,
        )
        for n in range(n_channels):
            y = y_obs0 - n * y_gap
            _box(
                x, y, rf"$Y_{{{t}}}^{{({n + 1})}}$",
                fc="#ffe8cc", tw=0.95, th=0.07, fs=8,
            )

    ax.text(xs[-1] + 0.95, y_x, r"$\cdots$", ha="center", va="center", fontsize=14)
    ax.text(
        0.5 * (xs[0] + xs[-1]), y_min + 0.05,
        rf"Shared $(T,\pi)$  ·  $N={n_channels}$ observation channels",
        ha="center", fontsize=9, color="0.35",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.08)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig


def plot_jpt_3d(
    P: np.ndarray,
    *,
    title: str = "Joint probability tensor $P$",
    threshold_frac: float = 0.08,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """Public 3-D volumetric view of a single JPT (wrapper around ``_jpt_volume_3d``)."""
    P = np.asarray(P, dtype=float)
    if P.ndim != 3 or P.shape[0] != P.shape[1] or P.shape[1] != P.shape[2]:
        raise ValueError(f"P must be cubic (D,D,D); got {P.shape}")

    fig = plt.figure(figsize=figsize or (4.0, 3.4))
    ax = fig.add_subplot(111, projection="3d")
    _jpt_volume_3d(
        ax, P, vmax=float(P.max()), threshold_frac=threshold_frac, point_size=26.0,
    )
    ax.set_title(title, fontsize=11, fontweight="bold", pad=4)
    fig.text(
        0.5, 0.02,
        r"$P_{abc}=P(Y_{t-1}=a,\,Y_t=b,\,Y_{t+1}=c)$",
        ha="center", fontsize=9, color="0.35",
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig


def plot_cpd_rank1_decomposition(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    lam: np.ndarray,
    *,
    P: Optional[np.ndarray] = None,
    title: str = r"$P$ as a sum of rank-1 tensors",
    max_components: Optional[int] = None,
    figsize: Optional[Tuple] = None,
    show: bool = True,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    r"""
    CPD visualisation with volumetric JPTs (not schematic bar-glyphs).

    Column layout (equal-width panels so all 3-D axes match)
    -------------------------------------------------------
    - Col 0: $\pi$ (top), spacer, volumetric $P$ (bottom).
    - Col $k{+}1$: the three mode vectors $A_{:k},B_{:k},C_{:k}$ as a
      $D\times 3$ heatmap and as overlaid line plots, then the rank-1
      volume $\pi_k A_{:k}\otimes B_{:k}\otimes C_{:k}$.
    """
    from matplotlib.gridspec import GridSpec

    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    C = np.asarray(C, dtype=float)
    lam = np.asarray(lam, dtype=float).ravel()
    D, K = A.shape
    if B.shape != (D, K) or C.shape != (D, K) or lam.size != K:
        raise ValueError("A,B,C must be (D,K) and lam length K")

    n_show = K if max_components is None else min(K, int(max_components))
    comps = [
        lam[k] * np.multiply.outer(np.multiply.outer(A[:, k], B[:, k]), C[:, k])
        for k in range(n_show)
    ]
    if P is None:
        P_plot = np.sum(
            [
                lam[k] * np.multiply.outer(np.multiply.outer(A[:, k], B[:, k]), C[:, k])
                for k in range(K)
            ],
            axis=0,
        )
    else:
        P_plot = np.asarray(P, dtype=float)

    # Distinct colors for the three modes A,B,C (not for states).
    mode_colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    state_colors = plt.get_cmap("tab10")(np.linspace(0, 0.85, max(n_show, 1)))

    n_cols = 1 + n_show
    fig_w = figsize[0] if figsize else max(10.5, 2.55 * n_cols)
    fig_h = figsize[1] if figsize else 8.0
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.985)

    # Equal column widths → identical 3-D panel sizes.
    gs = GridSpec(
        3, n_cols, figure=fig,
        height_ratios=[1.05, 0.95, 1.35],
        left=0.04, right=0.99, top=0.92, bottom=0.045,
        wspace=0.30, hspace=0.40,
    )

    # --- column 0: π, spacer, P ---
    ax_pi = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        lam.reshape(-1, 1), ax=ax_pi, cmap=_CMAP_PROB, vmin=0, vmax=1,
        annot=True, fmt=".2f", cbar=False, linewidths=0.4,
        xticklabels=[r"$\pi$"], yticklabels=[str(k) for k in range(K)],
    )
    ax_pi.set_title(r"$\pi$", fontsize=11, fontweight="bold")

    fig.add_subplot(gs[1, 0]).axis("off")

    vmax = max(float(P_plot.max()), 1e-15)
    vol_kw = dict(vmax=vmax, point_size=16.0)
    axP = fig.add_subplot(gs[2, 0], projection="3d")
    _jpt_volume_3d(axP, P_plot, threshold_frac=0.08, **vol_kw)
    axP.set_title(r"$P$", fontsize=11, fontweight="bold", pad=2)

    # Shared scales across state columns
    x = np.arange(D)
    stack_max = max(
        float(np.max(np.column_stack([A[:, k], B[:, k], C[:, k]])))
        for k in range(n_show)
    )
    y_max = max(stack_max * 1.08, 1e-9)
    heat_vmax = max(stack_max, 1e-12)

    for k in range(n_show):
        col = k + 1
        # 1-based labels (A_1, B_1, C_1)
        k1 = k + 1
        M_k = np.column_stack([A[:, k], B[:, k], C[:, k]])
        xtick = [rf"$A_{{:{k1}}}$", rf"$B_{{:{k1}}}$", rf"$C_{{:{k1}}}$"]

        ax = fig.add_subplot(gs[0, col])
        sns.heatmap(
            M_k, ax=ax, cmap=_CMAP_PROB, vmin=0, vmax=heat_vmax,
            cbar=False, xticklabels=xtick, yticklabels=False,
        )
        ax.set_title(rf"$A_{{:{k1}}},\,B_{{:{k1}}},\,C_{{:{k1}}}$", fontsize=10)
        ax.tick_params(axis="x", labelsize=8)

        axv = fig.add_subplot(gs[1, col])
        for vec, lab, c in (
            (A[:, k], rf"$A_{{:{k1}}}$", mode_colors[0]),
            (B[:, k], rf"$B_{{:{k1}}}$", mode_colors[1]),
            (C[:, k], rf"$C_{{:{k1}}}$", mode_colors[2]),
        ):
            axv.plot(x, vec, color=c, lw=1.7, label=lab)
        axv.set_xlim(0, D - 1)
        axv.set_ylim(0, y_max)
        axv.set_xlabel("symbol", fontsize=8)
        axv.set_ylabel("prob" if k == 0 else "", fontsize=8)
        axv.set_title(rf"mode vectors for $k={k1}$", fontsize=9)
        if k == n_show - 1:
            axv.legend(fontsize=7, loc="upper right", frameon=False)

        ax3 = fig.add_subplot(gs[2, col], projection="3d")
        _jpt_volume_3d(
            ax3, comps[k], threshold_frac=0.04, alpha_max=0.7, **vol_kw,
        )
        ax3.set_title(
            rf"$\pi_{{{k1}}}\,A_{{:{k1}}}\otimes B_{{:{k1}}}\otimes C_{{:{k1}}}$",
            fontsize=9, color=state_colors[k], pad=2,
        )

    fig.text(
        0.5, 0.005,
        r"$P=\sum_k \pi_k\,A_{:k}\otimes B_{:k}\otimes C_{:k}$"
        r"  (vector outer products; not Khatri–Rao)"
        r"  ·  each column $k$ shows the three mode vectors of that rank-1 term",
        ha="center", fontsize=9, color="0.35",
    )

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
        plt.close(fig)
        return None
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
