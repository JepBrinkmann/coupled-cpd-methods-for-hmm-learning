"""
Plot channel-weights Δ heatmap and noise sync panel (SNR axis).

Uses shared ``method_legend`` / ``method_color`` / ``method_marker`` /
``method_linestyle`` from ``hmm_lib.utils.plot.style``.

Noise axis is power SNR ``σ_sig²/σ_n²`` (∞ → 0.1, log), matching
``jpt_noise_tensors`` / ``jpt_noise_recovery`` — not ``σ_n²/σ_sig²``.

Usage::

    python tests/analysis/plot_weights_and_noise_panels.py
"""

from __future__ import annotations

import json
import os
import re
import runpy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib.solvers.coupled.naming import method_legend
from hmm_lib.solvers.coupled.registry import (
    COUPLING_BLOCK_EXPERIMENTAL,
    COUPLING_BLOCK_ORDER,
)
from hmm_lib.utils.plot.style import (
    method_linestyle,
    method_marker_props,
)
from tests.analysis.jpt_noise_tensors import DEFAULT_SNR_VALUES
from tests.common.sweep_common import (
    configure_matplotlib,
    default_data_dir,
    default_plot_dir,
)

# ∞ always separate; finite grid shared with jpt_noise_tensors.
STANDARD_SNR_VALUES: Tuple[float, ...] = tuple(float(s) for s in DEFAULT_SNR_VALUES)

FIT_LABELS = {
    "cpd_als": "1 als",
    "hybrid": "2 struct",
    "cpd_als_extrap": "3 extrap",
    "sync_cpd": "sync",
}
COUP_LABELS = {
    "soft_probe": "a soft",
    "stacked_nnls": "b nnls",
    "stacked_pinv": "c pinv",
    "stacked_mirror": "d mirror",
    "manifold_pg": "e manifold",
    "combined_form2": "f form2",
    "probe_consensus": "g consensus*",
    "perm_joint": "h perm_joint",
    "soft_perm": "soft_perm",
    "struct_T": "struct_T",
    "em_bridge": "em_bridge",
}

FIT_ORDER = ["cpd_als", "hybrid", "cpd_als_extrap", "sync_cpd"]
COUP_ORDER = list(COUPLING_BLOCK_ORDER) + list(COUPLING_BLOCK_EXPERIMENTAL)

_NOISE_ROW = re.compile(
    r"^(?P<cfg>[a-z0-9_+\-]+)\s+"
    r"(?P<ratio>[0-9.]+)\s+"
    r"(?P<err>[0-9.]+)\s+"
    r"(?P<time>[0-9.]+)s\s+"
    r"(?P<sync>\s*—|[0-9.]+)",
    re.M,
)

# Log-row label → style / legend method key (taxonomy id or sync+coupling).
_CFG_TO_METHOD: Dict[str, str] = {
    "cpd_als+stacked_nnls": "1b",
    "cpd_als+stacked_nnls+w": "1b",
    "cpd_als+perm_joint": "1h",
    "cpd_als+perm_joint+w": "1h",
    "cpd_als+probe_consensus": "1g",
    "sync_cpd+stacked_nnls": "sync_cpd+stacked_nnls",
    "sync_cpd+stacked_nnls+w": "sync_cpd+stacked_nnls",
    "sync_cpd+perm_joint": "sync_cpd+perm_joint",
    "sync_cpd+perm_joint+w": "sync_cpd+perm_joint",
    "sync_cpd+probe_consensus": "sync_cpd+probe_consensus",
}


def plot_weights_delta(json_path: Path, out_path: Path) -> None:
    blob = json.loads(json_path.read_text(encoding="utf-8"))
    results = blob["results"]
    fits = [f for f in FIT_ORDER if any(r["fit"] == f for r in results.values())]
    coups = [c for c in COUP_ORDER if any(r["coupling"] == c for r in results.values())]

    delta = np.full((len(coups), len(fits)), np.nan)
    annot = np.empty_like(delta, dtype=object)
    for i, c in enumerate(coups):
        for j, f in enumerate(fits):
            key = f"{f}+{c}"
            if key not in results:
                annot[i, j] = ""
                continue
            cell = results[key]
            d = float(cell["delta_err"])
            off = float(cell["off"]["mean_err"])
            on = float(cell["on"]["mean_err"])
            delta[i, j] = d
            annot[i, j] = f"{d:+.3f}\n{off:.3f}→{on:.3f}"

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    vmax = float(np.nanmax(np.abs(delta)))
    vmax = max(vmax, 0.05)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    sns.heatmap(
        delta,
        ax=ax,
        annot=annot,
        fmt="",
        cmap="RdBu_r",
        norm=norm,
        linewidths=0.4,
        linecolor="0.85",
        cbar_kws={"label": "Δ C_total (weights on − off)"},
        xticklabels=[FIT_LABELS.get(f, f) for f in fits],
        yticklabels=[COUP_LABELS.get(c, c) for c in coups],
    )
    ax.set_title(
        "Channel weights effect (mild)\n"
        "blue = weights help · red = weights hurt · *g ignores weights"
    )
    ax.set_xlabel("Fit")
    ax.set_ylabel("Coupling")
    meta = blob.get("meta", {})
    fig.text(
        0.01, 0.01,
        f"K={meta.get('K')} D={meta.get('D')} N={meta.get('N')} "
        f"m={meta.get('m')} spread={meta.get('emission_spread')} "
        f"runs={meta.get('runs')} · cell = Δ / off→on",
        fontsize=8, color="0.35",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Wrote {out_path}")


def parse_noise_log(log_path: Path) -> Dict[str, Dict[float, float]]:
    """cfg -> {snr: mean_err}.  Log stores var_ratio = σ_n²/σ_sig² = 1/SNR."""
    text = log_path.read_text(encoding="utf-8", errors="ignore").replace("\r", "\n")
    out: Dict[str, Dict[float, float]] = {}
    for m in _NOISE_ROW.finditer(text):
        cfg = m["cfg"]
        ratio = float(m["ratio"])
        snr = float("inf") if ratio <= 0.0 else 1.0 / ratio
        out.setdefault(cfg, {})[snr] = float(m["err"])
    return out


def _snr_plot_x(snr: float, *, inf_sentinel: float) -> float:
    return inf_sentinel if not np.isfinite(snr) else float(snr)


def _snr_tick_label(snr: float) -> str:
    if not np.isfinite(snr):
        return r"$\infty$"
    if abs(snr - round(snr)) < 1e-9 and snr >= 1:
        return f"{int(round(snr))}"
    return f"{snr:g}"


def plot_noise_partial(log_path: Path, out_path: Path, json_out: Path) -> None:
    data = parse_noise_log(log_path)
    if not data:
        print(f"No noise rows parsed from {log_path}")
        return

    # Prefer unweighted first; +w as faint overlay of the same style key.
    series = [
        "cpd_als+stacked_nnls",
        "sync_cpd+stacked_nnls",
        "cpd_als+perm_joint",
        "sync_cpd+perm_joint",
        "cpd_als+probe_consensus",
        "sync_cpd+probe_consensus",
        "cpd_als+stacked_nnls+w",
        "sync_cpd+stacked_nnls+w",
        "cpd_als+perm_joint+w",
        "sync_cpd+perm_joint+w",
    ]
    series = [s for s in series if s in data]

    finite_snrs = sorted(
        {s for cfg in data.values() for s in cfg if np.isfinite(s)},
        reverse=True,
    )
    has_inf = any(
        (not np.isfinite(s)) for cfg in data.values() for s in cfg
    )
    # Sentinel just above the largest finite SNR so ∞ sits at the left
    # after invert_xaxis (high SNR → low SNR).
    max_finite = max(finite_snrs) if finite_snrs else 100.0
    inf_sentinel = max(max_finite * 2.0, 200.0)

    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    for idx, cfg in enumerate(series):
        method_key = _CFG_TO_METHOD.get(cfg, cfg)
        weighted = cfg.endswith("+w")
        props = method_marker_props(method_key, idx)
        ls = method_linestyle(method_key, idx)
        label = method_legend(method_key)
        if weighted:
            label = label + r" $+w$"

        snrs = sorted(data[cfg].keys(), key=lambda s: (-np.inf if not np.isfinite(s) else -s))
        xs = [_snr_plot_x(s, inf_sentinel=inf_sentinel) for s in snrs]
        ys = [data[cfg][s] for s in snrs]
        alpha = 0.45 if weighted else 1.0
        lw = 1.2 if weighted else 1.9
        ax.plot(
            xs, ys,
            label=label,
            ls=ls,
            lw=lw,
            alpha=alpha,
            ms=7.0 if not weighted else 5.0,
            **{k: props[k] for k in (
                "color", "marker", "fillstyle",
                "markerfacecolor", "markeredgecolor", "markeredgewidth",
            )},
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()  # ∞ / high SNR on the left → 0.1 on the right
    ax.set_xlabel(r"SNR $=\sigma_{\mathrm{sig}}^2/\sigma_n^2$")
    ax.set_ylabel(r"$C_{\mathrm{total}}$ (vs clean $O$)")
    ax.set_title(
        "Noise panel (partial)\n"
        r"power SNR; solid taxonomy styles · $+w$ = channel weights (faint)"
    )
    ax.grid(True, which="both", alpha=0.3)

    tick_snrs: List[float] = []
    if has_inf:
        tick_snrs.append(float("inf"))
    tick_snrs.extend(finite_snrs)
    # Also mark the standard grid edges for context even if missing data
    for s in STANDARD_SNR_VALUES:
        if s not in tick_snrs and (
            not finite_snrs or min(finite_snrs) <= s <= max(finite_snrs) * 1.01
        ):
            pass  # don't add empty ticks for missing points
    tick_x = [_snr_plot_x(s, inf_sentinel=inf_sentinel) for s in tick_snrs]
    ax.set_xticks(tick_x)
    ax.set_xticklabels([_snr_tick_label(s) for s in tick_snrs])

    ax.legend(framealpha=0.9, fontsize=8, ncol=2, loc="upper left")
    fig.text(
        0.01, 0.01,
        "Partial aborted run (old var-ratio grid → converted to SNR). "
        f"Standard grid: ∞, {', '.join(_snr_tick_label(s) for s in STANDARD_SNR_VALUES)}. "
        "Data only cover ∞ and SNR ≲ 1.4.",
        fontsize=7.5, color="0.35",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Wrote {out_path}")

    # Serialize with SNR keys (JSON-friendly)
    ser = {
        cfg: {
            ("inf" if not np.isfinite(s) else str(s)): err
            for s, err in pts.items()
        }
        for cfg, pts in data.items()
    }
    payload = {
        "meta": {
            "partial": True,
            "axis": "SNR = σ_sig²/σ_n²",
            "standard_snr_values": ["inf", *list(STANDARD_SNR_VALUES)],
            "source_log": str(log_path),
            "note": "Converted from aborted var_ratio run; mean C_total only.",
        },
        "results": ser,
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {json_out}")


def main() -> None:
    configure_matplotlib()
    data_dir = Path(default_data_dir("analysis"))
    plot_dir = Path(default_plot_dir("analysis"))
    plot_weights_delta(
        data_dir / "channel_weights_panel.json",
        plot_dir / "channel_weights_delta.png",
    )
    plot_noise_partial(
        data_dir / "noise_sync_panel_run.log",
        plot_dir / "noise_sync_panel_partial.png",
        data_dir / "noise_sync_panel_partial.json",
    )


if __name__ == "__main__":
    main()
