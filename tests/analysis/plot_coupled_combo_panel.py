"""Build fit×coupling error/time tables and heatmaps from combo benchmark txt/json.

Default panel shows competitive taxonomy fits/couplings **plus** demoted
experimental blocks (unnumbered labels). Pass ``--competitive-only`` to
hide experimental columns/rows.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LogNorm

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib.solvers.coupled.registry import (
    COUPLING_BLOCK_EXPERIMENTAL,
    COUPLING_BLOCK_ORDER,
    FIT_BLOCK_EXPERIMENTAL,
    FIT_BLOCK_ORDER,
)

FIT_LABELS = {
    "cpd_als": "1 als",
    "hybrid": "2 struct",
    "cpd_als_extrap": "3 extrap",
    "sync_cpd": "4 sync",
    "cpd_als_delay": "delayed (exp)",
    "bcd": "bcd (exp)",
    "joint": "joint (exp)",
    "moment_em": "moment_em (exp)",
    "cpd_cyclic": "cyclic (exp)",
    "form2_mm": "form2_mm (exp)",
}
COUP_LABELS = {
    "soft_probe": "a soft",
    "stacked_nnls": "b nnls",
    "stacked_pinv": "c pinv",
    "stacked_mirror": "d mirror",
    "manifold_pg": "e manifold",
    "combined_form2": "f form2",
    "probe_consensus": "g consensus",
    "perm_joint": "h perm_joint",
    "soft_perm": "soft_perm (exp)",
    "struct_T": "struct_T (exp)",
    "em_bridge": "em_bridge (exp)",
}

_ROW_RE = re.compile(
    r"^(?P<fit>\w+)\+(?P<coup>\w+)\s+"
    r"(?P<em>[0-9.]+)\s*±\s*(?P<es>[0-9.]+)\s+"
    r"(?P<tm>[0-9.]+)\s*±\s*(?P<ts>[0-9.]+)",
    re.M,
)


def parse_summary(paths: List[Path]) -> Dict[Tuple[str, str], Tuple[float, float, float, float]]:
    data: Dict[Tuple[str, str], Tuple[float, float, float, float]] = {}
    for path in paths:
        if path.suffix.lower() == ".json":
            blob = json.loads(path.read_text(encoding="utf-8"))
            for name, cell in blob.get("results", {}).items():
                if "+" not in name:
                    continue
                fit, coup = name.split("+", 1)
                errs = cell.get("err") or []
                times = cell.get("time") or []
                if not errs:
                    continue
                data[(fit, coup)] = (
                    float(np.mean(errs)),
                    float(np.std(errs)),
                    float(np.mean(times)),
                    float(np.std(times)),
                )
            continue
        for m in _ROW_RE.finditer(path.read_text(encoding="utf-8")):
            data[(m["fit"], m["coup"])] = (
                float(m["em"]),
                float(m["es"]),
                float(m["tm"]),
                float(m["ts"]),
            )
    return data


def build_matrices(
    data: Dict[Tuple[str, str], Tuple[float, float, float, float]],
    fits: List[str],
    couplings: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    err = np.full((len(couplings), len(fits)), np.nan)
    err_std = np.full_like(err, np.nan)
    tim = np.full_like(err, np.nan)
    tim_std = np.full_like(err, np.nan)
    for i, c in enumerate(couplings):
        for j, f in enumerate(fits):
            if (f, c) in data:
                em, es, tm, ts = data[(f, c)]
                err[i, j] = em
                err_std[i, j] = es
                tim[i, j] = tm
                tim_std[i, j] = ts
    return err, err_std, tim, tim_std


def fmt_table(
    mat: np.ndarray,
    std: np.ndarray,
    fits: List[str],
    couplings: List[str],
    title: str,
) -> str:
    fit_labels = [FIT_LABELS.get(f, f) for f in fits]
    coup_labels = [COUP_LABELS.get(c, c) for c in couplings]
    col_w = 16
    lines = [title, ""]
    header = f"{'coupling \\ fit':22s}" + "".join(f"{lab:>{col_w}s}" for lab in fit_labels)
    lines.append(header)
    lines.append("-" * len(header))
    for i, clab in enumerate(coup_labels):
        row = f"{clab:22s}"
        for j in range(len(fits)):
            if np.isnan(mat[i, j]):
                cell = "—"
            else:
                cell = f"{mat[i, j]:.4f}±{std[i, j]:.3f}"
            row += f"{cell:>{col_w}s}"
        lines.append(row)
    lines.append("")
    return "\n".join(lines)


def plot_heatmaps(
    err: np.ndarray,
    tim: np.ndarray,
    fits: List[str],
    couplings: List[str],
    out_dir: Path,
    *,
    meta: str,
    prefix: str = "coupled_combo_mild",
) -> None:
    fit_labels = [FIT_LABELS.get(f, f) for f in fits]
    coup_labels = [COUP_LABELS.get(c, c) for c in couplings]
    n_rows = max(len(couplings), 1)
    n_cols = max(len(fits), 1)

    annot_err = np.array(
        [[f"{v:.3f}" if np.isfinite(v) else "" for v in row] for row in err]
    )
    annot_tim = np.array(
        [[f"{v:.2f}" if np.isfinite(v) else "" for v in row] for row in tim]
    )

    fig_h = max(7.0, 1.05 * n_rows + 2.8)
    fig_w = max(12.0, 1.6 * n_cols + 6.0)
    fig, axes = plt.subplots(
        1, 2, figsize=(fig_w, fig_h),
        constrained_layout=True,
    )
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.08, wspace=0.08, hspace=0.05)

    err_min = float(np.nanmin(err))
    err_max = float(np.nanmax(err))
    sns.heatmap(
        err,
        ax=axes[0],
        annot=annot_err,
        fmt="",
        xticklabels=fit_labels,
        yticklabels=coup_labels,
        cmap="YlOrRd",
        norm=LogNorm(vmin=max(err_min, 1e-3), vmax=max(err_max, 1e-2)),
        cbar_kws={"label": r"$C_{\mathrm{total}}$ (log)", "shrink": 0.85},
        linewidths=0.4,
        linecolor="white",
    )
    axes[0].set_title(r"Error $C_{\mathrm{total}}$ (mean over seeds)")
    axes[0].set_xlabel("fit block")
    axes[0].set_ylabel("")
    axes[0].tick_params(axis="x", rotation=25, labelsize=9)
    axes[0].tick_params(axis="y", rotation=0, labelsize=11, pad=6, length=0)
    for lab in axes[0].get_yticklabels():
        lab.set_rotation(0)
        lab.set_verticalalignment("center")
        lab.set_horizontalalignment("right")

    sns.heatmap(
        tim,
        ax=axes[1],
        annot=annot_tim,
        fmt="",
        xticklabels=fit_labels,
        yticklabels=False,
        cmap="Blues",
        cbar_kws={"label": "time [s]", "shrink": 0.85},
        linewidths=0.4,
        linecolor="white",
    )
    axes[1].set_title("Wall time (mean over seeds)")
    axes[1].set_xlabel("fit block")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=25, labelsize=9)

    fig.suptitle(meta, fontsize=11)
    out_path = out_dir / f"{prefix}_heatmaps.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "inputs",
        nargs="*",
        default=["tests/output/data/analysis/coupled_combo_mild.json"],
        help="Benchmark JSON and/or summary txt files to merge.",
    )
    p.add_argument(
        "--output-dir",
        default="tests/output/plots/analysis",
        help="Directory for tables and heatmaps.",
    )
    p.add_argument(
        "--prefix",
        default="coupled_combo_mild",
        help="Filename prefix for tables/heatmaps (default: coupled_combo_mild).",
    )
    p.add_argument(
        "--competitive-only",
        action="store_true",
        help="Omit demoted/experimental fit and coupling blocks.",
    )
    args = p.parse_args()

    paths = [Path(x) for x in args.inputs]
    if len(paths) == 1 and not paths[0].exists():
        alt = Path("tests/output/data/analysis/coupled_combo_mild.txt")
        if alt.exists():
            paths = [alt]
    data = parse_summary(paths)

    fit_order = list(FIT_BLOCK_ORDER) + list(FIT_BLOCK_EXPERIMENTAL)
    coup_order = list(COUPLING_BLOCK_ORDER) + list(COUPLING_BLOCK_EXPERIMENTAL)
    if args.competitive_only:
        fit_order = list(FIT_BLOCK_ORDER)
        coup_order = list(COUPLING_BLOCK_ORDER)

    fits = [f for f in fit_order if any((f, c) in data for c in coup_order)]
    couplings = [
        c for c in coup_order
        if any((f, c) in data for f in fit_order)
    ]
    err, err_std, tim, tim_std = build_matrices(data, fits, couplings)

    err_txt = fmt_table(
        err, err_std, fits, couplings,
        "C_total mean±std  (rows=coupling, cols=fit)",
    )
    time_txt = fmt_table(
        tim, tim_std, fits, couplings,
        "time [s] mean±std  (rows=coupling, cols=fit)",
    )
    print(err_txt)
    print(time_txt)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    meta_line = ""
    for path in paths:
        if path.suffix.lower() == ".json" and path.exists():
            meta = json.loads(path.read_text(encoding="utf-8")).get("meta", {})
            if meta:
                meta_line = (
                    f"K={meta.get('K')} D={meta.get('D')} N={meta.get('N')} "
                    f"m={meta.get('m')} eps={meta.get('epsilon')} "
                    f"spread={meta.get('emission_spread')} "
                    f"max_iter={meta.get('max_iter')} runs={meta.get('runs')} "
                    f"align_reference={meta.get('align_reference', 'prev_T')}"
                )
                break
        if path.suffix.lower() == ".txt" and path.exists():
            meta_line = path.read_text(encoding="utf-8").splitlines()[0]
            break
    tables = out_dir / f"{prefix}_tables.txt"
    tables.write_text(
        (meta_line + "\n\n" if meta_line else "") + err_txt + "\n" + time_txt,
        encoding="utf-8",
    )
    print(f"Wrote {tables}")

    plot_heatmaps(
        err,
        tim,
        fits,
        couplings,
        out_dir,
        meta=f"Coupled combo panel — {meta_line}" if meta_line else "Coupled combo panel",
        prefix=prefix,
    )
    print(f"Wrote heatmaps under {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
