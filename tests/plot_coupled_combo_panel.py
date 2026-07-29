"""Build fit×coupling error/time tables and heatmaps from combo benchmark txt."""

from __future__ import annotations

import argparse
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

runpy.run_path(os.path.join(os.path.dirname(__file__), "_bootstrap.py"))

from hmm_lib.solvers.coupled.registry import (
    COUPLING_BLOCK_ORDER,
    FIT_BLOCK_EXPERIMENTAL,
    FIT_BLOCK_ORDER,
)

FIT_LABELS = {
    "cpd_als": "1 cpd_als",
    "cpd_als_delay": "2 cpd_als_delay",
    "bcd": "3 bcd",
    "hybrid": "4 hybrid",
    "joint": "5 joint",
    "cpd_als_extrap": "extrap",
    "cpd_cyclic": "cyclic",
    "form2_mm": "form2_mm",
}
COUP_LABELS = {
    "soft_probe": "a soft_probe",
    "stacked_nnls": "b stacked_nnls",
    "stacked_pinv": "c stacked_pinv",
    "stacked_mirror": "d stacked_mirror",
    "manifold_pg": "e manifold_pg",
    "combined_form2": "f combined_form2",
}

FIT_DISPLAY_ORDER = FIT_BLOCK_ORDER + FIT_BLOCK_EXPERIMENTAL

_ROW_RE = re.compile(
    r"^(?P<fit>\w+)\+(?P<coup>\w+)\s+"
    r"(?P<em>[0-9.]+)\s*±\s*(?P<es>[0-9.]+)\s+"
    r"(?P<tm>[0-9.]+)\s*±\s*(?P<ts>[0-9.]+)",
    re.M,
)


def parse_summary(paths: List[Path]) -> Dict[Tuple[str, str], Tuple[float, float, float, float]]:
    data: Dict[Tuple[str, str], Tuple[float, float, float, float]] = {}
    for path in paths:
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
) -> None:
    fit_labels = [FIT_LABELS.get(f, f) for f in fits]
    coup_labels = [COUP_LABELS.get(c, c) for c in couplings]

    annot_err = np.array(
        [[f"{v:.3f}" if np.isfinite(v) else "" for v in row] for row in err]
    )
    annot_tim = np.array(
        [[f"{v:.2f}" if np.isfinite(v) else "" for v in row] for row in tim]
    )

    fig, axes = plt.subplots(1, 2, figsize=(max(12.5, 1.4 * len(fits) + 4), 5.0), constrained_layout=True)

    err_min = float(np.nanmin(err))
    sns.heatmap(
        err,
        ax=axes[0],
        annot=annot_err,
        fmt="",
        xticklabels=fit_labels,
        yticklabels=coup_labels,
        cmap="YlOrRd",
        norm=LogNorm(vmin=max(err_min, 1e-3), vmax=float(np.nanmax(err))),
        cbar_kws={"label": r"$C_{\mathrm{total}}$ (log)"},
        linewidths=0.4,
        linecolor="white",
    )
    axes[0].set_title(r"Error $C_{\mathrm{total}}$ (mean over seeds)")
    axes[0].set_xlabel("fit block")
    axes[0].set_ylabel("coupling block")
    axes[0].tick_params(axis="x", rotation=25)

    sns.heatmap(
        tim,
        ax=axes[1],
        annot=annot_tim,
        fmt="",
        xticklabels=fit_labels,
        yticklabels=coup_labels,
        cmap="Blues",
        cbar_kws={"label": "time [s]"},
        linewidths=0.4,
        linecolor="white",
    )
    axes[1].set_title("Wall time (mean over seeds)")
    axes[1].set_xlabel("fit block")
    axes[1].set_ylabel("coupling block")
    axes[1].tick_params(axis="x", rotation=25)

    fig.suptitle(meta, fontsize=11)
    fig.savefig(out_dir / "coupled_combo_mild_heatmaps.png", dpi=160)
    plt.close(fig)

    for name, mat, annot, cmap, cbar, title, norm in [
        (
            "error",
            err,
            annot_err,
            "YlOrRd",
            r"$C_{\mathrm{total}}$ (log)",
            r"Error $C_{\mathrm{total}}$",
            LogNorm(vmin=max(err_min, 1e-3), vmax=float(np.nanmax(err))),
        ),
        ("time", tim, annot_tim, "Blues", "time [s]", "Wall time [s]", None),
    ]:
        fig2, ax = plt.subplots(
            figsize=(max(7.5, 1.2 * len(fits) + 3), 4.8), constrained_layout=True,
        )
        kw = dict(
            ax=ax,
            annot=annot,
            fmt="",
            xticklabels=fit_labels,
            yticklabels=coup_labels,
            cmap=cmap,
            cbar_kws={"label": cbar},
            linewidths=0.4,
            linecolor="white",
        )
        if norm is not None:
            kw["norm"] = norm
        sns.heatmap(mat, **kw)
        ax.set_title(title + " — mild combo panel")
        ax.set_xlabel("fit block")
        ax.set_ylabel("coupling block")
        ax.tick_params(axis="x", rotation=25)
        fig2.savefig(out_dir / f"coupled_combo_mild_{name}_heatmap.png", dpi=160)
        plt.close(fig2)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "inputs",
        nargs="*",
        default=["tests/output/analysis/coupled_combo_mild.txt"],
        help="One or more benchmark summary txt files to merge.",
    )
    p.add_argument(
        "--output-dir",
        default="tests/output/analysis",
        help="Directory for tables and heatmaps.",
    )
    args = p.parse_args()

    paths = [Path(x) for x in args.inputs]
    data = parse_summary(paths)

    fits = [f for f in FIT_DISPLAY_ORDER if any((f, c) in data for c in COUPLING_BLOCK_ORDER)]
    couplings = [
        c for c in COUPLING_BLOCK_ORDER
        if any((f, c) in data for f in FIT_DISPLAY_ORDER)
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
    meta_line = paths[0].read_text(encoding="utf-8").splitlines()[0] if paths else ""
    tables = out_dir / "coupled_combo_mild_tables.txt"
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
    )
    print(f"Wrote heatmaps under {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
