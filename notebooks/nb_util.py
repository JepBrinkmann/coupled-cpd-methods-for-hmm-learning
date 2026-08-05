"""
Shared helpers for thesis notebooks under ``notebooks/``.

Import from any notebook **after** putting the repo on ``sys.path``.
Notebooks often start with cwd under ``tests/analysis`` etc., so the
first cell must locate the repo *before* ``from notebooks...``::

    from pathlib import Path
    import runpy
    for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        _boot = _p / "tests" / "_bootstrap.py"
        if _boot.is_file():
            runpy.run_path(str(_boot))
            break
    else:
        raise RuntimeError("Thesis repo root not found from notebook cwd")

    from notebooks.nb_util import bootstrap, OUTPUT
    bootstrap()

Alternatively: ``pip install -e .`` from the repo root (see pyproject.toml).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import matplotlib.pyplot as plt


def _repo_root_from_this_file() -> Path:
    return Path(__file__).resolve().parents[1]


REPO_ROOT = _repo_root_from_this_file()
TESTS = REPO_ROOT / "tests"
OUTPUT = TESTS / "output"
OUTPUT_DATA = OUTPUT / "data"
OUTPUT_PLOTS = OUTPUT / "plots"
OUTPUT_DEMOS = OUTPUT_PLOTS / "demos"
OUTPUT_SWEEPS = OUTPUT_PLOTS / "sweeps"
OUTPUT_SWEEPS_DATA = OUTPUT_DATA / "sweeps"
OUTPUT_ANALYSIS = OUTPUT_PLOTS / "analysis"
OUTPUT_ANALYSIS_DATA = OUTPUT_DATA / "analysis"

# Canonical sweep JSON basenames written by ``tests.sweeps.*`` CLIs.
KNOWN_SWEEP_JSON = (
    "sweep_noise.json",
    "sweep_emission_spread.json",
    "sweep_samples.json",
    "sweep_epsilon.json",
    "sweep_states.json",
    "sweep_emissions.json",
    "sweep_channels.json",
    "sweep_lambda_T.json",
    "sweep_spread_lambda.json",
    "sweep_spread_lambda_structured.json",
    "sweep_hard_variants.json",
)

PathLike = Union[str, Path]
RunSweepFn = Callable[[], Tuple[List[Any], Dict[str, Dict[str, Any]]]]


def bootstrap() -> Path:
    """Ensure repo root is on ``sys.path`` and set a notebook-friendly MPL style."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    # Also accept cwd-based discovery (e.g. if nb_util was imported via a hack).
    try:
        from tests._bootstrap import ensure_repo_root
        ensure_repo_root()
    except Exception:
        pass
    # Notebooks always plot inline; Agg is fine when no display.
    if not os.environ.get("DISPLAY") and "matplotlib.pyplot" not in sys.modules:
        import matplotlib
        matplotlib.use("Agg")
    plt.rcParams.update({
        "figure.figsize": (8, 4.5),
        "figure.dpi": 120,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })
    return REPO_ROOT


def list_sweep_jsons(*, known_only: bool = False) -> List[Path]:
    """Return existing ``sweep_*.json`` files under ``OUTPUT_SWEEPS_DATA``."""
    if not OUTPUT_SWEEPS_DATA.is_dir():
        return []
    if known_only:
        return [
            OUTPUT_SWEEPS_DATA / n
            for n in KNOWN_SWEEP_JSON
            if (OUTPUT_SWEEPS_DATA / n).is_file()
        ]
    return sorted(OUTPUT_SWEEPS_DATA.glob("sweep_*.json"))


def plot_sweep_json(
    path: PathLike,
    *,
    show: bool = True,
    table: bool = True,
    save: bool = False,
    style: Optional[str] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    log_x: Optional[bool] = None,
    log_y: Optional[bool] = None,
) -> Tuple[List[Any], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Load a sweep JSON checkpoint and plot it inline (no PNG dependency).

    Returns ``(sweep_values, summary, payload)``.
    """
    from IPython.display import Markdown, display

    from tests.common.sweep_common import (
        load_sweep_results,
        plot_sweep,
        print_sweep_table,
    )

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Sweep JSON not found: {path}")

    values, summary, payload = load_sweep_results(str(path))
    plot_meta = dict(payload.get("plot") or {})
    methods = tuple(payload.get("methods") or summary.keys())
    param = payload.get("param_name") or payload.get("sweep_name") or "x"

    try:
        rel = path.relative_to(REPO_ROOT)
    except ValueError:
        rel = path
    n_trials = payload.get("n_trials_completed")
    display(Markdown(
        f"### `{rel}`"
        + (f"  ·  {n_trials} trials completed" if n_trials is not None else "")
    ))

    if table:
        print_sweep_table(str(param), values, summary, methods=methods)

    xlabel_f = xlabel or plot_meta.get("xlabel") or str(param)
    title_f = title or plot_meta.get("title") or f"{payload.get('sweep_name', 'sweep')}"
    style_f = style or plot_meta.get("style") or "errorbar"
    log_x_f = bool(plot_meta.get("log_x", False)) if log_x is None else log_x
    log_y_f = bool(plot_meta.get("log_y", True)) if log_y is None else log_y
    save_path = None
    if save:
        save_path = plot_meta.get("save_path") or str(path.with_suffix(".png"))

    plot_sweep(
        values, summary,
        xlabel=xlabel_f,
        title=title_f,
        style=style_f,
        log_x=log_x_f,
        log_y=log_y_f,
        save_path=save_path,
        methods=methods,
        show=show,
    )
    return values, summary, payload


def load_or_run_sweep(
    json_path: PathLike,
    run_fn: RunSweepFn,
    *,
    force_rerun: bool = False,
) -> Tuple[List[Any], Dict[str, Dict[str, Any]], Optional[Dict[str, Any]], str]:
    """
    Prefer existing sweep JSON; otherwise call ``run_fn`` to produce results.

    ``run_fn`` should return ``(sweep_values, summary)`` and ideally write
    ``json_path`` via ``run_sweep(..., results_path=...)``.

    Returns ``(values, summary, payload_or_None, source)`` where ``source`` is
    ``"json"`` or ``"run"``.
    """
    from IPython.display import Markdown, display

    from tests.common.sweep_common import load_sweep_results

    json_path = Path(json_path)
    if json_path.is_file() and not force_rerun:
        values, summary, payload = load_sweep_results(str(json_path))
        try:
            rel = json_path.relative_to(REPO_ROOT)
        except ValueError:
            rel = json_path
        display(Markdown(
            f"*Loaded sweep data from* `{rel}` "
            f"(set `FORCE_RERUN = True` to refit)."
        ))
        return values, summary, payload, "json"

    if force_rerun and json_path.is_file():
        display(Markdown(f"*FORCE_RERUN:* ignoring existing `{json_path.name}`."))
    else:
        display(Markdown(
            f"*No sweep JSON at* `{json_path}` — running experiment "
            f"(this may take a while)."
        ))

    values, summary = run_fn()
    payload: Optional[Dict[str, Any]] = None
    if json_path.is_file():
        try:
            _, _, payload = load_sweep_results(str(json_path))
        except Exception:
            payload = None
    return values, summary, payload, "run"


def plot_loaded_or_run(
    values: List[Any],
    summary: Dict[str, Dict[str, Any]],
    payload: Optional[Dict[str, Any]],
    *,
    xlabel: str,
    title: str,
    log_x: bool = False,
    log_y: bool = True,
    style: Optional[str] = None,
    show: bool = True,
    table: bool = True,
    param_name: Optional[str] = None,
) -> None:
    """Plot after ``load_or_run_sweep``, preferring plot meta from JSON when present."""
    from tests.common.sweep_common import plot_sweep, print_sweep_table

    plot_meta = dict((payload or {}).get("plot") or {})
    methods = tuple((payload or {}).get("methods") or summary.keys())
    param = (
        param_name
        or (payload or {}).get("param_name")
        or (payload or {}).get("sweep_name")
        or "x"
    )
    if table:
        print_sweep_table(str(param), values, summary, methods=methods)

    plot_sweep(
        values, summary,
        xlabel=plot_meta.get("xlabel") or xlabel,
        title=plot_meta.get("title") or title,
        # Explicit style wins (e.g. notebooks force Tukey box plots).
        style=style or plot_meta.get("style") or "errorbar",
        log_x=bool(plot_meta["log_x"]) if "log_x" in plot_meta else log_x,
        log_y=bool(plot_meta["log_y"]) if "log_y" in plot_meta else log_y,
        methods=methods,
        show=show,
    )


def show_images(
    paths: Iterable[Path | str],
    *,
    titles: Optional[List[str]] = None,
    max_width: float = 12.0,
    cols: int = 1,
) -> None:
    """Display saved PNG/PDF figures inline (legacy / demos without JSON).

    ``cols`` lays PNGs out in a matplotlib grid (PDFs still show one-by-one).
    """
    from IPython.display import Image, display, Markdown
    import matplotlib.pyplot as plt
    import math

    path_list = [Path(p) for p in paths]
    cols = max(1, int(cols))

    # PDF / missing → fall back to sequential display for those entries.
    png_slots: List[Tuple[Path, str]] = []
    for i, path in enumerate(path_list):
        title = titles[i] if titles and i < len(titles) else path.name
        rel = path if path.is_absolute() else (REPO_ROOT / path)
        if not rel.is_file():
            display(Markdown(
                f"### `{title}`\n*Missing:* `{path}` — run the corresponding "
                f"script/notebook first.*"
            ))
            continue
        if rel.suffix.lower() == ".pdf":
            display(Markdown(f"### `{title}`"))
            try:
                label = str(rel.relative_to(REPO_ROOT))
            except ValueError:
                label = str(rel)
            display(Markdown(f"*{label}*"))
            try:
                from IPython.display import PDF  # type: ignore[attr-defined]
                display(PDF(str(rel)))
            except ImportError:
                display({"application/pdf": rel.read_bytes()}, raw=True)
            continue
        png_slots.append((rel, title))

    if not png_slots:
        return

    if cols == 1 or len(png_slots) == 1:
        for rel, title in png_slots:
            display(Markdown(f"### `{title}`"))
            try:
                label = str(rel.relative_to(REPO_ROOT))
            except ValueError:
                label = str(rel)
            display(Markdown(f"*{label}*"))
            display(Image(filename=str(rel), width=int(max_width * 80)))
        return

    n = len(png_slots)
    nrows = int(math.ceil(n / cols))
    fig_w = min(max_width, 4.5 * cols)
    fig_h = 3.6 * nrows
    fig, axes = plt.subplots(nrows, cols, figsize=(fig_w, fig_h))
    if nrows == 1 and cols == 1:
        axes_flat = [axes]
    else:
        axes_flat = list(axes.ravel()) if hasattr(axes, "ravel") else list(axes)
    for ax in axes_flat:
        ax.axis("off")
    for ax, (rel, title) in zip(axes_flat, png_slots):
        img = plt.imread(str(rel))
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    display(fig)
    plt.close(fig)


def list_output_figures(*subdirs: str) -> List[Path]:
    """Collect ``*.png`` / ``*.pdf`` under ``tests/output/plots/<subdir>``."""
    roots = [
        OUTPUT_PLOTS / s
        for s in (subdirs or ("demos", "sweeps", "analysis"))
    ]
    files: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        files.extend(sorted(root.glob("*.png")))
        files.extend(sorted(root.glob("*.pdf")))
        files.extend(sorted(root.rglob("*.png")))
        files.extend(sorted(root.rglob("*.pdf")))
    # de-dupe while preserving order
    seen = set()
    out: List[Path] = []
    for f in files:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def tukey_fences(vals: Iterable[float]) -> Tuple[float, float, float, float, float]:
    """Return ``(q1, med, q3, lo, hi)`` Tukey fences (1.5×IQR)."""
    import numpy as np

    a = np.asarray(list(vals), dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return float(q1), float(med), float(q3), float(lo), float(hi)


def summarize_trials(
    series: Dict[str, Iterable[float]],
    *,
    title: str = "Trial summary",
    higher_is_worse: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Print mean / median / IQR and flag Tukey outliers (bad runs).

    Prefer **median** (+ IQR) over mean when a few failed fits dominate.
    Returns a dict of per-method stats for downstream plotting.
    """
    import numpy as np

    out: Dict[str, Dict[str, Any]] = {}
    print(f"{title}")
    print(
        f"{'method':>18s} | {'n':>3s} {'mean':>8s} {'median':>8s} "
        f"{'IQR':>8s} {'nout':>4s}  outliers"
    )
    for name, raw in series.items():
        a = np.asarray(list(raw), dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            out[name] = {
                "n": 0, "mean": np.nan, "median": np.nan,
                "iqr": np.nan, "outliers": [],
            }
            print(f"{name:>18s} |   0      nan      nan      nan    0")
            continue
        q1, med, q3, lo, hi = tukey_fences(a)
        mask = (a < lo) | (a > hi)
        outliers = [float(x) for x in a[mask]]
        # For errors, "bad" usually means high outliers.
        if higher_is_worse:
            outliers = [float(x) for x in a[a > hi]]
        stats = {
            "n": int(a.size),
            "mean": float(np.mean(a)),
            "median": med,
            "q1": q1,
            "q3": q3,
            "iqr": float(q3 - q1),
            "lo": lo,
            "hi": hi,
            "outliers": outliers,
            "inliers": [float(x) for x in a[~mask]],
        }
        out[name] = stats
        outs = ", ".join(f"{x:.3g}" for x in outliers) if outliers else "—"
        print(
            f"{name:>18s} | {stats['n']:3d} {stats['mean']:8.4f} "
            f"{stats['median']:8.4f} {stats['iqr']:8.4f} "
            f"{len(outliers):4d}  {outs}"
        )
    return out


def plot_median_iqr_bars(
    stats: Dict[str, Dict[str, Any]],
    *,
    title: str,
    ylabel: str = "error",
    log_y: bool = True,
    show: bool = True,
) -> None:
    """Bar chart of medians with IQR whiskers (resistant to bad runs)."""
    import numpy as np

    names = list(stats.keys())
    med = np.array([stats[n]["median"] for n in names], dtype=float)
    q1 = np.array([stats[n].get("q1", np.nan) for n in names], dtype=float)
    q3 = np.array([stats[n].get("q3", np.nan) for n in names], dtype=float)
    yerr = np.vstack([np.maximum(med - q1, 0.0), np.maximum(q3 - med, 0.0)])

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(names), 1)))
    ax.bar(names, med, color=colors, yerr=yerr, capsize=4, ecolor="0.3")
    if log_y:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=25)
    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# JPT sampling-floor saturation (empirical fit from jpt_vs_samples)
# ---------------------------------------------------------------------------

# Clean continuous→bin protocol: K=4, ε=0.1, σ_sig=0.125, σ_n=0.
# See docs/theory/jpt.md § Empirical scaling vs alphabet size D.
JPT_FLOOR_C = 0.3


def jpt_rel_error(m: float, D: float, *, C: float = JPT_FLOOR_C) -> float:
    """Predicted relative Frobenius JPT floor: ε ≈ C · D^{3/2} / √m."""
    import math

    m = float(m)
    D = float(D)
    if m <= 0 or D <= 0:
        return float("inf")
    return float(C * (D ** 1.5) / math.sqrt(m))


def jpt_m_star(D: float, tau: float, *, C: float = JPT_FLOOR_C) -> float:
    """Samples needed for ε_JPT ≤ τ: m★ ≈ (C · D^{3/2} / τ)²."""
    tau = float(tau)
    D = float(D)
    if tau <= 0 or D <= 0:
        return float("inf")
    return float((C * (D ** 1.5) / tau) ** 2)


def jpt_saturation_explorer(*, C: float = JPT_FLOOR_C):
    """
    Linked sliders for (m, D, τ, ε).

    ``ε`` and ``τ`` are the **same** relative Frobenius JPT error:
    - ``ε(m,D)`` is the predicted floor at the current sample size / alphabet;
    - ``τ`` is the saturation threshold you choose.

    Moving ``m`` or ``D`` updates ``ε``.  Moving ``ε`` back-solves ``m``.
    ``τ`` is compared against ``ε`` (and drives the ``m = m★(τ)`` button).

    Updates run on slider **release** (not every drag tick) and write into a
    fixed HTML panel — no ``clear_output``, so the UI does not flicker.
    """
    import ipywidgets as w
    import numpy as np

    style = {"description_width": "84px"}
    layout = w.Layout(width="92%")

    m = w.FloatLogSlider(
        value=1e6, base=10, min=2, max=12, step=0.05,
        description="m", readout_format=".2e",
        style=style, layout=layout, continuous_update=False,
    )
    D = w.IntSlider(
        value=150, min=5, max=250, step=1, description="D",
        style=style, layout=layout, continuous_update=False,
    )
    tau = w.FloatLogSlider(
        value=0.1, base=10, min=-2.5, max=0.0, step=0.05,
        description="τ (target)", readout_format=".3g",
        style=style, layout=layout, continuous_update=False,
    )
    eps = w.FloatLogSlider(
        value=jpt_rel_error(1e6, 150, C=C), base=10, min=-3, max=1, step=0.05,
        description="ε (error)", readout_format=".3g",
        style=style, layout=layout, continuous_update=False,
    )
    apply_btn = w.Button(
        description="Set m ← m★(D, τ)",
        tooltip="Choose sample size so the predicted floor equals the target τ",
        button_style="primary",
    )

    help_html = w.HTML(
        value=(
            f"<p><b>JPT saturation explorer</b> "
            f"(empirical <code>C={C:g}</code>; <code>docs/theory/jpt.md</code>)</p>"
            "<p><b>Same quantity, two roles.</b> "
            "ε = ‖P̂−P‖<sub>F</sub>/‖P‖<sub>F</sub> is the predicted floor; "
            "τ is the threshold you call “saturated.” "
            "Drag a slider and <i>release</i> to update.</p>"
            f"<p style='font-family:serif'>"
            f"ε(m,D) ≈ {C:g} · D<sup>3/2</sup> / √m &nbsp;&nbsp;·&nbsp;&nbsp; "
            f"m★(D;τ) ≈ ({C:g} · D<sup>3/2</sup> / τ)²"
            f"</p>"
        )
    )
    status = w.HTML(value="")

    def _clip_log(slider: w.FloatLogSlider, value: float) -> float:
        lo, hi = 10 ** float(slider.min), 10 ** float(slider.max)
        return float(np.clip(value, lo, hi))

    def _rel_close(a: float, b: float, tol: float = 1e-3) -> bool:
        scale = max(abs(a), abs(b), 1e-30)
        return abs(a - b) / scale < tol

    def _set_quietly(slider: w.ValueWidget, value: float, callback) -> None:
        """Assign without re-entering the observer that owns this slider."""
        slider.unobserve(callback, names="value")
        try:
            slider.value = value
        finally:
            slider.observe(callback, names="value")

    def _paint() -> None:
        e = jpt_rel_error(m.value, D.value, C=C)
        mstar = jpt_m_star(D.value, tau.value, C=C)
        e_1e6 = jpt_rel_error(1e6, D.value, C=C)
        sat = e <= float(tau.value) + 1e-15
        sat_color = "#1a7f37" if sat else "#cf222e"
        status.value = (
            "<table style='border-collapse:collapse;font-family:monospace;font-size:13px'>"
            f"<tr><td style='padding:2px 12px 2px 0'>D</td>"
            f"<td align='right'>{int(D.value)}</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0'>m</td>"
            f"<td align='right'>{m.value:.3e}</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0'>ε(m,D)</td>"
            f"<td align='right'><b>{e:.4g}</b></td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0'>τ (target)</td>"
            f"<td align='right'>{float(tau.value):.4g}</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0'>m★(D;τ)</td>"
            f"<td align='right'>{mstar:.3e}</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0'>m / m★</td>"
            f"<td align='right'>{m.value / mstar:.3g}×</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0'>saturated (ε≤τ)?</td>"
            f"<td align='right' style='color:{sat_color};font-weight:700'>"
            f"{'yes' if sat else 'no'}</td></tr>"
            "</table>"
            f"<p style='color:#57606a;font-size:12px;margin:8px 0 0'>"
            f"At fixed m=10<sup>6</sup>, D={int(D.value)} already has "
            f"ε≈{e_1e6:.3g}."
            f"</p>"
        )

    def _on_mD(_=None) -> None:
        e = _clip_log(eps, jpt_rel_error(m.value, D.value, C=C))
        if not _rel_close(float(eps.value), e):
            _set_quietly(eps, e, _on_eps)
        _paint()

    def _on_eps(_=None) -> None:
        e = max(float(eps.value), 1e-12)
        m_new = _clip_log(m, (C * (float(D.value) ** 1.5) / e) ** 2)
        if not _rel_close(float(m.value), m_new):
            _set_quietly(m, m_new, _on_mD)
        _paint()

    def _on_tau(_=None) -> None:
        _paint()

    def _apply_mstar(_=None) -> None:
        m_new = _clip_log(m, jpt_m_star(D.value, tau.value, C=C))
        _set_quietly(m, m_new, _on_mD)
        e = _clip_log(eps, jpt_rel_error(m.value, D.value, C=C))
        _set_quietly(eps, e, _on_eps)
        _paint()

    m.observe(_on_mD, names="value")
    D.observe(_on_mD, names="value")
    eps.observe(_on_eps, names="value")
    tau.observe(_on_tau, names="value")
    apply_btn.on_click(_apply_mstar)

    _paint()
    from IPython.display import display
    box = w.VBox([help_html, m, D, tau, eps, apply_btn, status])
    display(box)
    return {"m": m, "D": D, "tau": tau, "eps": eps, "C": C, "widget": box}

