"""
Shared helpers for thesis notebooks under ``tests/``.

Import from any notebook **after** putting the repo on ``sys.path``.
Notebooks often start with cwd under ``tests/analysis`` etc., so the
first cell must locate the repo *before* ``from tests...``::

    from pathlib import Path
    import runpy
    for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        _boot = _p / "tests" / "_bootstrap.py"
        if _boot.is_file():
            runpy.run_path(str(_boot))
            break
    else:
        raise RuntimeError("Thesis repo root not found from notebook cwd")

    from tests.notebooks.nb_util import bootstrap, OUTPUT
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
    return Path(__file__).resolve().parents[2]


REPO_ROOT = _repo_root_from_this_file()
TESTS = REPO_ROOT / "tests"
OUTPUT = TESTS / "output"
OUTPUT_DEMOS = OUTPUT / "demos"
OUTPUT_SWEEPS = OUTPUT / "sweeps"
OUTPUT_ANALYSIS = OUTPUT / "analysis"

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
    """Return existing ``sweep_*.json`` files under ``OUTPUT_SWEEPS``."""
    if not OUTPUT_SWEEPS.is_dir():
        return []
    if known_only:
        return [OUTPUT_SWEEPS / n for n in KNOWN_SWEEP_JSON if (OUTPUT_SWEEPS / n).is_file()]
    return sorted(OUTPUT_SWEEPS.glob("sweep_*.json"))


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
    style: str = "errorbar",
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
        style=plot_meta.get("style") or style,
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
) -> None:
    """Display saved PNG/PDF figures inline (legacy / demos without JSON)."""
    from IPython.display import Image, PDF, display, Markdown

    path_list = [Path(p) for p in paths]
    for i, path in enumerate(path_list):
        title = titles[i] if titles and i < len(titles) else path.name
        display(Markdown(f"### `{title}`"))
        if not path.is_file():
            display(Markdown(
                f"*Missing:* `{path}` — run the corresponding script/notebook first.*"
            ))
            continue
        rel = path if path.is_absolute() else (REPO_ROOT / path)
        try:
            label = str(rel.relative_to(REPO_ROOT))
        except ValueError:
            label = str(rel)
        display(Markdown(f"*{label}*"))
        suffix = rel.suffix.lower()
        if suffix == ".pdf":
            display(PDF(str(rel)))
        else:
            display(Image(filename=str(rel), width=int(max_width * 80)))


def list_output_figures(*subdirs: str) -> List[Path]:
    """Collect ``*.png`` / ``*.pdf`` under ``tests/output/<subdir>``."""
    roots = [OUTPUT / s for s in (subdirs or ("demos", "sweeps", "analysis"))]
    files: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        files.extend(sorted(root.glob("*.png")))
        files.extend(sorted(root.glob("*.pdf")))
    return files
