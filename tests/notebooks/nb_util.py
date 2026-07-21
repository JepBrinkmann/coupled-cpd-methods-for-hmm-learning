"""
Shared helpers for thesis notebooks under ``tests/``.

Import from any notebook after bootstrapping the repo root::

    from tests.notebooks.nb_util import bootstrap, OUTPUT
    bootstrap()
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS = REPO_ROOT / "tests"
OUTPUT = TESTS / "output"
OUTPUT_DEMOS = OUTPUT / "demos"
OUTPUT_SWEEPS = OUTPUT / "sweeps"
OUTPUT_ANALYSIS = OUTPUT / "analysis"


def bootstrap() -> Path:
    """Ensure repo root is on ``sys.path`` and set a non-interactive-friendly MPL style."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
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


def show_images(
    paths: Iterable[Path | str],
    *,
    titles: Optional[List[str]] = None,
    max_width: float = 12.0,
) -> None:
    """Display saved PNG/PDF figures inline (summary notebooks)."""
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
