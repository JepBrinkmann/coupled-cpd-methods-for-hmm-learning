"""Add repository root to ``sys.path`` (scripts + notebooks).

Scripts::

    runpy.run_path(.../tests/_bootstrap.py)

Notebooks (cwd is often ``tests/analysis`` etc.) should call
``ensure_repo_root()`` *before* ``from tests...``::

    from pathlib import Path
    import sys
    for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        _boot = _p / "tests" / "_bootstrap.py"
        if _boot.is_file():
            import runpy
            runpy.run_path(str(_boot))
            break
"""

from __future__ import annotations

import sys
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """
    Walk upward from ``start`` (default: this file's repo root, else cwd)
    until both ``hmm_lib/`` and ``tests/`` exist.
    """
    if start is None:
        # Prefer the location of this file when loaded normally / via runpy.
        here = Path(__file__).resolve()
        if here.parent.name == "tests" and (here.parent.parent / "hmm_lib").is_dir():
            return here.parent.parent
        start = Path.cwd()
    start = start.resolve()
    for p in [start, *start.parents]:
        if (p / "hmm_lib").is_dir() and (p / "tests").is_dir():
            return p
    raise FileNotFoundError(
        "Could not find Thesis repo root (expected hmm_lib/ and tests/). "
        f"Searched from {start}. Set PYTHONPATH to the repo root, or "
        "`pip install -e .` from the repo."
    )


def ensure_repo_root(start: Path | None = None) -> Path:
    """Insert repo root at the front of ``sys.path`` and return it."""
    root = find_repo_root(start)
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    return root


# Side effect when this file is executed via runpy / imported as a path:
ensure_repo_root()
