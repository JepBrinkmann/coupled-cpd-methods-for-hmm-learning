"""
Ensure the repository root is on ``sys.path``.

Required when a script under ``tests/`` is run directly, e.g.::

    python tests/demos/test_pipeline.py

Module invocations from the repo root (``python -m tests.sweeps.…``) already
work because the current directory is on ``sys.path``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def ensure_project_root() -> Path:
    root = str(_PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return _PROJECT_ROOT
