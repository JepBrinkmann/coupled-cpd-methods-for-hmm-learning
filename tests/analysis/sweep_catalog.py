"""
tests.analysis.sweep_catalog
----------------------------
Helpers to discover and load sweep JSON checkpoints + per-trial fit NPZs.
Used by the Streamlit explorer (and future notebooks / CLIs).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from glob import glob
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tests.common.sweep_common import (
    default_output_dir,
    fits_dir_for_results_json,
    load_sweep_results,
    load_trial_fit_artifact,
    trial_fit_npz_path,
)


@dataclass
class SweepRun:
    """One completed (or in-progress) sweep on disk."""

    path: str
    name: str
    param_name: str
    sweep_values: List[Any]
    methods: Tuple[str, ...]
    meta: Dict[str, Any]
    plot: Dict[str, Any]
    fits_dir: str
    n_trials_completed: int
    summary: Dict[str, Dict[str, np.ndarray]]

    @property
    def m(self) -> Optional[int]:
        cfg = self.meta.get("base_config") or self.meta
        v = cfg.get("m")
        return int(v) if v is not None else None

    @property
    def n_trials_requested(self) -> Optional[int]:
        v = self.meta.get("n_trials")
        return int(v) if v is not None else None


def list_sweep_jsons(directory: Optional[str] = None) -> List[str]:
    """Sorted list of ``sweep_*.json`` paths under the sweeps output dir."""
    root = directory or default_output_dir("sweeps")
    paths = sorted(glob(os.path.join(root, "sweep_*.json")))
    return [p for p in paths if os.path.isfile(p)]


def load_sweep_run(path: str) -> SweepRun:
    values, summary, payload = load_sweep_results(path)
    fits_dir = payload.get("fits_dir") or fits_dir_for_results_json(path)
    return SweepRun(
        path=path,
        name=str(payload.get("sweep_name") or os.path.basename(path)),
        param_name=str(payload.get("param_name") or "x"),
        sweep_values=list(values),
        methods=tuple(payload.get("methods") or summary.keys()),
        meta=dict(payload.get("meta") or {}),
        plot=dict(payload.get("plot") or {}),
        fits_dir=fits_dir,
        n_trials_completed=int(payload.get("n_trials_completed") or 0),
        summary=summary,
    )


def list_fit_artifacts(
    run: SweepRun,
    *,
    value_idx: Optional[int] = None,
    trial_idx: Optional[int] = None,
    method: Optional[str] = None,
) -> List[str]:
    """Paths of NPZs under ``run.fits_dir``, optionally filtered."""
    if not os.path.isdir(run.fits_dir):
        return []
    paths = sorted(glob(os.path.join(run.fits_dir, "*.npz")))
    out: List[str] = []
    for p in paths:
        base = os.path.basename(p)
        # v000_t00_Method.npz
        if not base.startswith("v") or "_t" not in base:
            continue
        try:
            vpart, rest = base.split("_t", 1)
            vi = int(vpart[1:])
            tpart, meth = rest.split("_", 1)
            ti = int(tpart)
            meth = meth[: -len(".npz")]
        except (ValueError, IndexError):
            continue
        if value_idx is not None and vi != value_idx:
            continue
        if trial_idx is not None and ti != trial_idx:
            continue
        if method is not None and meth != method.replace("/", "_").replace(" ", "_"):
            # NPZ filenames sanitize method; compare against sanitized form.
            safe = method.replace("/", "_").replace(" ", "_")
            if meth != safe:
                continue
        out.append(p)
    return out


def load_fit(
    run: SweepRun,
    value_idx: int,
    trial_idx: int,
    method: str,
) -> Optional[Dict[str, Any]]:
    path = trial_fit_npz_path(run.fits_dir, value_idx, trial_idx, method)
    if not os.path.isfile(path):
        return None
    return load_trial_fit_artifact(path)


def trials_available(run: SweepRun, value_idx: int, method: str) -> List[int]:
    """Trial indices that have a fit NPZ for this value/method."""
    paths = list_fit_artifacts(run, value_idx=value_idx, method=method)
    idxs: List[int] = []
    for p in paths:
        base = os.path.basename(p)
        try:
            ti = int(base.split("_t", 1)[1].split("_", 1)[0])
        except (ValueError, IndexError):
            continue
        idxs.append(ti)
    return sorted(set(idxs))


def storage_report(directory: Optional[str] = None) -> Dict[str, Any]:
    """Rough disk usage for sweep JSON + fits dirs."""
    root = directory or default_output_dir("sweeps")
    json_bytes = 0
    fit_bytes = 0
    n_npz = 0
    for p in list_sweep_jsons(root):
        json_bytes += os.path.getsize(p)
        fits = fits_dir_for_results_json(p)
        if os.path.isdir(fits):
            for dirpath, _dirs, files in os.walk(fits):
                for f in files:
                    if f.endswith(".npz"):
                        fp = os.path.join(dirpath, f)
                        fit_bytes += os.path.getsize(fp)
                        n_npz += 1
    return {
        "root": root,
        "n_sweeps": len(list_sweep_jsons(root)),
        "json_mb": json_bytes / 1e6,
        "fits_mb": fit_bytes / 1e6,
        "n_npz": n_npz,
        "total_mb": (json_bytes + fit_bytes) / 1e6,
    }
