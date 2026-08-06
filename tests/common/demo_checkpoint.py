"""Crash-safe fit checkpoints for ``tests/demos/test_pipeline``.

Layout (default root ``tests/output/data/demo_runs``)::

    K{K}_D{D}_N{N}_eps{ε}_spread{s}/m{m}_seed{seed}/
        meta.json
        fits/{method}.npz

Each fit NPZ stores ``T``, stacked ``O``, ``pi``, scalar histories, and
timing metadata.  Large ``jpt_recon_history`` tensors are omitted (plots that
need them are skipped on resume).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from hmm_lib.utils.metrics import FitResult
from tests.common.jpt_cache import problem_cache_key


def _default_demo_runs_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "output" / "data" / "demo_runs"


DEFAULT_DEMO_RUNS_DIR = _default_demo_runs_dir()


def demo_run_dir(
    *,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float,
    emission_spread: float,
    seed: int,
    runs_dir: Optional[os.PathLike | str] = None,
) -> Path:
    root = Path(runs_dir) if runs_dir is not None else DEFAULT_DEMO_RUNS_DIR
    return root / problem_cache_key(
        K=K, D=D, N=N, m=m, epsilon=epsilon,
        emission_spread=emission_spread, seed=seed,
    )


def _fits_dir(run_dir: Path) -> Path:
    return Path(run_dir) / "fits"


def _fit_path(run_dir: Path, method: str) -> Path:
    safe = str(method).replace("/", "_").replace(" ", "_")
    return _fits_dir(run_dir) / f"{safe}.npz"


def _meta_path(run_dir: Path) -> Path:
    return Path(run_dir) / "meta.json"


def write_run_meta(run_dir: Path, meta: dict) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = _meta_path(run_dir)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(path)


def load_run_meta(run_dir: Path) -> Optional[dict]:
    path = _meta_path(run_dir)
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_completed_fits(run_dir: Path) -> List[str]:
    d = _fits_dir(run_dir)
    if not d.is_dir():
        return []
    names = []
    for p in d.glob("*.npz"):
        if p.name.endswith(".tmp.npz"):
            continue
        names.append(p.stem)
    return sorted(names)


def save_fit_result(run_dir: Path, method: str, result: FitResult) -> Path:
    """Atomically write one solver result (skips bulky JPT recon histories)."""
    run_dir = Path(run_dir)
    fits = _fits_dir(run_dir)
    fits.mkdir(parents=True, exist_ok=True)
    path = _fit_path(run_dir, method)
    # np.savez always appends .npz — keep the temp name ending in .npz.
    tmp = path.with_name(f"{path.stem}.tmp.npz")

    O = np.stack([np.asarray(On, dtype=np.float64) for On in result.O], axis=0)
    payload = {
        "T": np.asarray(result.T, dtype=np.float64),
        "O": O,
        "pi": np.asarray(result.pi, dtype=np.float64),
        "n_iter": np.int64(result.n_iter),
        "converged": np.int64(1 if result.converged else 0),
        "elapsed_s": np.float64(result.elapsed_s),
        "method": np.asarray(str(method)),
    }
    if result.loss_history is not None:
        payload["loss_history"] = np.asarray(result.loss_history, dtype=np.float64)
    if result.T_delta_history is not None:
        payload["T_delta_history"] = np.asarray(
            result.T_delta_history, dtype=np.float64,
        )
    if result.O_delta_history is not None:
        payload["O_delta_history"] = np.asarray(
            result.O_delta_history, dtype=np.float64,
        )
    if result.perm_count_history is not None:
        payload["perm_count_history"] = np.asarray(
            result.perm_count_history, dtype=np.int64,
        )
    if result.sync_apply_history is not None:
        payload["sync_apply_history"] = np.asarray(
            result.sync_apply_history, dtype=np.int8,
        )

    np.savez(tmp, **payload)
    tmp.replace(path)
    return path


def load_fit_result(run_dir: Path, method: str) -> FitResult:
    path = _fit_path(run_dir, method)
    with np.load(path, allow_pickle=False) as z:
        O_stack = np.asarray(z["O"], dtype=np.float64)
        O = [O_stack[n] for n in range(O_stack.shape[0])]
        loss = (
            z["loss_history"].tolist() if "loss_history" in z else None
        )
        Td = (
            z["T_delta_history"].tolist() if "T_delta_history" in z else None
        )
        Od = (
            z["O_delta_history"].tolist() if "O_delta_history" in z else None
        )
        pc = (
            [int(x) for x in z["perm_count_history"].tolist()]
            if "perm_count_history" in z else None
        )
        sa = (
            [bool(x) for x in z["sync_apply_history"].tolist()]
            if "sync_apply_history" in z else None
        )
        return FitResult(
            T=np.asarray(z["T"], dtype=np.float64),
            O=O,
            pi=np.asarray(z["pi"], dtype=np.float64),
            loss_history=loss,
            T_delta_history=Td,
            O_delta_history=Od,
            perm_count_history=pc,
            sync_apply_history=sa,
            n_iter=int(z["n_iter"]),
            converged=bool(int(z["converged"])),
            elapsed_s=float(z["elapsed_s"]),
        )


def load_completed_fits(run_dir: Path) -> Dict[str, FitResult]:
    out: Dict[str, FitResult] = {}
    for name in list_completed_fits(run_dir):
        out[name] = load_fit_result(run_dir, name)
    return out
