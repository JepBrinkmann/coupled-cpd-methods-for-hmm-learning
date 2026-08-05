#!/usr/bin/env python3
"""
Migrate sweep JSON + fit NPZs from legacy method names to taxonomy IDs.

Usage (from repo root)::

    python -m tests.analysis.migrate_method_names
    python -m tests.analysis.migrate_method_names --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib.solvers.coupled.naming import (
    canonicalize_method,
    file_safe_method,
    remap_dict_keys,
)

ROOT = Path(__file__).resolve().parents[2]
SWEEPS = ROOT / "tests" / "output" / "data" / "sweeps"


def _migrate_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(payload)
    if "methods" in out:
        out["methods"] = [
            canonicalize_method(m) for m in out["methods"]
        ]
        # de-dupe preserving order
        seen = set()
        methods = []
        for m in out["methods"]:
            if m not in seen:
                methods.append(m)
                seen.add(m)
        out["methods"] = methods
    for key in ("errors", "times", "summary"):
        if key in out and isinstance(out[key], dict):
            out[key] = remap_dict_keys(out[key])
    return out


def migrate_json(path: Path, *, dry_run: bool) -> bool:
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    new = _migrate_payload(payload)
    if new == payload:
        return False
    print(f"JSON  {path.relative_to(ROOT)}")
    print(f"      methods: {payload.get('methods')} → {new.get('methods')}")
    if not dry_run:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(new, f, indent=2, sort_keys=False)
            f.write("\n")
        tmp.replace(path)
    return True


def _legacy_suffixes() -> List[Tuple[str, str]]:
    """
    (legacy_file_suffix, canonical_file_suffix) sorted longest-first so
    Coupled_ALS_NNLS is matched before Coupled.
    """
    legacy = [
        "Coupled_ALS_NNLS",
        "PINV_BCD_Lambda",
        "PINV_BCD_Ridge",
        "Structured_BCD",
        "PINV_BCD",
        "Mirror_BCD",
        "NNLS_BCD",
        "Coupled",
    ]
    pairs = []
    for leg in legacy:
        can = file_safe_method(leg)
        if can != leg:
            pairs.append((leg, can))
    # also PINV_BCD λ=… style in filenames (spaces → underscores)
    return pairs


def migrate_npz_dir(fits_dir: Path, *, dry_run: bool) -> int:
    if not fits_dir.is_dir():
        return 0
    n = 0
    pairs = _legacy_suffixes()
    for npz_path in sorted(fits_dir.glob("*.npz")):
        name = npz_path.name
        new_name = None
        for leg, can in pairs:
            needle = f"_{leg}.npz"
            if name.endswith(needle):
                new_name = name[: -len(needle)] + f"_{can}.npz"
                break
        # Also handle λ variants: *_PINV_BCD_λ=1e-2.npz etc.
        if new_name is None and "_PINV_BCD" in name:
            # e.g. v000_t00_PINV_BCD_λ=1e-2.npz (if any)
            stem = name[:-4]  # drop .npz
            # find method part after vXXX_tYY_
            parts = stem.split("_", 2)
            if len(parts) >= 3:
                method_part = parts[2].replace("_", " ", 1) if "λ" in parts[2] or "lambda" in parts[2].lower() else parts[2]
                # Better: reconstruct from known patterns
                rest = stem.split("_", 2)[2]
                # rest may be PINV_BCD_λ=1e-2 with underscores
                rest_spaced = rest.replace("_λ=", " λ=").replace("_lambda=", " λ=")
                if rest_spaced.startswith("PINV_BCD"):
                    can = file_safe_method(rest_spaced.replace("PINV_BCD", "PINV_BCD", 1))
                    # file_safe on "PINV_BCD λ=…" → "3c_λ=…"
                    prefix = "_".join(stem.split("_", 2)[:2])
                    new_name = f"{prefix}_{can}.npz"

        if new_name is None or new_name == name:
            # Still update internal method field if needed
            try:
                with np.load(npz_path, allow_pickle=False) as z:
                    if "method" not in z.files:
                        continue
                    old_m = str(z["method"])
                    new_m = canonicalize_method(old_m)
                    if new_m == old_m:
                        continue
                    data = {k: z[k] for k in z.files}
                data["method"] = np.asarray(new_m)
                print(f"NPZ* {npz_path.relative_to(ROOT)}  method {old_m!r}→{new_m!r}")
                if not dry_run:
                    np.savez_compressed(npz_path, **data)
                n += 1
            except Exception as e:
                print(f"WARN skip {npz_path}: {e}", file=sys.stderr)
            continue

        dest = npz_path.with_name(new_name)
        print(f"NPZ  {npz_path.relative_to(ROOT)} → {new_name}")
        if not dry_run:
            # Update internal method before/after rename
            try:
                with np.load(npz_path, allow_pickle=False) as z:
                    data = {k: z[k] for k in z.files}
                if "method" in data:
                    data["method"] = np.asarray(
                        canonicalize_method(str(data["method"]))
                    )
                if dest.exists() and dest != npz_path:
                    dest.unlink()
                np.savez_compressed(dest, **data)
                if dest != npz_path:
                    npz_path.unlink()
            except Exception as e:
                print(f"WARN rename failed {npz_path}: {e}", file=sys.stderr)
                continue
        n += 1
    return n


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--root", type=str, default=str(SWEEPS),
        help="Sweeps data directory (default: tests/output/data/sweeps).",
    )
    args = p.parse_args()
    root = Path(args.root)

    n_json = 0
    for path in sorted(root.rglob("sweep_*.json")):
        if migrate_json(path, dry_run=args.dry_run):
            n_json += 1

    n_npz = 0
    for fits in sorted(root.rglob("*_fits")):
        if fits.is_dir():
            n_npz += migrate_npz_dir(fits, dry_run=args.dry_run)

    # Also top-level companion dirs named sweep_*_fits
    print(f"Done. JSON updated: {n_json}, NPZ touched: {n_npz}"
          f"{' (dry-run)' if args.dry_run else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
