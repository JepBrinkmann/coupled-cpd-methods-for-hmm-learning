"""
Fit×coupling display names and legacy aliases.

Canonical **data keys** (JSON, NPZ filenames, ``TrialResult.method``)::

    1a, 1b, 3c, 4b, 6b, …      # coupled combos
    Uncoupled, BW_multistream  # standalones (outside the combo matrix)

**Legend labels** (plots)::

    1a — als/soft
    1b — als/nnls
    4b — struct/nnls
    6b — extrap/nnls

Fit-block shorts favour clarity over registry keys:
``cpd_als_delay`` → ``delayed``, ``hybrid`` → ``struct`` (vs ``joint``),
``cpd_als_extrap`` → ``extrap``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Block shorts (legend / human text)
# ---------------------------------------------------------------------------

FIT_ID: Dict[str, str] = {
    "cpd_als": "1",
    "cpd_als_delay": "2",
    "bcd": "3",
    "hybrid": "4",
    "joint": "5",
    "cpd_als_extrap": "6",
}

FIT_SHORT: Dict[str, str] = {
    "cpd_als": "als",
    "cpd_als_delay": "delayed",
    "bcd": "bcd",
    # "hybrid" is easy to confuse with "joint"; "struct" matches Structured_BCD.
    "hybrid": "struct",
    "joint": "joint",
    "cpd_als_extrap": "extrap",
}

COUPLING_ID: Dict[str, str] = {
    "soft_probe": "a",
    "stacked_nnls": "b",
    "stacked_pinv": "c",
    "stacked_mirror": "d",
    "manifold_pg": "e",
    "combined_form2": "f",
    "probe_consensus": "g",
}

COUPLING_SHORT: Dict[str, str] = {
    "soft_probe": "soft",
    "stacked_nnls": "nnls",
    "stacked_pinv": "pinv",
    "stacked_mirror": "mirror",
    "manifold_pg": "manifold",
    "combined_form2": "form2",
    "probe_consensus": "consensus",
}

# Reverse lookups
_ID_TO_FIT = {v: k for k, v in FIT_ID.items()}
_ID_TO_COUPLING = {v: k for k, v in COUPLING_ID.items()}

# ---------------------------------------------------------------------------
# Combo IDs
# ---------------------------------------------------------------------------

def combo_id(fit: str, coupling: str) -> str:
    """Stable combo key, e.g. ``(\"cpd_als\", \"soft_probe\")`` → ``\"1a\"``."""
    try:
        return f"{FIT_ID[fit]}{COUPLING_ID[coupling]}"
    except KeyError as e:
        raise KeyError(f"unknown fit/coupling for combo_id: {fit!r}+{coupling!r}") from e


def combo_parts(cid: str) -> Tuple[str, str]:
    """``\"1a\"`` → ``(\"cpd_als\", \"soft_probe\")``."""
    cid = str(cid).strip()
    if len(cid) < 2 or cid[0] not in _ID_TO_FIT or cid[1] not in _ID_TO_COUPLING:
        raise KeyError(f"not a combo id: {cid!r}")
    return _ID_TO_FIT[cid[0]], _ID_TO_COUPLING[cid[1]]


def combo_legend(fit: str, coupling: str) -> str:
    """Plot legend, e.g. ``1a — als/soft``."""
    return f"{combo_id(fit, coupling)} — {FIT_SHORT[fit]}/{COUPLING_SHORT[coupling]}"


def method_legend(name: str) -> str:
    """Legend label for any method key (combo id, standalone, or λ-variant)."""
    raw = str(name)
    base, suffix = _split_lambda_suffix(raw)
    canon = canonicalize_method(base)
    if canon in STANDALONE_METHODS:
        label = canon
    else:
        try:
            fit, coupling = combo_parts(canon)
            label = combo_legend(fit, coupling)
        except KeyError:
            label = canon
    return label + suffix


def _split_lambda_suffix(name: str) -> Tuple[str, str]:
    """``\"3c λ=1e-2\"`` → ``(\"3c\", \" λ=1e-2\")``."""
    for sep in (" λ=", " λ =", " lambda=", " λ_T="):
        if sep in name:
            base, rest = name.split(sep, 1)
            return base.strip(), f" λ={rest.strip()}"
    return name, ""


# ---------------------------------------------------------------------------
# Legacy ↔ canonical
# ---------------------------------------------------------------------------

# Sweep / plot method strings used before the taxonomy rename.
LEGACY_TO_CANONICAL: Dict[str, str] = {
    "Coupled": "1a",
    "Coupled_ALS_NNLS": "1b",
    "NNLS_BCD": "3b",
    "PINV_BCD": "3c",
    "Mirror_BCD": "3d",
    "Structured_BCD": "4b",
    # aliases seen in demos / docs
    "CoupledCPD": "1a",
    "ALS+NNLS": "1b",
    "PINV": "3c",
    "Structured": "4b",
}

# Keep standalones unchanged (not fit×coupling combos).
STANDALONE_METHODS: Tuple[str, ...] = (
    "Uncoupled",
    "BW_multistream",
    "BaumWelch",
    "BW_independent",
)

# Canonical keys for the standard CP comparison panel.
CP_METHOD_IDS: Tuple[str, ...] = ("Uncoupled", "1a", "1b", "4c", "6c")
# Axis-sweep promising panel. ``1a`` (legacy Coupled / als/soft) is always
# kept as the coupled-CPD baseline alongside stronger variants.
PROMISING_CP_METHOD_IDS: Tuple[str, ...] = ("Uncoupled", "1a", "1b", "4c", "6c")

HARD_VARIANT_IDS: Tuple[str, ...] = (
    "1a",
    "3c",
    "3c_lambda",  # display uses λ=…; special-cased in fit path
    "3b",
    "3d",
    "4b",
)


def canonicalize_method(name: str) -> str:
    """
    Map a legacy or already-canonical method string to the data key.

    Lambda variants: ``PINV_BCD λ=1e-2`` → ``3c λ=1e-2``.
    Unknown names are returned unchanged.
    """
    raw = str(name).strip()
    if not raw:
        return raw

    base, suffix = _split_lambda_suffix(raw)

    # PINV_BCD_Lambda (hard-variants panel) → keep distinct if no λ value.
    if base == "PINV_BCD_Lambda":
        return "3c_lambda" + suffix
    if base == "PINV_BCD_Ridge":
        return "3c_lambda" + suffix

    if base in LEGACY_TO_CANONICAL:
        return LEGACY_TO_CANONICAL[base] + suffix

    # Already a combo id, standalone, or new-style λ name.
    if base in STANDALONE_METHODS:
        return base + suffix
    if len(base) >= 2 and base[0] in _ID_TO_FIT and base[1] in _ID_TO_COUPLING:
        return base + suffix
    if base == "3c_lambda":
        return base + suffix

    # Registry-style "cpd_als+soft_probe" / "cpd_als/soft_probe"
    for sep in ("+", "/"):
        if sep in base:
            fit, coupling = base.split(sep, 1)
            fit, coupling = fit.strip(), coupling.strip()
            if fit in FIT_ID and coupling in COUPLING_ID:
                return combo_id(fit, coupling) + suffix

    return raw


def canonicalize_methods(methods: Iterable[str]) -> Tuple[str, ...]:
    """Canonicalize a sequence, preserving order and dropping duplicates."""
    out: List[str] = []
    seen: set[str] = set()
    for m in methods:
        c = canonicalize_method(m)
        if c not in seen:
            out.append(c)
            seen.add(c)
    return tuple(out)


def remap_dict_keys(d: Optional[Dict], *, deep_list: bool = False) -> Dict:
    """
    Return a new dict with method keys canonicalized.

    When duplicate legacy/canonical keys collide, prefer the canonical
    entry if both exist; otherwise keep the first seen.
    """
    if not d:
        return {}
    out: Dict = {}
    for k, v in d.items():
        ck = canonicalize_method(str(k))
        if ck in out and ck != str(k):
            # Already have canonical; skip legacy duplicate.
            continue
        out[ck] = v
    return out


# All implemented legacy combos as (id, fit, coupling, legacy_name).
IMPLEMENTED_COMBOS: Tuple[Tuple[str, str, str, str], ...] = (
    ("1a", "cpd_als", "soft_probe", "Coupled"),
    ("1b", "cpd_als", "stacked_nnls", "Coupled_ALS_NNLS"),
    ("3b", "bcd", "stacked_nnls", "NNLS_BCD"),
    ("3c", "bcd", "stacked_pinv", "PINV_BCD"),
    ("3d", "bcd", "stacked_mirror", "Mirror_BCD"),
    ("4b", "hybrid", "stacked_nnls", "Structured_BCD"),
)


def file_safe_method(name: str) -> str:
    """NPZ / path fragment for a method key."""
    return canonicalize_method(name).replace("/", "_").replace(" ", "_")
