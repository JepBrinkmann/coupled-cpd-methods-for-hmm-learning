"""
Fit×coupling display names and legacy aliases.

Taxonomy **v2** (competitive panel only)::

    Fits 1–4:  als, struct, extrap, sync
    Couplings a–h: soft, nnls, pinv, mirror, manifold, form2, consensus, perm_joint

``1`` = ``cpd_als`` and ``a`` = ``soft_probe`` are **frozen forever**.

Demoted fits/couplings stay in the registry and docs but are
**experimental** (no primary taxonomy number/letter) until a major redesign.

Canonical **data keys**::

    1a, 1b, 2c, 3c, 4b, …      # competitive combos
    Uncoupled, BW_multistream

**Legend labels**::

    1a — als/soft
    2c — struct/pinv
    3c — extrap/pinv
    4b — sync/nnls
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Competitive block shorts (legend / human text)
# ---------------------------------------------------------------------------

FIT_ID: Dict[str, str] = {
    "cpd_als": "1",
    "hybrid": "2",
    "cpd_als_extrap": "3",
    "sync_cpd": "4",
}

FIT_SHORT: Dict[str, str] = {
    "cpd_als": "als",
    "hybrid": "struct",
    "cpd_als_extrap": "extrap",
    "sync_cpd": "sync",
    # Experimental (documented, not numbered in the primary panel)
    "cpd_als_delay": "delayed",
    "bcd": "bcd",
    "joint": "joint",
    "moment_em": "moment_em",
    "cpd_cyclic": "cyclic",
    "form2_mm": "form2_mm",
}

COUPLING_ID: Dict[str, str] = {
    "soft_probe": "a",
    "stacked_nnls": "b",
    "stacked_pinv": "c",
    "stacked_mirror": "d",
    "manifold_pg": "e",
    "combined_form2": "f",
    "probe_consensus": "g",
    "perm_joint": "h",
}

COUPLING_SHORT: Dict[str, str] = {
    "soft_probe": "soft",
    "stacked_nnls": "nnls",
    "stacked_pinv": "pinv",
    "stacked_mirror": "mirror",
    "manifold_pg": "manifold",
    "combined_form2": "form2",
    "probe_consensus": "consensus",
    "perm_joint": "perm_joint",
    # Experimental
    "soft_perm": "soft_perm",
    "struct_T": "struct_T",
    "em_bridge": "em_bridge",
}

# Reverse lookups (competitive IDs only)
_ID_TO_FIT = {v: k for k, v in FIT_ID.items()}
_ID_TO_COUPLING = {v: k for k, v in COUPLING_ID.items()}

# ---------------------------------------------------------------------------
# Taxonomy v1 → v2 (old numbered/lettered combo keys)
# ---------------------------------------------------------------------------

# Fit renumber (historical): old struct was v1 fit 4 → v2 fit 2; old extrap
# was v1 fit 6 → v2 fit 3.  Fit **4** is now ``sync_cpd`` (not a remap).
# Coupling reletter: old l (perm_joint) → h. Letters a–g frozen.
# Demoted old fits 2/3/5/7 and couplings soft_perm/struct_T/em_bridge
# are *not* rewritten to a competitive ID.
_V1_FIT_TO_V2 = {
    "1": "1",
    "6": "3",
}
_V1_COUPLING_TO_V2 = {
    "a": "a",
    "b": "b",
    "c": "c",
    "d": "d",
    "e": "e",
    "f": "f",
    "g": "g",
    "l": "h",  # perm_joint
}


def _v1_combo_to_v2(cid: str) -> Optional[str]:
    """Map a v1 taxonomy combo id to v2, or None if demoted / unknown."""
    cid = str(cid).strip()
    if len(cid) < 2:
        return None
    f, c = cid[0], cid[1]
    if f not in _V1_FIT_TO_V2 or c not in _V1_COUPLING_TO_V2:
        return None
    return f"{_V1_FIT_TO_V2[f]}{_V1_COUPLING_TO_V2[c]}"


# ---------------------------------------------------------------------------
# Combo IDs
# ---------------------------------------------------------------------------

def combo_id(fit: str, coupling: str) -> str:
    """Stable combo key, e.g. ``(\"cpd_als\", \"soft_probe\")`` → ``\"1a\"``."""
    try:
        return f"{FIT_ID[fit]}{COUPLING_ID[coupling]}"
    except KeyError as e:
        raise KeyError(
            f"not a competitive combo for combo_id: {fit!r}+{coupling!r} "
            f"(experimental blocks have no primary taxonomy id)"
        ) from e


def combo_parts(cid: str) -> Tuple[str, str]:
    """``\"1a\"`` → ``(\"cpd_als\", \"soft_probe\")`` (v2 ids; v1 remapped)."""
    cid = str(cid).strip()
    # Accept v1 ids that still map onto the competitive panel.
    mapped = _v1_combo_to_v2(cid)
    if mapped is not None:
        cid = mapped
    if len(cid) < 2 or cid[0] not in _ID_TO_FIT or cid[1] not in _ID_TO_COUPLING:
        raise KeyError(f"not a combo id: {cid!r}")
    return _ID_TO_FIT[cid[0]], _ID_TO_COUPLING[cid[1]]


def combo_legend(fit: str, coupling: str) -> str:
    """Plot legend, e.g. ``1a — als/soft``."""
    return f"{combo_id(fit, coupling)} — {FIT_SHORT[fit]}/{COUPLING_SHORT[coupling]}"


def method_legend(name: str) -> str:
    """Legend label for any method key (combo id, standalone, or λ-variant)."""
    raw = str(name)
    if raw == "JPT":
        return "JPT build"
    if raw == "Reserve":
        return "Reserve"
    base, suffix = _split_lambda_suffix(raw)
    canon = canonicalize_method(base)
    if canon in STANDALONE_METHODS:
        label = canon
    else:
        try:
            fit, coupling = combo_parts(canon)
            label = combo_legend(fit, coupling)
        except KeyError:
            # Experimental registry-style key
            if "+" in canon:
                fit, coupling = canon.split("+", 1)
                fs = FIT_SHORT.get(fit, fit)
                cs = COUPLING_SHORT.get(coupling, coupling)
                label = f"{fs}/{cs}"
            else:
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

# Sweep / plot method strings used before the taxonomy rename / v2.
LEGACY_TO_CANONICAL: Dict[str, str] = {
    "Coupled": "1a",
    "Coupled_ALS_NNLS": "1b",
    "Structured_BCD": "2b",  # was 4b
    # Demoted BCD legacy classes → registry-style (no competitive id)
    "NNLS_BCD": "bcd+stacked_nnls",
    "PINV_BCD": "bcd+stacked_pinv",
    "Mirror_BCD": "bcd+stacked_mirror",
    # aliases seen in demos / docs
    "CoupledCPD": "1a",
    "ALS+NNLS": "1b",
    "PINV": "bcd+stacked_pinv",
    "Structured": "2b",
    # Pre-sync v1 taxonomy: fit 4 was struct (now fit 2). Prefer ``2*``.
    # Explicit class / name aliases above cover Structured_BCD.
    # Do **not** remap bare ``4*`` here — fit 4 is now sync_cpd.
    "6a": "3a",
    "6b": "3b",
    "6c": "3c",
    "6d": "3d",
    "6e": "3e",
    "6f": "3f",
    "6g": "3g",
    "6l": "3h",
    "1l": "1h",
    "2l": "cpd_als_delay+perm_joint",
    "3l": "bcd+perm_joint",
    "5l": "joint+perm_joint",
}

# Keep standalones unchanged (not fit×coupling combos).
STANDALONE_METHODS: Tuple[str, ...] = (
    "Uncoupled",
    "BW_multistream",
    "BaumWelch",
    "BW_independent",
    "ST_decode",
)

# Axis-sweep / overnight competitive panel (taxonomy v2).
# ``1a`` is still auto-injected when missing.
PROMISING_CP_METHOD_IDS: Tuple[str, ...] = (
    "Uncoupled", "1a", "1b", "1h", "2b", "2d", "3b", "3h", "4b", "4h",
)

HARD_VARIANT_IDS: Tuple[str, ...] = (
    "1a",
    "bcd+stacked_pinv",
    "bcd+stacked_pinv_lambda",
    "bcd+stacked_nnls",
    "bcd+stacked_mirror",
    "2b",
)


def canonicalize_method(name: str) -> str:
    """
    Map a legacy or already-canonical method string to the data key.

    Lambda variants: ``PINV_BCD λ=1e-2`` → ``bcd+stacked_pinv λ=1e-2``.
    Unknown names are returned unchanged.
    """
    raw = str(name).strip()
    if not raw:
        return raw

    base, suffix = _split_lambda_suffix(raw)

    # PINV_BCD_Lambda (hard-variants panel) → demoted BCD ridge.
    if base == "PINV_BCD_Lambda":
        return "bcd+stacked_pinv_lambda" + suffix
    if base == "PINV_BCD_Ridge":
        return "bcd+stacked_pinv_lambda" + suffix
    if base == "3c_lambda":
        return "bcd+stacked_pinv_lambda" + suffix
    # Pre-migration overnight mislabel: ``3c λ=…`` was PINV ridge, not extrap.
    if base == "3c" and suffix:
        return "bcd+stacked_pinv" + suffix

    if base in LEGACY_TO_CANONICAL:
        return LEGACY_TO_CANONICAL[base] + suffix

    if base in STANDALONE_METHODS:
        return base + suffix

    # Already a v2 combo id
    if len(base) >= 2 and base[0] in _ID_TO_FIT and base[1] in _ID_TO_COUPLING:
        return base + suffix

    # Remap surviving v1 combo ids (4*, 6*, 1l, …)
    mapped = _v1_combo_to_v2(base)
    if mapped is not None and (
        base[0] in _V1_FIT_TO_V2 and base[1] in _V1_COUPLING_TO_V2
    ):
        # Only auto-map when the v1 fit was competitive-surviving (1/4/6)
        if base[0] in ("1", "4", "6"):
            return mapped + suffix

    # Registry-style "cpd_als+soft_probe" / "cpd_als/soft_probe"
    for sep in ("+", "/"):
        if sep in base:
            fit, coupling = base.split(sep, 1)
            fit, coupling = fit.strip(), coupling.strip()
            if fit in FIT_ID and coupling in COUPLING_ID:
                return combo_id(fit, coupling) + suffix
            # Experimental: keep registry-style with +
            if fit in FIT_SHORT and coupling in COUPLING_SHORT:
                return f"{fit}+{coupling}" + suffix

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
            continue
        out[ck] = v
    return out


# Competitive legacy-named combos as (id, fit, coupling, legacy_name).
IMPLEMENTED_COMBOS: Tuple[Tuple[str, str, str, str], ...] = (
    ("1a", "cpd_als", "soft_probe", "Coupled"),
    ("1b", "cpd_als", "stacked_nnls", "Coupled_ALS_NNLS"),
    ("2b", "hybrid", "stacked_nnls", "Structured_BCD"),
)


def file_safe_method(name: str) -> str:
    """NPZ / path fragment for a method key."""
    return canonicalize_method(name).replace("/", "_").replace(" ", "_")
