"""
hmm_lib.utils.plot.style
------------------------
Shared colours, markers, and dash styles for all thesis plots (sweeps,
demos, analysis).

Seven colour **families** (muted rainbow, nudged ~10% toward white)::

  1. Uncoupled   — orange-red
  2. Fit 1 (als) — yellow / gold
  3. Fit 2 (struct) — green
  4. Fit 3 (extrap) — teal / cyan
  5. Fit 4 (sync) — indigo / violet
  6. BW          — blue
  7. JPT build   — purple
  8. Reserve     — soft red (experimental)

Within a fit family, couplings get **noticeably different** shades of that
hue.  Marker = fit family (hollow); linestyle = coupling letter.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

# Fallback cycle for anonymous series (muted rainbow).
MATLAB_LINES: Tuple[str, ...] = (
    "#E07060",  # soft red
    "#D95319",  # terracotta orange-red
    "#EDB120",  # yellow
    "#5AAD6A",  # green
    "#3AADB0",  # teal
    "#0072BD",  # blue
    "#7E2F8E",  # purple
)

# o/^/s first; cross for JPT; diamond/pentagon for BW; star last.
MARKER_CYCLE: Tuple[str, ...] = (
    "o", "^", "s", "v", "D", "p", "x", "h", "d", "*",
)

LineStyle = Union[str, Tuple[int, Tuple[int, ...]]]
LINESTYLE_CYCLE: Tuple[LineStyle, ...] = (
    "-", "--", "-.", ":",
    (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)),
    (0, (5, 1, 1, 1, 1, 1)), (0, (3, 5, 1, 5)), (0, (8, 2)),
)

_COUPLING_LETTERS: Tuple[str, ...] = ("a", "b", "c", "d", "e", "f", "g", "h")

# Marker by fit family — most distinct shapes first; always hollow.
# Priority: o, ^, s, … ; cross reserved for JPT; star last (Reserve).
_FIT_MARKER: Dict[str, Tuple[str, str]] = {
    "1": ("^", "none"),   # triangle up — als
    "2": ("s", "none"),   # square — struct
    "3": ("v", "none"),   # triangle down — extrap
    "4": ("h", "none"),   # hexagon — sync
}

_COUPLING_LINESTYLES: Dict[str, LineStyle] = {
    "a": "-",
    "b": "--",
    "c": "-.",
    "d": ":",
    "e": (0, (5, 1)),
    "f": (0, (3, 1, 1, 1)),
    "g": (0, (1, 1)),
    "h": (0, (8, 2)),
}

# -----------------------------------------------------------------------
# Muted rainbow families (~10% toward white vs previous picks).
# -----------------------------------------------------------------------

# Fit 1 — yellow family only; span light→dark for 3–4 concurrent series
# (promising: 1a/1b/1h). Stay clear of Uncoupled terracotta and Fit-2 green.
_FIT1_COLORS: Tuple[str, ...] = (
    "#F0D24A",  # a bright gold-yellow (MATLAB-ish Coupled)
    "#C87818",  # b deep amber — far from a in lightness
    "#FFE66A",  # c pale lemon
    "#9A6810",  # d dark mustard-brown
    "#E8B820",  # e mid gold
    "#B89028",  # f olive-gold (still yellow, not green)
    "#FFF0A0",  # g cream-yellow
    "#8A5810",  # h darkest ochre — distinct from a/b for perm_joint
)

# Fit 2 — greens
_FIT2_COLORS: Tuple[str, ...] = (
    "#5AAD6A",  # a
    "#4A9A5A",  # b
    "#6ABC78",  # c lighter
    "#3A8A4A",  # d deeper
    "#70B878",  # e
    "#2E7A3E",  # f dark
    "#88C890",  # g pale
    "#508A58",  # h muted
)

# Fit 3 — teal / cyan (not purple)
_FIT3_COLORS: Tuple[str, ...] = (
    "#3AADB0",  # a
    "#2A9A9E",  # b
    "#4ABCBE",  # c lighter
    "#22888C",  # d deeper
    "#5AC4C0",  # e
    "#1A7078",  # f dark teal
    "#70D0CC",  # g pale
    "#3A888C",  # h muted
)

# Fit 4 — indigo / violet (not soft-red Reserve, not JPT purple)
_FIT4_COLORS: Tuple[str, ...] = (
    "#6B5B95",  # a indigo
    "#5A4A88",  # b deeper — default 4b sync/nnls
    "#7E6EAA",  # c lighter
    "#4A3A78",  # d deep
    "#8A7ABA",  # e
    "#3A2A68",  # f dark indigo
    "#9A8ACA",  # g pale violet
    "#5A4A80",  # h muted
)

_TAXONOMY_COLORS: Dict[str, str] = {
    **{f"1{L}": _FIT1_COLORS[i] for i, L in enumerate(_COUPLING_LETTERS)},
    **{f"2{L}": _FIT2_COLORS[i] for i, L in enumerate(_COUPLING_LETTERS)},
    **{f"3{L}": _FIT3_COLORS[i] for i, L in enumerate(_COUPLING_LETTERS)},
    **{f"4{L}": _FIT4_COLORS[i] for i, L in enumerate(_COUPLING_LETTERS)},
}

JPT_METHOD = "JPT"
RESERVE_METHOD = "Reserve"

_STANDALONE_COLORS: Dict[str, str] = {
    "Uncoupled": "#D95319",       # terracotta / MATLAB orange-red (reference fig)
    "BW_multistream": "#0072BD",  # MATLAB blue
    "BaumWelch": "#0072BD",
    "BW_independent": "#4A90C8",  # lighter blue
    "ST_decode": "#8B5A2B",       # saddle brown — same-time + decode
    JPT_METHOD: "#7E2F8E",        # MATLAB purple
    RESERVE_METHOD: "#E07060",    # soft red
}

_STANDALONE_MARKERS: Dict[str, Tuple[str, str]] = {
    "Uncoupled": ("o", "none"),       # circle
    "BW_multistream": ("D", "none"),  # diamond
    "BaumWelch": ("D", "none"),
    "BW_independent": ("p", "none"),  # pentagon
    "ST_decode": ("*", "none"),       # star
    JPT_METHOD: ("x", "none"),        # cross
    RESERVE_METHOD: ("*", "none"),    # star last
}

_STANDALONE_LINESTYLES: Dict[str, LineStyle] = {
    "Uncoupled": "-",
    "BW_multistream": (0, (2, 1)),
    "BaumWelch": (0, (2, 1)),
    "BW_independent": (0, (4, 1, 1, 1)),
    "ST_decode": (0, (5, 1, 1, 1, 1, 1)),
    JPT_METHOD: (0, (1, 1.5)),
    RESERVE_METHOD: (0, (6, 2, 1, 2)),
}

# Reserve-family shades (soft reds) for experimental / legacy BCD keys
_RESERVE_SHADES: Tuple[str, ...] = (
    "#E07060", "#D06058", "#E88880", "#C05048",
    "#F09890", "#B04840", "#E87870", "#A04038",
)

_V1_TO_V2_COMBO: Dict[str, str] = {
    # Old extrap (v1 fit 6) → fit 3.  Old struct (v1 fit 4) is gone as an
    # alias here: fit 4 is now sync; use ``2*`` / Structured_BCD for struct.
    "6a": "3a", "6b": "3b", "6c": "3c", "6d": "3d",
    "6e": "3e", "6f": "3f", "6g": "3g", "6l": "3h",
    "1l": "1h",
}


def _combo_taxonomy_key(key: str) -> Optional[str]:
    k = str(key).strip()
    if len(k) == 2 and k[0] in "1234" and k[1] in _COUPLING_LETTERS:
        return k
    if k in _V1_TO_V2_COMBO:
        return _V1_TO_V2_COMBO[k]
    return None


def _build_taxonomy_styles() -> Tuple[
    Dict[str, str], Dict[str, str], Dict[str, LineStyle],
]:
    colors: Dict[str, str] = dict(_STANDALONE_COLORS)
    markers: Dict[str, str] = {}
    linestyles: Dict[str, LineStyle] = dict(_STANDALONE_LINESTYLES)

    for combo, color in _TAXONOMY_COLORS.items():
        colors[combo] = color
        markers[combo] = _FIT_MARKER[combo[0]][0]
        linestyles[combo] = _COUPLING_LINESTYLES[combo[1]]

    for v1, v2 in _V1_TO_V2_COMBO.items():
        colors[v1] = colors[v2]
        markers[v1] = markers[v2]
        linestyles[v1] = linestyles[v2]

    for name, (mk, _) in _STANDALONE_MARKERS.items():
        markers[name] = mk

    return colors, markers, linestyles


_METHOD_COLORS, _METHOD_MARKERS, _METHOD_LINESTYLES = _build_taxonomy_styles()

_LEGACY_COLORS: Dict[str, str] = {
    "bcd+stacked_pinv": _RESERVE_SHADES[0],
    "bcd+stacked_nnls": _RESERVE_SHADES[1],
    "bcd+stacked_mirror": _RESERVE_SHADES[2],
    "bcd+stacked_pinv_lambda": _RESERVE_SHADES[3],
    "Coupled": _FIT1_COLORS[0],
    "Coupled_ALS_NNLS": _FIT1_COLORS[1],
    "PINV_BCD": _RESERVE_SHADES[0],
    "Structured_BCD": _FIT2_COLORS[1],
    "PINV_BCD_Lambda": _RESERVE_SHADES[3],
    "PINV_BCD_Ridge": _RESERVE_SHADES[4],
    "NNLS_BCD": _RESERVE_SHADES[1],
    "Mirror_BCD": _RESERVE_SHADES[2],
    # Registry-style sync keys alias to fit-4 taxonomy colours
    "sync_cpd+soft_probe": _FIT4_COLORS[0],
    "sync_cpd+stacked_nnls": _FIT4_COLORS[1],
    "sync_cpd+stacked_pinv": _FIT4_COLORS[2],
    "sync_cpd+stacked_mirror": _FIT4_COLORS[3],
    "sync_cpd+manifold_pg": _FIT4_COLORS[4],
    "sync_cpd+combined_form2": _FIT4_COLORS[5],
    "sync_cpd+probe_consensus": _FIT4_COLORS[6],
    "sync_cpd+perm_joint": _FIT4_COLORS[7],
}

_LEGACY_MARKERS: Dict[str, str] = {
    "bcd+stacked_pinv": "h",
    "bcd+stacked_nnls": "h",
    "bcd+stacked_mirror": "h",
    "bcd+stacked_pinv_lambda": "h",
    "Coupled": "^",
    "Coupled_ALS_NNLS": "^",
    "PINV_BCD": "h",
    "Structured_BCD": "s",
    "PINV_BCD_Lambda": "h",
    "PINV_BCD_Ridge": "h",
    "NNLS_BCD": "h",
    "Mirror_BCD": "h",
    # sync registry keys share fit-4 diamond marker
    "sync_cpd+soft_probe": "h",
    "sync_cpd+stacked_nnls": "h",
    "sync_cpd+stacked_pinv": "h",
    "sync_cpd+stacked_mirror": "h",
    "sync_cpd+manifold_pg": "h",
    "sync_cpd+combined_form2": "h",
    "sync_cpd+probe_consensus": "h",
    "sync_cpd+perm_joint": "h",
}

_LEGACY_LINESTYLES: Dict[str, LineStyle] = {
    "bcd+stacked_pinv": ":",
    "bcd+stacked_nnls": "--",
    "bcd+stacked_mirror": "-.",
    "bcd+stacked_pinv_lambda": (0, (4, 2, 1, 2)),
    "Coupled": "-",
    "Coupled_ALS_NNLS": "--",
    "PINV_BCD": ":",
    "Structured_BCD": "--",
    "PINV_BCD_Lambda": (0, (4, 2, 1, 2)),
    "PINV_BCD_Ridge": (0, (4, 2, 1, 2)),
    "NNLS_BCD": "--",
    "Mirror_BCD": "-.",
    "sync_cpd+soft_probe": _COUPLING_LINESTYLES["a"],
    "sync_cpd+stacked_nnls": _COUPLING_LINESTYLES["b"],
    "sync_cpd+stacked_pinv": _COUPLING_LINESTYLES["c"],
    "sync_cpd+stacked_mirror": _COUPLING_LINESTYLES["d"],
    "sync_cpd+manifold_pg": _COUPLING_LINESTYLES["e"],
    "sync_cpd+combined_form2": _COUPLING_LINESTYLES["f"],
    "sync_cpd+probe_consensus": _COUPLING_LINESTYLES["g"],
    "sync_cpd+perm_joint": _COUPLING_LINESTYLES["h"],
}

METHOD_COLORS: Dict[str, str] = {**_METHOD_COLORS, **_LEGACY_COLORS}
METHOD_MARKERS: Dict[str, str] = {**_METHOD_MARKERS, **_LEGACY_MARKERS}
METHOD_LINESTYLES: Dict[str, LineStyle] = {
    **_METHOD_LINESTYLES, **_LEGACY_LINESTYLES,
}


def _style_lookup_key(name: str) -> str:
    try:
        from hmm_lib.solvers.coupled.naming import canonicalize_method
        key = canonicalize_method(name)
    except Exception:
        key = name
    if " λ=" in key:
        key = key.split(" λ=", 1)[0].strip()
    combo = _combo_taxonomy_key(key)
    if combo is not None:
        return combo
    return key


def method_color(name: str, fallback_index: int = 0) -> str:
    key = _style_lookup_key(name)
    if key in METHOD_COLORS:
        return METHOD_COLORS[key]
    if name in METHOD_COLORS:
        return METHOD_COLORS[name]
    return MATLAB_LINES[fallback_index % len(MATLAB_LINES)]


def method_marker(name: str, fallback_index: int = 0) -> str:
    key = _style_lookup_key(name)
    if key in METHOD_MARKERS:
        return METHOD_MARKERS[key]
    if name in METHOD_MARKERS:
        return METHOD_MARKERS[name]
    return MARKER_CYCLE[fallback_index % len(MARKER_CYCLE)]


def method_linestyle(name: str, fallback_index: int = 0) -> LineStyle:
    key = _style_lookup_key(name)
    if key in METHOD_LINESTYLES:
        return METHOD_LINESTYLES[key]
    if name in METHOD_LINESTYLES:
        return METHOD_LINESTYLES[name]
    return LINESTYLE_CYCLE[fallback_index % len(LINESTYLE_CYCLE)]


def method_marker_fillstyle(name: str) -> str:
    """Always hollow (``'none'``) for crisp colourblind-safe outlines."""
    return "none"


def method_marker_props(
    name: str,
    fallback_index: int = 0,
) -> Dict[str, Any]:
    """Matplotlib marker kwargs for lines, errorbars, and legend handles."""
    color = method_color(name, fallback_index)
    mk = method_marker(name, fallback_index)
    return {
        "marker": mk,
        "fillstyle": "none",
        "markerfacecolor": "none",
        "markeredgecolor": color,
        "markeredgewidth": 1.35,
        "color": color,
    }


def pale_color(hex_color: str, mix: float = 0.55) -> str:
    """
    Mix ``hex_color`` toward white for pale box fills.

    ``mix`` in [0, 1] is the white fraction (0.55 ≈ noticeably lighter fill
    while borders/markers keep the full colour).
    """
    h = str(hex_color).lstrip("#")
    if len(h) != 6:
        return hex_color
    try:
        r = int(h[0:2], 16)
        g = int(h[2:4], 16)
        b = int(h[4:6], 16)
    except ValueError:
        return hex_color
    t = max(0.0, min(1.0, float(mix)))
    r = int(round(r * (1.0 - t) + 255 * t))
    g = int(round(g * (1.0 - t) + 255 * t))
    b = int(round(b * (1.0 - t) + 255 * t))
    return f"#{r:02X}{g:02X}{b:02X}"


def method_palette(
    methods: Optional[Iterable[str]] = None,
) -> Dict[str, str]:
    if methods is None:
        return dict(METHOD_COLORS)
    return {m: method_color(m, i) for i, m in enumerate(methods)}


def method_markers(
    methods: Optional[Iterable[str]] = None,
) -> Dict[str, str]:
    if methods is None:
        return dict(METHOD_MARKERS)
    return {m: method_marker(m, i) for i, m in enumerate(methods)}


def method_linestyles(
    methods: Optional[Iterable[str]] = None,
) -> Dict[str, LineStyle]:
    if methods is None:
        return dict(METHOD_LINESTYLES)
    return {m: method_linestyle(m, i) for i, m in enumerate(methods)}


def series_style(index: int) -> Tuple[str, str, LineStyle]:
    return (
        MATLAB_LINES[index % len(MATLAB_LINES)],
        MARKER_CYCLE[index % len(MARKER_CYCLE)],
        LINESTYLE_CYCLE[index % len(LINESTYLE_CYCLE)],
    )


def series_colors(n: int) -> List[str]:
    return [MATLAB_LINES[i % len(MATLAB_LINES)] for i in range(n)]


def series_markers(n: int) -> List[str]:
    return [MARKER_CYCLE[i % len(MARKER_CYCLE)] for i in range(n)]


def series_linestyles(n: int) -> List[LineStyle]:
    return [LINESTYLE_CYCLE[i % len(LINESTYLE_CYCLE)] for i in range(n)]
