"""
hmm_lib.utils.plot.style
------------------------
Shared colours, markers, and dash styles for all thesis plots (sweeps,
demos, analysis).

Uses MATLAB's default ``lines`` / ColorOrder palette: saturated, colourblind-
friendlier than soft pastels, and consistent with classic MATLAB figures.
Every named solver gets a fixed (colour, marker, linestyle) triple so legends
remain readable without relying on colour alone.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

# MATLAB R2014b+ default ColorOrder (RGB 0–1 → hex).
MATLAB_LINES: Tuple[str, ...] = (
    "#0072BD",  # blue
    "#D95319",  # orange
    "#EDB120",  # yellow
    "#7E2F8E",  # purple
    "#77AC30",  # green
    "#4DBEEE",  # cyan
    "#A2142F",  # dark red
)

# Distinct markers (filled) for line / box overlays — colourblind-safe cue.
MARKER_CYCLE: Tuple[str, ...] = (
    "o", "s", "^", "D", "v", "P", "X", "*", "h", "8",
)

# Dash styles for line plots (strings or ``(offset, onoffseq)`` tuples).
LineStyle = Union[str, Tuple[int, Tuple[int, ...]]]
LINESTYLE_CYCLE: Tuple[LineStyle, ...] = (
    "-",                     # solid
    "--",                    # dashed
    "-.",                    # dash-dot
    ":",                     # dotted
    (0, (5, 1)),             # densely dashed
    (0, (3, 1, 1, 1)),       # dash-dot compact
    (0, (1, 1)),             # densely dotted
    (0, (5, 1, 1, 1, 1, 1)), # dash-dot-dot
    (0, (3, 5, 1, 5)),       # loose dash-dot
    (0, (8, 2)),             # long dash
)

# Fixed identity for every solver name used in the repo.
# Coupled combos use taxonomy IDs (1a, 1b, …); legacy names kept as aliases.
METHOD_COLORS: Dict[str, str] = {
    "Uncoupled":         MATLAB_LINES[0],  # blue
    "1a":                MATLAB_LINES[2],  # yellow (als/soft — legacy Coupled)
    "1b":                MATLAB_LINES[1],  # orange (als/nnls)
    "3c":                MATLAB_LINES[4],  # green (bcd/pinv)
    "4b":                MATLAB_LINES[5],  # cyan (struct/nnls)
    "4c":                "#008B8B",        # dark cyan (struct/pinv)
    "4g":                "#20B2AA",        # light sea green (struct/consensus)
    "6a":                "#2E8B57",        # sea green (extrap/soft)
    "6b":                "#8B008B",        # dark magenta (extrap/nnls)
    "6c":                "#556B2F",        # dark olive (extrap/pinv)
    "6g":                "#9932CC",        # dark orchid (extrap/consensus)
    "3c_lambda":         MATLAB_LINES[3],  # purple
    "3b":                "#C77C00",        # darker amber (bcd/nnls)
    "3d":                MATLAB_LINES[6],  # dark red (bcd/mirror)
    "BW_multistream":    "#003B70",        # deep navy (vs Uncoupled blue)
    "BaumWelch":         "#003B70",
    "BW_independent":    "#5B2C6F",        # muted purple
    # Legacy aliases (same colours as canonical IDs).
    "Coupled":           MATLAB_LINES[2],
    "Coupled_ALS_NNLS":  MATLAB_LINES[1],
    "PINV_BCD":          MATLAB_LINES[4],
    "Structured_BCD":    MATLAB_LINES[5],
    "PINV_BCD_Lambda":   MATLAB_LINES[3],
    "PINV_BCD_Ridge":    MATLAB_LINES[3],
    "NNLS_BCD":          "#C77C00",
    "Mirror_BCD":        MATLAB_LINES[6],
}

METHOD_MARKERS: Dict[str, str] = {
    "Uncoupled":         "o",
    "1a":                "s",
    "1b":                "^",
    "3c":                "D",
    "4b":                "v",
    "4c":                ">",
    "4g":                "<",
    "6a":                "P",
    "6b":                "H",
    "6c":                "d",
    "6g":                "X",
    "3c_lambda":         "+",
    "3b":                "X",
    "3d":                "h",
    "BW_multistream":    "*",
    "BaumWelch":         "*",
    "BW_independent":    "8",
    # Legacy aliases.
    "Coupled":           "s",
    "Coupled_ALS_NNLS":  "^",
    "PINV_BCD":          "D",
    "Structured_BCD":    "v",
    "PINV_BCD_Lambda":   "P",
    "PINV_BCD_Ridge":    "P",
    "NNLS_BCD":          "X",
    "Mirror_BCD":        "h",
}

METHOD_LINESTYLES: Dict[str, LineStyle] = {
    "Uncoupled":         "-",
    "1a":                "--",
    "1b":                "-.",
    "3c":                ":",
    "4b":                (0, (5, 1)),
    "4c":                (0, (3, 1, 1, 1)),
    "4g":                (0, (1, 1)),
    "6a":                (0, (5, 1, 1, 1, 1, 1)),
    "6b":                (0, (3, 5, 1, 5)),
    "6c":                (0, (8, 2)),
    "6g":                (0, (2, 2, 6, 2)),
    "3c_lambda":         (0, (4, 2, 1, 2)),
    "3b":                (0, (6, 2)),
    "3d":                (0, (1, 2, 1, 2, 5, 2)),
    "BW_multistream":    (0, (2, 1)),
    "BaumWelch":         (0, (2, 1)),
    "BW_independent":    (0, (4, 1, 1, 1)),
    # Legacy aliases.
    "Coupled":           "--",
    "Coupled_ALS_NNLS":  "-.",
    "PINV_BCD":          ":",
    "Structured_BCD":    (0, (5, 1)),
    "PINV_BCD_Lambda":   (0, (4, 2, 1, 2)),
    "PINV_BCD_Ridge":    (0, (4, 2, 1, 2)),
    "NNLS_BCD":          (0, (6, 2)),
    "Mirror_BCD":        (0, (1, 2, 1, 2, 5, 2)),
}


def _style_lookup_key(name: str) -> str:
    """Map λ-variants / legacy names onto a METHOD_* key when possible."""
    try:
        from hmm_lib.solvers.coupled.naming import canonicalize_method
        key = canonicalize_method(name)
    except Exception:
        key = name
    # ``3c λ=1e-2`` → colour of ``3c``
    if " λ=" in key:
        key = key.split(" λ=", 1)[0].strip()
    return key


def method_color(name: str, fallback_index: int = 0) -> str:
    """Colour for a named method (or MATLAB cycle fallback)."""
    key = _style_lookup_key(name)
    if key in METHOD_COLORS:
        return METHOD_COLORS[key]
    if name in METHOD_COLORS:
        return METHOD_COLORS[name]
    return MATLAB_LINES[fallback_index % len(MATLAB_LINES)]


def method_marker(name: str, fallback_index: int = 0) -> str:
    """Marker for a named method (or cycle fallback)."""
    key = _style_lookup_key(name)
    if key in METHOD_MARKERS:
        return METHOD_MARKERS[key]
    if name in METHOD_MARKERS:
        return METHOD_MARKERS[name]
    return MARKER_CYCLE[fallback_index % len(MARKER_CYCLE)]


def method_linestyle(name: str, fallback_index: int = 0) -> LineStyle:
    """Linestyle / dash pattern for a named method (or cycle fallback)."""
    key = _style_lookup_key(name)
    if key in METHOD_LINESTYLES:
        return METHOD_LINESTYLES[key]
    if name in METHOD_LINESTYLES:
        return METHOD_LINESTYLES[name]
    return LINESTYLE_CYCLE[fallback_index % len(LINESTYLE_CYCLE)]


def method_palette(
    methods: Optional[Iterable[str]] = None,
) -> Dict[str, str]:
    """``{method: colour}`` for the given names (or all known methods)."""
    if methods is None:
        return dict(METHOD_COLORS)
    return {
        m: method_color(m, i) for i, m in enumerate(methods)
    }


def method_markers(
    methods: Optional[Iterable[str]] = None,
) -> Dict[str, str]:
    """``{method: marker}`` for the given names (or all known methods)."""
    if methods is None:
        return dict(METHOD_MARKERS)
    return {
        m: method_marker(m, i) for i, m in enumerate(methods)
    }


def method_linestyles(
    methods: Optional[Iterable[str]] = None,
) -> Dict[str, LineStyle]:
    """``{method: linestyle}`` for the given names (or all known methods)."""
    if methods is None:
        return dict(METHOD_LINESTYLES)
    return {
        m: method_linestyle(m, i) for i, m in enumerate(methods)
    }


def series_style(index: int) -> Tuple[str, str, LineStyle]:
    """(colour, marker, linestyle) for the ``index``-th anonymous series."""
    return (
        MATLAB_LINES[index % len(MATLAB_LINES)],
        MARKER_CYCLE[index % len(MARKER_CYCLE)],
        LINESTYLE_CYCLE[index % len(LINESTYLE_CYCLE)],
    )


def series_colors(n: int) -> List[str]:
    """``n`` colours from the MATLAB cycle (for non-method curves)."""
    return [MATLAB_LINES[i % len(MATLAB_LINES)] for i in range(n)]


def series_markers(n: int) -> List[str]:
    """``n`` markers from the shared cycle."""
    return [MARKER_CYCLE[i % len(MARKER_CYCLE)] for i in range(n)]


def series_linestyles(n: int) -> List[LineStyle]:
    """``n`` dash styles from the shared cycle."""
    return [LINESTYLE_CYCLE[i % len(LINESTYLE_CYCLE)] for i in range(n)]
