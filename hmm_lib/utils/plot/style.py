"""
hmm_lib.utils.plot.style
------------------------
Shared colours and markers for all thesis plots (sweeps, demos, analysis).

Uses MATLAB's default ``lines`` / ColorOrder palette: saturated, colourblind-
friendlier than soft pastels, and consistent with classic MATLAB figures.
Every named solver gets a fixed (colour, marker) pair so legends remain
readable without relying on colour alone.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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

# Fixed identity for every solver name used in the repo.
METHOD_COLORS: Dict[str, str] = {
    "Uncoupled":         MATLAB_LINES[0],  # blue
    "Coupled":           MATLAB_LINES[2],  # yellow (paper-style Coupled)
    "Coupled_ALS_NNLS":  MATLAB_LINES[1],  # orange
    "PINV_BCD":          MATLAB_LINES[4],  # green
    "Structured_BCD":    MATLAB_LINES[5],  # cyan
    "PINV_BCD_Lambda":   MATLAB_LINES[3],  # purple
    "PINV_BCD_Ridge":    MATLAB_LINES[3],  # legacy alias
    "NNLS_BCD":          "#C77C00",        # darker amber (between orange/yellow)
    "Mirror_BCD":        MATLAB_LINES[6],  # dark red
    "BW_multistream":    "#003B70",        # deep navy (vs Uncoupled blue)
    "BaumWelch":         "#003B70",
    "BW_independent":    "#5B2C6F",        # muted purple
}

METHOD_MARKERS: Dict[str, str] = {
    "Uncoupled":         "o",
    "Coupled":           "s",
    "Coupled_ALS_NNLS":  "^",
    "PINV_BCD":          "D",
    "Structured_BCD":    "v",
    "PINV_BCD_Lambda":   "P",
    "PINV_BCD_Ridge":    "P",
    "NNLS_BCD":          "X",
    "Mirror_BCD":        "h",
    "BW_multistream":    "*",
    "BaumWelch":         "*",
    "BW_independent":    "8",
}


def method_color(name: str, fallback_index: int = 0) -> str:
    """Colour for a named method (or MATLAB cycle fallback)."""
    if name in METHOD_COLORS:
        return METHOD_COLORS[name]
    return MATLAB_LINES[fallback_index % len(MATLAB_LINES)]


def method_marker(name: str, fallback_index: int = 0) -> str:
    """Marker for a named method (or cycle fallback)."""
    if name in METHOD_MARKERS:
        return METHOD_MARKERS[name]
    return MARKER_CYCLE[fallback_index % len(MARKER_CYCLE)]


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


def series_style(index: int) -> Tuple[str, str]:
    """(colour, marker) for the ``index``-th anonymous series (e.g. vary-D)."""
    return (
        MATLAB_LINES[index % len(MATLAB_LINES)],
        MARKER_CYCLE[index % len(MARKER_CYCLE)],
    )


def series_colors(n: int) -> List[str]:
    """``n`` colours from the MATLAB cycle (for non-method curves)."""
    return [MATLAB_LINES[i % len(MATLAB_LINES)] for i in range(n)]


def series_markers(n: int) -> List[str]:
    """``n`` markers from the shared cycle."""
    return [MARKER_CYCLE[i % len(MARKER_CYCLE)] for i in range(n)]
