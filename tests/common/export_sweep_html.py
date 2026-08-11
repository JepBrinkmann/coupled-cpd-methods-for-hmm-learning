"""
Export interactive Plotly HTML for a finished 1-D sweep JSON.

Called from ``plot_sweep`` / replot so every completed sweep gets a browser
explorer under ``tests/output/interactive/``.
"""

from __future__ import annotations

import json
import math
import html as html_lib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from hmm_lib.solvers.coupled.naming import method_legend
from hmm_lib.utils.plot.style import (
    JPT_METHOD,
    method_color,
    method_linestyle,
    method_marker,
)

DEFAULT_INTERACTIVE_DIR = (
    Path(__file__).resolve().parents[1] / "output" / "interactive"
)

_MPL_TO_PLOTLY = {
    "o": "circle-open",
    "^": "triangle-up-open",
    "s": "square-open",
    "v": "triangle-down-open",
    "D": "diamond-open",
    "p": "pentagon-open",
    "x": "x-thin",
    "h": "hexagon-open",
    "H": "hexagon2-open",
    "d": "diamond-tall-open",
    "*": "star-open",
    "+": "cross-thin",
    ".": "circle-open",
}

_TITLES = {
    "sweep_states": ("States sweep (K)", "Number of hidden states K"),
    "sweep_states_scaled": ("States sweep scaled (K)", "Number of hidden states K"),
    "sweep_emissions": ("Emissions sweep (D)", "Emission alphabet size D"),
    "sweep_emissions_scaled": ("Emissions sweep scaled (D)", "Emission alphabet size D"),
    "sweep_epsilon": ("Epsilon sweep (ε)", "Dirichlet concentration ε"),
    "sweep_emission_spread": ("Emission-spread sweep", "Emission spread"),
    "sweep_noise": ("Noise sweep (SNR)", "Signal-to-noise ratio σ_sig²/σ_n²"),
    "sweep_noise_scaled": ("Noise sweep scaled (SNR)", "Signal-to-noise ratio σ_sig²/σ_n²"),
    "sweep_samples": ("Samples sweep (m)", "Sequence length m"),
    "sweep_channels": ("Channels sweep (N)", "Number of channels N"),
    "sweep_lambda_T": ("λ_T sweep (legacy)", "Hard coupling λ_T"),
}

# Per-sweep reading notes (informal big-O / accuracy highlights). HTML fragments.
_NOTES: Dict[str, Tuple[str, ...]] = {
    "sweep_states": (
        "<b>Time.</b> <code>1b</code> / <code>·h</code> explode with <code>K</code>: "
        "cross-channel state assignment is combinatorial in the brute window "
        "(informally <code>O(K!)</code>), then QAP beyond the switch — that is the "
        "steep cliff, not a clean polynomial. <code>BW</code> looks flat because EM "
        "is budget-capped.",
        "<b>Error.</b> Hard-coupled methods (esp. <code>1b</code>) stay accurate "
        "through high <code>K</code> where <code>Uncoupled</code> / <code>BW</code> / "
        "soft <code>1a</code> collapse — fixed <code>D</code> while <code>K</code> "
        "grows forces overlap, and uncoupled cannot share a <code>T</code>.",
    ),
    "sweep_emissions": (
        "<b>Time.</b> Coupled CPD methods grow roughly like <code>D^{1.5–2}</code> "
        "(JPT / mode products). <code>BW</code> stays flat under caps.",
        "<b>Error.</b> Coupled curves rise slowly with <code>D</code>; "
        "<code>Uncoupled</code> median stays worse (seed failures). Fixed "
        "<code>m</code> makes large-<code>D</code> JPTs sparse (isolated sweep).",
    ),
    "sweep_epsilon": (
        "<b>Time.</b> Problem size fixed — wall time is nearly flat (iteration count).",
        "<b>Error.</b> Conditioning axis: mid-<code>ε</code> is the sweet spot; "
        "too small or too large hurts. <code>BW</code> and soft methods are "
        "especially brittle at the extremes.",
    ),
    "sweep_emission_spread": (
        "<b>Time.</b> Drops when emissions separate (easier optimisation / fewer iters).",
        "<b>Error.</b> Improves as spread increases (less overlap). Coupled hard "
        "methods pull away from <code>Uncoupled</code> in the hard-overlap regime.",
    ),
    "sweep_noise": (
        "<b>Time.</b> Falls toward high SNR / clean (fewer iters); <code>BW</code> "
        "mostly flat under caps.",
        "<b>Error.</b> Everyone improves toward <code>∞</code> (σ<sub>n</sub>=0). "
        "At SNR=0.5 (NSR=2) all methods are bad — ordering among survivors is noisy.",
    ),
    "sweep_samples": (
        "<b>Time.</b> CPD wall times almost flat (iter / JPT path dominated); "
        "<code>BW</code> grows with <code>m</code> then saturates at "
        "<code>bw_max_samples</code>. Uncapped BW would track "
        "<code>O(N m K² D)</code> per EM iteration.",
        "<b>Error.</b> Hard-coupled methods improve with <code>m</code>; "
        "<code>Uncoupled</code> does not — coupling is doing statistical work, "
        "not just runtime tradeoffs.",
    ),
    "sweep_channels": (
        "<b>Time.</b> Coupled methods ~ <code>N^{1.2–1.4}</code>: each outer step "
        "aggregates <code>N</code> channel probes. That is why this sweep is slow.",
        "<b>Error.</b> <code>Uncoupled</code> jumps for <code>N ≳ 4</code> and "
        "plateaus ~0.2; <code>1b</code> stays ~0.015 out to large <code>N</code> — "
        "without a shared <code>T</code>, extra streams add conflicting labelings.",
    ),
}

_BASELINE_IDS = frozenset({"Uncoupled", "BW_multistream", "1a", JPT_METHOD})


def _focus_group(method_id: str) -> str:
    """Return ``baseline`` | ``coupled`` for filter pills."""
    if method_id in _BASELINE_IDS or method_id == JPT_METHOD:
        return "baseline"
    return "coupled"


def _notes_html(stem: str) -> str:
    bullets = list(_NOTES.get(stem, ()))
    # scaled variants inherit base notes
    if not bullets and stem.endswith("_scaled"):
        bullets = list(_NOTES.get(stem[: -len("_scaled")], ()))
    family = (
        "<b>Families.</b> <code>BW</code> = capped classical EM; "
        "<code>Uncoupled</code> = no shared <code>T</code>; "
        "<code>1b</code> = ALS+NNLS workhorse; "
        "<code>·h</code> = perm_joint (align to <code>T_prev</code>, "
        "brute <code>O(K!)</code> then QAP); "
        "<code>2·/3·/4·</code> = struct / extrap / sync fit blocks with the same "
        "coupling-driven <code>O(N·poly(K,D))</code> probe cost per outer step."
    )
    items = "".join(f"<li>{b}</li>" for b in (*bullets, family))
    return (
        '<section class="notes-box">'
        "<h2>Reading this sweep</h2>"
        "<p class=\"note\">Informal big-O stories matched to the median curves "
        "(wall-clock mixes sampling, JPT build, solver iters, and caps — not a "
        "formal complexity proof).</p>"
        f"<ul class=\"notes-list\">{items}</ul>"
        "</section>"
    )


def _mpl_dash_to_plotly(ls) -> str:
    if ls in ("-", "solid"):
        return "solid"
    if ls == "--":
        return "dash"
    if ls == "-.":
        return "dashdot"
    if ls == ":":
        return "dot"
    if isinstance(ls, tuple) and len(ls) == 2 and isinstance(ls[1], tuple):
        p = ls[1]
        if len(p) >= 2 and p[0] <= 2 and p[1] <= 2:
            return "dot"
        if len(p) >= 4:
            return "dashdot"
        return "dash"
    return "solid"


def _median(vals: Sequence[Any]) -> Optional[float]:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else None


def _fmt_cat(v: Any) -> str:
    if v in ("inf", "Inf", "Infinity"):
        return "∞"
    if isinstance(v, float):
        if not math.isfinite(v):
            return "∞"
        if abs(v) >= 1000 or (0 < abs(v) < 1e-2):
            return f"{v:.2e}"
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.3g}"
    return str(v)


def _fmt_err(x: Optional[float]) -> str:
    if x is None or not math.isfinite(x):
        return "—"
    ax = abs(x)
    if ax >= 1:
        return f"{x:.2f}"
    if ax >= 0.1:
        return f"{x:.3f}"
    return f"{x:.4f}"


def _fmt_time(x: Optional[float]) -> str:
    if x is None or not math.isfinite(x):
        return "—"
    ax = abs(x)
    if ax >= 100:
        return f"{x:.0f}"
    if ax >= 10:
        return f"{x:.1f}"
    if ax >= 1:
        return f"{x:.2f}"
    return f"{x:.3f}"


def _winners(
    series: Mapping[str, Sequence[Optional[float]]],
    *,
    exclude: Tuple[str, ...] = (),
) -> List[List[str]]:
    keys = [k for k in series if k not in exclude]
    n = len(next(iter(series.values())))
    out: List[List[str]] = []
    for i in range(n):
        best = None
        wins: List[str] = []
        for m in keys:
            v = series[m][i]
            if v is None or not math.isfinite(v):
                continue
            if best is None or v < best - 1e-12:
                best, wins = float(v), [m]
            elif abs(float(v) - best) <= max(1e-12, 1e-9 * abs(best)):
                wins.append(m)
        out.append(wins)
    return out


def _collect_positive(series: Mapping[str, Sequence[Optional[float]]]) -> List[float]:
    vals: List[float] = []
    for row in series.values():
        for v in row:
            if v is not None and math.isfinite(v) and v > 0:
                vals.append(float(v))
    return vals


def _heat_t(v: Optional[float], lo: float, hi: float) -> Optional[float]:
    if v is None or not math.isfinite(v) or v <= 0 or hi <= lo:
        return None
    t = (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return max(0.0, min(1.0, t))


def _heat_css(t: Optional[float]) -> Optional[str]:
    if t is None:
        return None
    if t <= 0.5:
        u = t / 0.5
        r = int(31 + (232 - 31) * u)
        g = int(138 + (184 - 138) * u)
        b = int(101 + (32 - 101) * u)
    else:
        u = (t - 0.5) / 0.5
        r = int(232 + (198 - 232) * u)
        g = int(184 + (40 - 184) * u)
        b = int(32 + (40 - 32) * u)
    return f"rgba({r},{g},{b},0.45)"


def _style(method: str, index: int) -> Dict[str, Any]:
    color = method_color(method, index)
    mk = method_marker(method, index)
    ls = method_linestyle(method, index)
    return {
        "name": method_legend(method),
        "color": color,
        "plotly_symbol": _MPL_TO_PLOTLY.get(mk, "circle-open"),
        "dash": _mpl_dash_to_plotly(ls),
    }


def _rebuild_index(out_dir: Path) -> None:
    links = []
    for p in sorted(out_dir.glob("sweep_*.html")):
        stem = p.stem
        title = _TITLES.get(stem, (stem, ""))[0]
        links.append(
            f'<li><a href="{html_lib.escape(p.name)}">'
            f"{html_lib.escape(title)}</a></li>"
        )
    (out_dir / "index.html").write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>Sweep interactive plots</title>"
        "<style>body{font-family:IBM Plex Sans,Segoe UI,sans-serif;"
        "max-width:720px;margin:40px auto;padding:0 20px;line-height:1.45}"
        "</style></head><body>"
        "<h1>Interactive sweep plots</h1>"
        "<p>Plotly HTML with thesis colours/markers, focus filters "
        "(all / coupled / baselines), reading notes, and green→red table heatmaps."
        "</p><ul>\n"
        + "\n".join(links)
        + "\n</ul></body></html>\n",
        encoding="utf-8",
    )


def export_sweep_interactive_html(
    results_json: str | Path,
    *,
    out_dir: Optional[str | Path] = None,
) -> Optional[Path]:
    """
    Write ``tests/output/interactive/<stem>.html`` from a sweep checkpoint.

    Returns the HTML path, or ``None`` if the JSON is missing / unusable.
    """
    path = Path(results_json)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    values = list(payload.get("sweep_values") or [])
    methods = list(payload.get("methods") or [])
    errors = payload.get("errors") or {}
    times = payload.get("times") or {}
    if not values or not methods or not errors:
        return None

    # Legend / table order: BW → Uncoupled → combos → JPT
    from tests.common.sweep_common import ordered_sweep_methods
    methods = list(ordered_sweep_methods(methods))

    stem = path.stem
    title, axis_desc = _TITLES.get(
        stem,
        (
            payload.get("sweep_name") or stem,
            payload.get("param_name")
            or (payload.get("plot") or {}).get("xlabel")
            or "x",
        ),
    )
    plot_cfg = payload.get("plot") or {}
    log_x = bool(plot_cfg.get("log_x", False))
    # Strip TeX from axis labels for HTML.
    axis_plain = (
        str(axis_desc)
        .replace("$", "")
        .replace("\\varepsilon", "ε")
        .replace("\\mathrm{sig}", "sig")
        .replace("\\sigma_n^2", "σ_n²")
        .replace("\\sigma_{sig}^2", "σ_sig²")
    )
    cats = [_fmt_cat(v) for v in values]
    # Numeric x for log axes (category strings force linear/categorical).
    # Non-finite / "inf" (clean SNR=∞) → one geometric step past max finite.
    if log_x:
        from tests.common.sweep_common import _finite_x_for_plot
        x_plot = [float(x) for x in _finite_x_for_plot(values)]
    else:
        x_plot = cats
    # Drop non-positive centers on log-x (e.g. noise ratio 0).
    if log_x:
        keep = [i for i, x in enumerate(x_plot) if isinstance(x, (int, float)) and x > 0]
        if len(keep) != len(x_plot):
            x_plot = [x_plot[i] for i in keep]
            values_kept = [values[i] for i in keep]
            cats = [_fmt_cat(v) for v in values_kept]
        else:
            values_kept = values
            keep = list(range(len(values)))
    else:
        values_kept = values
        keep = list(range(len(values)))

    err = {
        m: [_median(errors[m][i]) for i in keep]
        for m in methods
        if m in errors and len(errors[m]) >= len(values)
    }
    tim = {
        m: [_median(times[m][i]) for i in keep]
        for m in methods
        if m in times and len(times[m]) >= len(values)
    }
    jpt_rows = payload.get("jpt_times")
    if jpt_rows and len(jpt_rows) >= len(values):
        tim[JPT_METHOD] = [_median(jpt_rows[i]) for i in keep]

    if not err:
        return None

    styles = {m: _style(m, i) for i, m in enumerate(err.keys())}
    for i, m in enumerate(tim.keys()):
        if m not in styles:
            styles[m] = _style(m, len(styles) + i)

    ew = _winners(err)
    tw = _winners(tim, exclude=(JPT_METHOD,))
    err_vals = _collect_positive(err)
    time_vals = _collect_positive(tim)
    err_lo, err_hi = (min(err_vals), max(err_vals)) if err_vals else (1e-4, 1.0)
    time_lo, time_hi = (min(time_vals), max(time_vals)) if time_vals else (1e-3, 1.0)
    if err_hi <= err_lo:
        err_hi = err_lo * 10
    if time_hi <= time_lo:
        time_hi = time_lo * 10

    meta = payload.get("meta") or {}
    base = meta.get("base_config") or {}
    n = meta.get("n_trials")
    banner = ", ".join(
        f"{k}={base[k]}"
        for k in ("K", "D", "N", "m", "epsilon", "emission_spread")
        if k in base
    )

    def plotly_traces(series: Mapping[str, Sequence[Optional[float]]]):
        out = []
        for m, ys in series.items():
            st = styles[m]
            y = [
                None if (v is None or not math.isfinite(v) or v <= 0) else v
                for v in ys
            ]
            out.append(
                {
                    "x": x_plot,
                    "y": y,
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": st["name"],
                    "legendgroup": m,
                    "meta": {"id": m, "focus": _focus_group(m)},
                    "line": {
                        "color": st["color"],
                        "width": 2.4,
                        "dash": st["dash"],
                    },
                    "marker": {
                        "symbol": st["plotly_symbol"],
                        "size": 9,
                        "color": st["color"],
                        "line": {"width": 1.6, "color": st["color"]},
                    },
                    "hovertemplate": "%{fullData.name}<br>%{x}: %{y}<extra></extra>",
                }
            )
        return out

    def table_html(
        series,
        wins,
        fmt,
        label,
        lo,
        hi,
        *,
        table_id: str,
        exclude_win=(),
    ) -> str:
        header = "".join(f"<th>{html_lib.escape(c)}</th>" for c in cats)
        body = []
        for m, ys in series.items():
            st = styles[m]
            focus = _focus_group(m)
            cells = [
                f'<td class="method"><span class="swatch" '
                f'style="border-color:{st["color"]}"></span>'
                f'{html_lib.escape(st["name"])}</td>'
            ]
            for i, v in enumerate(ys):
                bg = _heat_css(_heat_t(v, lo, hi))
                style = f' style="background:{bg}"' if bg else ""
                is_win = m in wins[i] and m not in exclude_win
                cls = " win" if is_win else ""
                star = "★ " if is_win else ""
                cells.append(f'<td class="heat{cls}"{style}>{star}{fmt(v)}</td>')
            body.append(
                f'<tr data-focus="{focus}" data-method="{html_lib.escape(m)}">'
                + "".join(cells)
                + "</tr>"
            )
        return (
            f'<section id="{html_lib.escape(table_id)}">'
            f"<h2>{html_lib.escape(label)}</h2>"
            '<p class="note">Cell colour: green = low (better) → red = high '
            "(worse), log-scaled within this table.</p>"
            '<div class="legend-bar" aria-hidden="true">'
            '<span>better</span><span class="bar"></span><span>worse</span></div>'
            '<div class="table-wrap"><table>'
            f"<thead><tr><th>{html_lib.escape(str(axis_plain))}</th>{header}</tr>"
            f"</thead><tbody>{''.join(body)}</tbody></table></div>"
            "</section>"
        )

    scale_note = "log₁₀ y"
    if log_x:
        scale_note = "log₁₀ x · log₁₀ y"
    xaxis_js = {
        "title": axis_plain,
        "gridcolor": "rgba(128,128,128,0.15)",
    }
    if log_x:
        xaxis_js["type"] = "log"
        xaxis_js["tickmode"] = "array"
        xaxis_js["tickvals"] = x_plot
        xaxis_js["ticktext"] = cats

    notes = _notes_html(stem)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html_lib.escape(str(title))}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#f7f7f5; --card:#fff; --text:#1a1a1a; --muted:#5c5c5c; --line:#e2e2de; --accent:#2e7d32; --pill:#ecece8; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#121212; --card:#1c1c1c; --text:#ececec; --muted:#a0a0a0; --line:#333; --accent:#81c784; --pill:#2a2a2a; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family:"IBM Plex Sans","Segoe UI",sans-serif; background:var(--bg); color:var(--text); padding:24px 28px 48px; }}
  h1 {{ font-size:1.6rem; margin:0 0 6px; }}
  h2 {{ font-size:1.15rem; margin:28px 0 8px; }}
  .sub {{ color:var(--muted); font-size:0.92rem; margin-bottom:12px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px 12px 4px; margin-bottom:18px; }}
  .plot {{ width:100%; height:480px; }}
  .table-wrap {{ overflow-x:auto; border:1px solid var(--line); border-radius:10px; }}
  table {{ border-collapse:collapse; width:100%; font-size:0.85rem; }}
  th, td {{ padding:6px 10px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }}
  th:first-child, td.method {{ text-align:left; font-weight:600; }}
  th {{ background:color-mix(in srgb, var(--card) 80%, var(--line)); position:sticky; top:0; }}
  td.heat.win {{ font-weight:800; box-shadow: inset 0 0 0 1.5px var(--accent); }}
  .swatch {{ display:inline-block; width:9px; height:9px; border-radius:9px; border:1.6px solid #888; margin-right:6px; vertical-align:-1px; background:transparent; }}
  .note {{ color:var(--muted); font-size:0.85rem; margin:4px 0 8px; }}
  .legend-bar {{ display:flex; align-items:center; gap:10px; font-size:0.8rem; color:var(--muted); margin-bottom:8px; }}
  .legend-bar .bar {{ flex:1; height:10px; border-radius:6px; max-width:220px; background: linear-gradient(90deg, #1F8A65, #E8B820, #C62828); }}
  .focus-bar {{ display:flex; flex-wrap:wrap; gap:8px; margin:10px 0 16px; }}
  .focus-bar button {{ font:inherit; font-size:0.9rem; padding:6px 12px; border-radius:999px; border:1px solid var(--line); background:var(--pill); color:var(--text); cursor:pointer; }}
  .focus-bar button[aria-pressed="true"] {{ background:var(--accent); color:#fff; border-color:transparent; }}
  .notes-box {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 18px 16px; margin:8px 0 22px; }}
  .notes-box h2 {{ margin-top:0; }}
  .notes-list {{ margin:8px 0 0; padding-left:1.2rem; line-height:1.45; }}
  .notes-list li {{ margin:0.45rem 0; }}
  tr[hidden] {{ display:none; }}
</style>
</head>
<body>
  <h1>{html_lib.escape(str(title))}</h1>
  <p class="sub">Source: <code>{html_lib.escape(str(path))}</code> · median · {n} trials/point · {html_lib.escape(banner)}</p>
  <p class="note">Hover · legend toggle · {scale_note} · thesis colours/markers · table heatmap green→red</p>
  <div class="focus-bar" role="group" aria-label="Method focus">
    <button type="button" data-focus="all" aria-pressed="true">All methods</button>
    <button type="button" data-focus="coupled" aria-pressed="false">Coupled only</button>
    <button type="button" data-focus="baselines" aria-pressed="false">Baselines</button>
  </div>
  {notes}
  <div class="card"><div id="err" class="plot"></div></div>
  <div class="card"><div id="time" class="plot"></div></div>
  {table_html(err, ew, _fmt_err, "Median error table", err_lo, err_hi, table_id="err-table")}
  {table_html(tim, tw, _fmt_time, "Median time table (seconds)", time_lo, time_hi, table_id="time-table", exclude_win=(JPT_METHOD,))}
<script>
const errTraces = {json.dumps(plotly_traces(err))};
const timeTraces = {json.dumps(plotly_traces(tim))};
const layoutBase = {{
  paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
  font:{{family:'IBM Plex Sans, Segoe UI, sans-serif', size:12}},
  margin:{{l:70,r:30,t:40,b:70}}, legend:{{orientation:'h', y:-0.22}},
  hovermode:'x unified',
  yaxis:{{type:'log', gridcolor:'rgba(128,128,128,0.25)', zeroline:false}},
  xaxis:{json.dumps(xaxis_js)},
}};
const plotOpts = {{responsive:true, displayModeBar:true}};

function visibleForFocus(meta, focus) {{
  if (!meta) return true;
  if (focus === 'all') return true;
  if (focus === 'baselines') return meta.focus === 'baseline';
  return meta.focus === 'coupled';
}}

function applyFocus(focus) {{
  document.querySelectorAll('.focus-bar button').forEach((btn) => {{
    btn.setAttribute('aria-pressed', btn.dataset.focus === focus ? 'true' : 'false');
  }});
  const errVis = errTraces.map((t) => visibleForFocus(t.meta, focus));
  const timeVis = timeTraces.map((t) => visibleForFocus(t.meta, focus));
  Plotly.restyle('err', {{visible: errVis}});
  Plotly.restyle('time', {{visible: timeVis}});
  document.querySelectorAll('tr[data-focus]').forEach((tr) => {{
    const g = tr.getAttribute('data-focus');
    const show = focus === 'all'
      || (focus === 'baselines' && g === 'baseline')
      || (focus === 'coupled' && g === 'coupled');
    tr.hidden = !show;
  }});
}}

Plotly.newPlot('err', errTraces, Object.assign({{}}, layoutBase, {{
  title:'Median HMM error ({scale_note})',
  yaxis: Object.assign({{}}, layoutBase.yaxis, {{title:'median error'}}),
}}), plotOpts);
Plotly.newPlot('time', timeTraces, Object.assign({{}}, layoutBase, {{
  title:'Median fit wall time ({scale_note})',
  yaxis: Object.assign({{}}, layoutBase.yaxis, {{title:'seconds'}}),
}}), plotOpts);

document.querySelectorAll('.focus-bar button').forEach((btn) => {{
  btn.addEventListener('click', () => applyFocus(btn.dataset.focus));
}});
</script>
</body>
</html>
"""

    dest_dir = Path(out_dir) if out_dir is not None else DEFAULT_INTERACTIVE_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"{stem}.html"
    out_path.write_text(page, encoding="utf-8")
    _rebuild_index(dest_dir)
    print(f"  Saved interactive HTML → {out_path}")
    return out_path


def maybe_export_from_plot_path(save_path: Optional[str]) -> Optional[Path]:
    """
    If ``save_path`` looks like a sweep plot, export HTML from the sibling JSON.

    ``…/plots/sweeps/sweep_foo.pdf`` → ``…/data/sweeps/sweep_foo.json``
    """
    if not save_path:
        return None
    p = Path(save_path)
    stem = p.stem
    # strip style suffixes
    for suffix in ("_box", "_errorbar", "_time", "_band"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    candidates = [
        p.with_suffix(".json"),
        Path("tests/output/data/sweeps") / f"{stem}.json",
        p.parent.parent.parent / "data" / "sweeps" / f"{stem}.json",
    ]
    # plots/sweeps -> data/sweeps
    try:
        parts = list(p.parts)
        if "plots" in parts:
            i = parts.index("plots")
            alt = Path(*parts[:i], "data", "sweeps", f"{stem}.json")
            candidates.insert(0, alt)
    except Exception:
        pass
    for c in candidates:
        if c.is_file():
            return export_sweep_interactive_html(c)
    return None
