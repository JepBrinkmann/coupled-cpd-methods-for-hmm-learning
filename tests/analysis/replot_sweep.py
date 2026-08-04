"""
tests.analysis.replot_sweep
---------------------------
Replot a sweep from its per-trial JSON checkpoint (no refitting).

Usage::

    python -m tests.analysis.replot_sweep tests/output/sweeps/sweep_noise.json
    python -m tests.analysis.replot_sweep tests/output/sweeps/sweep_noise.json \\
        --style band --output tests/output/sweeps/sweep_noise_band.png
"""

from __future__ import annotations

import argparse
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from tests.common.sweep_common import (
    configure_matplotlib,
    load_sweep_results,
    plot_methods_from_summary,
    plot_sweep,
    print_sweep_table,
    DEFAULT_PERM_BRUTE_MAX_K,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_json", type=str, help="Path to sweep_*.json")
    p.add_argument(
        "--style", choices=["errorbar", "band", "box", "both"], default=None,
        help="Override plot style stored in the JSON (default: JSON or errorbar).",
    )
    p.add_argument(
        "--output", type=str, default=None,
        help="Override PNG path (default: plot.save_path in JSON, else alongside JSON).",
    )
    p.add_argument("--title", type=str, default=None)
    p.add_argument("--xlabel", type=str, default=None)
    p.add_argument("--log-x", action="store_true",
                   help="Force log x-axis (overrides JSON plot.log_x).")
    p.add_argument("--linear-x", action="store_true",
                   help="Force linear x-axis (overrides JSON plot.log_x).")
    p.add_argument("--no-log-y", action="store_true")
    p.add_argument("--table", action="store_true", help="Print mean±std table.")
    p.add_argument(
        "--no-restore-bw", action="store_true",
        help="Do not re-inject methods from companion *_fits/ NPZs "
             "(legacy flag name; disables full fits restore).",
    )
    p.add_argument(
        "--no-restore-fits", action="store_true",
        help="Do not re-inject any methods from companion *_fits/ NPZs.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    restore = not (args.no_restore_bw or args.no_restore_fits)
    values, summary, payload = load_sweep_results(
        args.results_json,
        restore_bw=restore,
        restore_fits=restore,
    )
    plot = dict(payload.get("plot") or {})
    methods = plot_methods_from_summary(summary, payload=payload)

    if args.table:
        print_sweep_table(
            payload.get("param_name") or payload.get("sweep_name") or "x",
            values, summary, methods=methods,
        )

    xlabel = args.xlabel or plot.get("xlabel") or (
        payload.get("param_name") or "sweep value"
    )
    title = args.title or plot.get("title") or (
        f"{payload.get('sweep_name', 'sweep')}  "
        f"(from {os.path.basename(args.results_json)})"
    )
    # Default to error bars (mean±std), matching the runtime panel — never
    # fall back to shaded bands unless the user explicitly asks.
    style = args.style or "errorbar"
    if args.log_x and args.linear_x:
        raise SystemExit("Pass at most one of --log-x / --linear-x")
    if args.log_x:
        log_x = True
    elif args.linear_x:
        log_x = False
    else:
        log_x = bool(plot.get("log_x", False))
    log_y = False if args.no_log_y else bool(plot.get("log_y", True))

    save_path = args.output or plot.get("save_path")
    if not save_path:
        base, _ = os.path.splitext(args.results_json)
        save_path = base + ".png"

    param = payload.get("param_name") or payload.get("sweep_name") or ""
    if "annotate_perm_switch" in plot:
        annotate_perm = bool(plot["annotate_perm_switch"])
    else:
        # States sweep uses auto brute→QAP switch; annotate when replotted.
        annotate_perm = str(param).upper() in {"K", "STATES"} or (
            "states" in os.path.basename(args.results_json).lower()
        )
    perm_k = int(plot.get("perm_brute_max_K", DEFAULT_PERM_BRUTE_MAX_K))

    plot_sweep(
        values, summary,
        xlabel=xlabel,
        title=title,
        save_path=save_path,
        log_x=log_x,
        log_y=log_y,
        style=style,
        methods=methods,
        annotate_perm_switch=annotate_perm,
        perm_brute_max_K=perm_k,
    )
    print(f"Wrote {save_path}  (log_x={log_x})")


if __name__ == "__main__":
    main()
