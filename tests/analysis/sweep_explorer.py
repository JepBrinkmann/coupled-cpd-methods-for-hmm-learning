"""
tests.analysis.sweep_explorer
-----------------------------
Streamlit browser for saved sweep JSON + per-trial fit NPZs.

Browse completed overnight / sweep runs: error curves, then drill into a
single trial's loss / T-Δ history and aligned T / O.

Launch::

    .venv/bin/streamlit run tests/analysis/sweep_explorer.py

Optional::

    SWEEP_OUTPUT=tests/output/sweeps .venv/bin/streamlit run tests/analysis/sweep_explorer.py
"""

from __future__ import annotations

import os
import runpy
import sys

# Bootstrap repo root on sys.path (same pattern as other tests.* modules).
_HERE = os.path.dirname(os.path.abspath(__file__))
runpy.run_path(os.path.join(_HERE, "..", "_bootstrap.py"))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from tests.analysis.sweep_catalog import (
    list_sweep_jsons,
    load_fit,
    load_sweep_run,
    storage_report,
    trials_available,
)
from tests.common.sweep_common import CP_METHODS, default_output_dir


from hmm_lib.utils.plot.style import method_color, method_marker, method_palette


st.set_page_config(
    page_title="HMM sweep explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _palette() -> dict[str, str]:
    return method_palette()


def _format_value(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(f) >= 1000 or (0 < abs(f) < 1e-2):
        return f"{f:.4g}"
    return f"{f:.4f}"


def main() -> None:
    st.title("HMM sweep explorer")
    st.caption(
        "Browse saved sweep checkpoints (JSON) and per-trial fit artifacts "
        "(NPZ: loss / T-Δ histories, aligned T & O). "
        "Live parameter playground comes next."
    )

    root = os.environ.get("SWEEP_OUTPUT") or default_output_dir("sweeps")
    paths = list_sweep_jsons(root)
    report = storage_report(root)

    with st.sidebar:
        st.header("Data")
        st.write(f"`{root}`")
        st.metric("Sweeps", report["n_sweeps"])
        st.metric("Fit NPZs", f"{report['n_npz']:,}")
        st.metric("Disk", f"{report['total_mb']:.1f} MB")
        if not paths:
            st.warning("No `sweep_*.json` files yet. Run a sweep or overnight first.")
            return
        labels = [os.path.basename(p) for p in paths]
        choice = st.selectbox("Sweep JSON", labels, index=0)
        path = paths[labels.index(choice)]

    run = load_sweep_run(path)
    meta_cfg = run.meta.get("base_config") or run.meta

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Param", run.param_name)
    c2.metric("Points", len(run.sweep_values))
    c3.metric("Trials done", run.n_trials_completed)
    c4.metric("m", meta_cfg.get("m", "—"))

    with st.expander("Run meta", expanded=False):
        st.json({
            "sweep_name": run.name,
            "fits_dir": run.fits_dir,
            "methods": list(run.methods),
            "meta": run.meta,
        })

    tab_curve, tab_trial, tab_future = st.tabs([
        "Error vs axis",
        "Trial drill-down",
        "Live playground (soon)",
    ])

    methods = [m for m in run.methods if m in run.summary]
    pal = _palette()
    x = np.asarray(run.sweep_values, dtype=float)

    with tab_curve:
        st.subheader(f"Mean ± std total error vs {run.param_name}")
        log_x = bool(run.plot.get("log_x", False))
        log_y = bool(run.plot.get("log_y", True))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for m in methods:
            s = run.summary[m]
            mean = np.asarray(s["mean"], dtype=float)
            std = np.asarray(s["std"], dtype=float)
            # Skip all-NaN early checkpoints
            mask = np.isfinite(mean)
            if not np.any(mask):
                continue
            color = pal.get(m, method_color(m))
            marker = method_marker(m)
            ax.errorbar(
                x[mask], mean[mask], yerr=std[mask],
                fmt="-" + marker, ms=5.5, lw=1.6, color=color, label=m,
                capsize=2, mec="white", mew=0.7, mfc=color,
            )
        ax.set_xlabel(run.plot.get("xlabel") or run.param_name)
        ax.set_ylabel("Total HMM error")
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        title = run.plot.get("title") or run.name
        ax.set_title(title)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Compact table of means
        rows = []
        for i, v in enumerate(run.sweep_values):
            row = {run.param_name: _format_value(v)}
            for m in methods:
                mu = float(run.summary[m]["mean"][i])
                sd = float(run.summary[m]["std"][i])
                if np.isfinite(mu):
                    row[m] = f"{mu:.4f} ± {sd:.4f}"
                else:
                    row[m] = "—"
            rows.append(row)
        st.dataframe(rows, use_container_width=True, hide_index=True)

    with tab_trial:
        st.subheader("Per-trial convergence & parameters")
        if not os.path.isdir(run.fits_dir):
            st.info(
                "No fit NPZ directory yet for this sweep. "
                "Newer runs write artifacts under "
                f"`{os.path.basename(run.fits_dir)}/`."
            )
        else:
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                vi = st.selectbox(
                    "Sweep point",
                    options=list(range(len(run.sweep_values))),
                    format_func=lambda i: (
                        f"[{i}] {_format_value(run.sweep_values[i])}"
                    ),
                )
            method = col_b.selectbox(
                "Method",
                options=[m for m in methods if m in CP_METHODS or m in methods],
            )
            avail = trials_available(run, vi, method)
            if not avail:
                st.warning(
                    f"No NPZ for value_idx={vi}, method={method}. "
                    "Only trials completed after fit-artifact support have dumps."
                )
            else:
                ti = col_c.selectbox("Trial", avail)
                fit = load_fit(run, vi, ti, method)
                if fit is None:
                    st.error("Failed to load NPZ.")
                else:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("total err", f"{fit['total_err']:.4f}")
                    m2.metric("T err", f"{fit['T_err']:.4f}")
                    m3.metric("O err", f"{fit['O_err']:.4f}")
                    m4.metric("iters", int(fit["n_iter"]))

                    fig2, axes = plt.subplots(1, 2, figsize=(10, 3.6))
                    loss = np.asarray(fit.get("loss_history", []), dtype=float)
                    td = np.asarray(fit.get("T_delta_history", []), dtype=float)
                    if loss.size:
                        axes[0].semilogy(np.arange(1, loss.size + 1), loss,
                                         color=method_color(method), lw=1.4,
                                         marker=method_marker(method), ms=3,
                                         markevery=max(loss.size // 20, 1))
                    axes[0].set_title("Loss history")
                    axes[0].set_xlabel("iteration")
                    axes[0].set_ylabel("loss")
                    axes[0].grid(True, alpha=0.3)
                    if td.size:
                        axes[1].semilogy(np.arange(1, td.size + 1), td,
                                         color=method_color(method), lw=1.4,
                                         marker=method_marker(method), ms=3,
                                         markevery=max(td.size // 20, 1))
                    axes[1].set_title(r"$T$ Δ history  $\|T-T_{\mathrm{prev}}\|_F$")
                    axes[1].set_xlabel("iteration")
                    axes[1].set_ylabel("Δ")
                    axes[1].grid(True, alpha=0.3)
                    fig2.tight_layout()
                    st.pyplot(fig2)
                    plt.close(fig2)

                    if "T" in fit:
                        fig3, ax3 = plt.subplots(figsize=(3.8, 3.2))
                        im = ax3.imshow(fit["T"], cmap="viridis", aspect="equal")
                        ax3.set_title("Aligned T")
                        ax3.set_xlabel("from")
                        ax3.set_ylabel("to")
                        fig3.colorbar(im, ax=ax3, fraction=0.046)
                        fig3.tight_layout()
                        st.pyplot(fig3)
                        plt.close(fig3)

                    if fit.get("O"):
                        ch = st.slider(
                            "Emission channel",
                            0, len(fit["O"]) - 1, 0,
                        )
                        fig4, ax4 = plt.subplots(figsize=(5.5, 3.2))
                        im = ax4.imshow(
                            fit["O"][ch], cmap="magma", aspect="auto",
                        )
                        ax4.set_title(f"Aligned O[{ch}]  (D × K)")
                        ax4.set_xlabel("state")
                        ax4.set_ylabel("symbol")
                        fig4.colorbar(im, ax=ax4, fraction=0.046)
                        fig4.tight_layout()
                        st.pyplot(fig4)
                        plt.close(fig4)

    with tab_future:
        st.markdown(
            """
### Planned: live parameter playground

Pick any combination of generative / observation knobs and run a single
comparison of Uncoupled / Coupled / PINV_BCD / Structured (and friends):

| Group | Knobs |
| --- | --- |
| Markov | `K`, `ε`, sample length `m` |
| Emissions | alphabet `D`, `emission_spread`, continuous `σ_sig` |
| Noise | additive `σ_n` / variance ratio (continuous→bin) |
| Channels | `N` |
| Solver | `max_iter`, `λ_T`, Structured `α` |

Results would use the same NPZ schema as overnight sweeps, so this browser
stays the front-end. Overnight / JSON sweeps remain the bulk data source.
            """
        )
        st.code(
            "python -m tests.sweeps.sweep_noise --resume\n"
            ".venv/bin/streamlit run tests/analysis/sweep_explorer.py",
            language="bash",
        )


if __name__ == "__main__":
    # Allow `python -m tests.analysis.sweep_explorer` to print a hint;
    # Streamlit must be launched via `streamlit run`.
    if "streamlit" in sys.modules and hasattr(st, "runtime"):
        main()
    else:
        # When executed under streamlit, __name__ is still __main__ but
        # streamlit injects runtime — call main unconditionally for
        # `streamlit run`.
        main()
