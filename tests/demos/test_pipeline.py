"""
tests.demos.test_pipeline
----------------------
End-to-end smoke test and demo for hmm_lib.

Runs all solvers on the same synthetic data, prints a comparison table,
and generates diagnostic plots.

Usage:
    python tests/demos/test_pipeline.py --save
    python tests/demos/test_pipeline.py --emission-spread 1.0 --hard-lambda-T 0.1
    python tests/demos/test_pipeline.py --save --hard-warm-start

Plot windows use QtAgg (via PyQt6). Install dependencies with pip install -r requirements.txt.
If no GUI backend is available, plots are saved to tests/output/ and opened with
your system's image viewer.
"""

import subprocess
import sys
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))


def _smoke_test_backend() -> None:
    """Raise if the selected backend cannot create a figure."""
    import matplotlib.pyplot as _plt

    fig, _ = _plt.subplots()
    _plt.close(fig)


def _configure_matplotlib(interactive: bool) -> str:
    """Pick a GUI backend so plt.show() opens windows (like MATLAB)."""
    import matplotlib

    if not interactive:
        matplotlib.use("Agg", force=True)
        return "Agg"

    env_backend = os.environ.get("MPLBACKEND", "").strip()
    if env_backend and env_backend.lower() not in ("agg", ""):
        try:
            matplotlib.use(env_backend, force=True)
            _smoke_test_backend()
            return matplotlib.get_backend()
        except Exception:
            pass

    os.environ.pop("MPLBACKEND", None)
    # Prefer Qt over Tk: Homebrew/Linuxbrew Python often lacks _tkinter.
    for name in ("QtAgg", "Qt5Agg", "TkAgg", "GTK4Agg", "GTK3Agg", "WXAgg"):
        try:
            matplotlib.use(name, force=True)
            _smoke_test_backend()
            return matplotlib.get_backend()
        except Exception:
            continue

    matplotlib.use("Agg", force=True)
    print(
        "Warning: no interactive matplotlib backend available.\n"
        "  Install GUI support:  pip install pyqt6\n"
        "  Or save plots only:   python tests/demos/test_pipeline.py --save"
    )
    return "Agg"


def _open_saved_plots(plot_dir: str) -> None:
    """Open saved PNGs with the system default viewer (Linux/macOS)."""
    if not plot_dir or not os.path.isdir(plot_dir):
        return
    paths = sorted(
        os.path.join(plot_dir, f)
        for f in os.listdir(plot_dir)
        if f.endswith(".png")
    )
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    for path in paths:
        try:
            subprocess.Popen(
                [opener, path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            print(f"  Saved: {path}")
            return


_MATPLOTLIB_BACKEND = None
if __name__ == "__main__":
    _MATPLOTLIB_BACKEND = _configure_matplotlib("--save" not in sys.argv)

import numpy as np
import matplotlib.pyplot as plt

from hmm_lib import HMM, sample_hmm, make_jpt
from hmm_lib.core.hmm import sample_hmm_fast
from hmm_lib.solvers import UncoupledCPD, CoupledCPD, HardCoupledCPD, StructuredHardCoupledCPD, BaumWelch
from hmm_lib.utils import (
    hmm_error,
    jpt_error,
    spectral_gap,
    mixing_time,
    effective_sample_size,
    jpt_error_bound_expected,
    jpt_error_bound_highprob,
    required_samples,
    summary_stats,
)
from hmm_lib.utils.permutation import align_fit_result_to_ground_truth
from hmm_lib.utils.plotting import (
    plot_hmm,
    plot_hmm_comparison,
    plot_convergence_multi,
    plot_benchmark_summary,
    plot_jpt_unfold_comparison,
    plot_emission_overlap,
)


def header(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def _plot_path(plot_dir, name):
    if plot_dir is None:
        return None
    os.makedirs(plot_dir, exist_ok=True)
    return os.path.join(plot_dir, name)


def _convergence_histories(results):
    """||T - T_prev||_F per iteration for CPD solvers (exclude BaumWelch)."""
    cpd_methods = {"Uncoupled", "Coupled", "HardCoupled", "StructuredHardCoupled"}
    return {
        name: res.T_delta_history
        for name, res in results.items()
        if name in cpd_methods and res.T_delta_history
    }


def _jpt_loss_histories(results):
    """sum_n ||P^(n) - P_est^(n)||_F per iteration for CPD solvers."""
    cpd_methods = {"Uncoupled", "Coupled", "HardCoupled", "StructuredHardCoupled"}
    return {
        name: res.loss_history
        for name, res in results.items()
        if name in cpd_methods and res.loss_history
    }


def _remove_stale_best_fit_plots(plot_dir: str) -> None:
    """Drop old 07_best_fit_*.png so only the current best-method plot remains."""
    if not plot_dir or not os.path.isdir(plot_dir):
        return
    for name in os.listdir(plot_dir):
        if name.startswith("07_best_fit_") and name.endswith(".png"):
            try:
                os.remove(os.path.join(plot_dir, name))
            except OSError:
                pass


def _align_for_evaluation(result, hmm, label: str):
    """
    Ground-truth alignment for error checking / plots only.

    Finds one shared emission permutation vs the true HMM and applies it to
    T (both axes), all O[n] (columns), and pi.
    """
    aligned = align_fit_result_to_ground_truth(result, hmm, method="brute")
    err_before = hmm_error(hmm, result)["total"]
    err_after = hmm_error(hmm, aligned)["total"]
    if err_after < err_before - 1e-6:
        print(f"    GT emission align ({label}): "
              f"total error {err_before:.4f} -> {err_after:.4f}")
    return aligned


def _build_eval_results(results_fit, hmm):
    """Raw solver outputs -> evaluation copies (GT emission-aligned)."""
    eval_methods = {"Uncoupled", "Coupled", "HardCoupled", "StructuredHardCoupled", "BaumWelch"}
    results_eval = {}
    for name, res in results_fit.items():
        if name in eval_methods:
            results_eval[name] = _align_for_evaluation(res, hmm, name)
        else:
            results_eval[name] = res
    return results_eval


def run_demo(
    K=4, D=15, N=3,
    m=20_000,
    m_baum_welch=50_000,
    epsilon=0.1,
    emission_spread=1.0,
    seed=42,
    show_plots=True,
    save_plots=False,
    plot_dir=None,
    hard_lambda_T=0.0,
    hard_init="random",
    hard_init_epsilon=0.1,
    hard_warm_start=False,
    perm_method=None,
    align_signal="T",
):
    global _MATPLOTLIB_BACKEND
    if show_plots and _MATPLOTLIB_BACKEND is None:
        _MATPLOTLIB_BACKEND = _configure_matplotlib(True)

    rng = np.random.default_rng(seed)
    backend = (plt.get_backend() or "").lower()
    use_viewer_fallback = show_plots and "agg" in backend
    if use_viewer_fallback and not save_plots:
        save_plots = True
        if plot_dir is None:
            plot_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), "output", "demos",
            )
        print(
            "\n  No GUI backend — saving plots and opening with your image viewer."
        )
    if save_plots and plot_dir is None:
        plot_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "output", "demos",
        )
    show = False  # defer display until all figures are built

    # ------------------------------------------------------------------
    header("1. Generate random HMM")
    # ------------------------------------------------------------------
    hmm = HMM.random(
        K=K, D=D, N=N, epsilon=epsilon,
        emission_spread=emission_spread, rng=rng,
    )
    print(hmm)
    print(f"  pi           : {np.array2string(hmm.pi, precision=3, floatmode='fixed')}")
    print(f"  Spectral gap : {spectral_gap(hmm.T):.4f}")
    print(f"  Mixing time  : {mixing_time(hmm.T):.1f} steps")
    print(f"  Eff. samples : {effective_sample_size(m, hmm.T):.0f} (from m={m})")

    stats = summary_stats(hmm)
    print(f"  Emission overlap (mean): {stats['emission_overlap_mean']:.4f}")

    # ------------------------------------------------------------------
    header("2. Sample data and build JPTs")
    # ------------------------------------------------------------------
    if m >= 100_000:
        data = sample_hmm_fast(hmm, m=m, rng=rng)
    else:
        data = sample_hmm(hmm, m=m, rng=rng)
    print(f"  Sampled {m} observations per channel")

    jpts = make_jpt(data, D=D)
    print(f"  Built {N} JPTs, each shape {jpts[0].shape}")

    P_true = hmm.true_jpt(n=0)
    P_emp = jpts[0]
    abs_err = jpt_error(P_true, P_emp, relative=False)
    rel_err = jpt_error(P_true, P_emp, relative=True)
    print(f"\n  JPT error (channel 0):")
    print(f"    Absolute  : {abs_err:.4e}")
    print(f"    Relative  : {rel_err:.4e}")
    print(f"    Emp max/mean ratio: {P_emp.max() / max(P_emp.mean(), 1e-15):.2f}")
    print(f"    True max/mean ratio: {P_true.max() / max(P_true.mean(), 1e-15):.2f}")

    bound_exp = jpt_error_bound_expected(m, D, hmm.T)
    bound_hp = jpt_error_bound_highprob(m, D, hmm.T, confidence=0.95)
    print(f"\n  Theoretical bounds on ||P^m - P^inf||_F:")
    print(f"    Expected (LPW)       : {bound_exp:.4e}")
    print(f"    High-prob 95% (Paulin): {bound_hp:.4e}")

    m_req = required_samples(D, hmm.T, target_error=abs_err * 0.1)
    print(f"\n  Samples needed to reduce abs error by 10x: ~{m_req:.2e}")

    # ------------------------------------------------------------------
    header("3. Fit all solvers")
    # ------------------------------------------------------------------
    results_fit = {}

    print("\n  [UncoupledCPD]")
    solver_u = UncoupledCPD(K=K, max_iter=500, rng=np.random.default_rng(seed))
    r_u = solver_u.fit(jpts)
    results_fit["Uncoupled"] = r_u
    print(f"    Time: {r_u.elapsed_s:.2f}s, iters: {r_u.n_iter}  "
          f"(T = mean of T-aligned per-channel estimates)")

    print("\n  [CoupledCPD]")
    solver_c = CoupledCPD(
        K=K, alpha=0.05, rho=0.85, max_iter=500,
        rng=np.random.default_rng(seed), verbose=False,
    )
    r_c = solver_c.fit(jpts)
    results_fit["Coupled"] = r_c
    print(f"    Time: {r_c.elapsed_s:.2f}s, iters: {r_c.n_iter}")

    print("\n  [HardCoupledCPD]")
    if perm_method is None:
        perm_method = "brute" if K <= 6 else "hungarian"
    ws = "Coupled warm-start" if hard_warm_start else "cold start"
    solver_h = HardCoupledCPD(
        K=K, max_iter=500,
        rng=np.random.default_rng(seed), verbose=False,
        warm_start=r_c if hard_warm_start else None,
        init=hard_init, init_epsilon=hard_init_epsilon,
        lambda_T=hard_lambda_T,
        perm_method=perm_method,
        align_signal=align_signal,
    )
    r_h = solver_h.fit(jpts)
    results_fit["HardCoupled"] = r_h
    print(f"    Time: {r_h.elapsed_s:.2f}s, iters: {r_h.n_iter}  "
          f"({ws}, init={hard_init} eps={hard_init_epsilon} "
          f"lambda_T={hard_lambda_T}, align={align_signal}, perm={perm_method})")

    print("\n  [StructuredHardCoupledCPD]")
    solver_sh = StructuredHardCoupledCPD(
        K=K, max_iter=500,
        rng=np.random.default_rng(seed), verbose=False,
        warm_start=r_c if hard_warm_start else None,
        init=hard_init, init_epsilon=hard_init_epsilon,
        lambda_T=0.0,
        perm_method=perm_method,
        align_signal=align_signal,
    )
    r_sh = solver_sh.fit(jpts)
    results_fit["StructuredHardCoupled"] = r_sh
    print(f"    Time: {r_sh.elapsed_s:.2f}s, iters: {r_sh.n_iter}  "
          f"({ws}, init={hard_init} eps={hard_init_epsilon} "
          f"lambda_T=0, align={align_signal}, perm={perm_method})")

    print("\n  [BaumWelch]")
    if m_baum_welch is not None and m_baum_welch <= 0:
        print("    Skipped (--m-baum-welch 0)")
    else:
        m_bw = m if m_baum_welch is None else min(m_baum_welch, m)
        if m_bw < m:
            print(f"    Using {m_bw:,} of {m:,} samples (set m_baum_welch to change)")
        solver_bw = BaumWelch(
            K=K, max_iter=500,
            rng=np.random.default_rng(seed), verbose=False,
        )
        r_bw = solver_bw.fit(data, D=D, max_samples=m_bw if m_bw < m else None)
        results_fit["BaumWelch"] = r_bw
        print(f"    Time: {r_bw.elapsed_s:.2f}s, iters: {r_bw.n_iter}")

    # Ground-truth emission alignment (one shared perm) for evaluation/plots only
    print("\n  Aligning Uncoupled/Coupled to ground truth for evaluation ...")
    results = _build_eval_results(results_fit, hmm)

    # ------------------------------------------------------------------
    header("4. Error comparison")
    # ------------------------------------------------------------------
    error_dicts = {}
    print(f"\n  {'Method':<14} {'C(T,T_hat)':<14} {'C(O,O_hat)':<14} {'Total':<12}")
    print("  " + "-" * 54)
    for name, res in results.items():
        err = hmm_error(hmm, res)
        error_dicts[name] = err
        print(f"  {name:<14} {err['T']:<14.4f} {err['O']:<14.4f} {err['total']:<12.4f}")

    # ------------------------------------------------------------------
    header("5. Bounds summary")
    # ------------------------------------------------------------------
    for target_err in [1e-2, 1e-3, 5e-4]:
        m_exp = required_samples(D, hmm.T, target_err, method="expected")
        m_hp = required_samples(D, hmm.T, target_err, method="highprob")
        print(f"  Target ||error||_F = {target_err:.0e}: "
              f"m_expected >= {m_exp:.1e},  m_highprob >= {m_hp:.1e}")

    # ------------------------------------------------------------------
    header("6. Visualisations")
    # ------------------------------------------------------------------
    times = {name: res.elapsed_s for name, res in results.items()}
    best_name, best_res = min(
        results.items(), key=lambda item: error_dicts[item[0]]["total"]
    )

    print(f"  Generating plots (best method: {best_name})...")
    if save_plots:
        print(f"  Saving figures to {plot_dir}/")

    plot_hmm(
        hmm,
        title="True HMM Parameters",
        show=show,
        save_path=_plot_path(plot_dir, "01_true_hmm.png") if save_plots else None,
    )
    plot_emission_overlap(
        hmm,
        channel=0,
        show=show,
        save_path=_plot_path(plot_dir, "02_emission_overlap.png") if save_plots else None,
    )
    plot_jpt_unfold_comparison(
        P_true, P_emp,
        mode=1,
        title="JPT Unfolding: True vs Empirical (channel 0)",
        show=show,
        save_path=_plot_path(plot_dir, "03_jpt_unfoldings.png") if save_plots else None,
    )

    histories = _convergence_histories(results_fit)
    if histories:
        plot_convergence_multi(
            histories,
            ylabel=r"$\|T - T_{\mathrm{prev}}\|_F$",
            title="HMM Parameter Convergence (transition matrix)",
            show=show,
            save_path=_plot_path(plot_dir, "05_convergence.png") if save_plots else None,
        )

    jpt_histories = _jpt_loss_histories(results_fit)
    if jpt_histories:
        plot_convergence_multi(
            jpt_histories,
            ylabel=r"$\sum_n \|P^{(n)} - \hat{P}^{(n)}\|_F$",
            title=r"JPT Reconstruction Loss (empirical $P$ vs CPD-reconstructed $\hat{P}$)",
            show=show,
            save_path=_plot_path(plot_dir, "05b_convergence_jpt.png") if save_plots else None,
        )

    plot_benchmark_summary(
        error_dicts,
        times,
        title="Solver Benchmark Summary",
        show=show,
        save_path=_plot_path(plot_dir, "06_benchmark_summary.png") if save_plots else None,
    )

    if save_plots:
        _remove_stale_best_fit_plots(plot_dir)

    plot_hmm_comparison(
        hmm,
        best_res,
        method_name=best_name,
        show=show,
        save_path=_plot_path(plot_dir, f"07_best_fit_{best_name.lower()}.png") if save_plots else None,
    )

    for name, res in results.items():
        plot_hmm_comparison(
            hmm,
            res,
            method_name=name,
            show=show,
            save_path=_plot_path(plot_dir, f"08_comparison_{name.lower()}.png") if save_plots else None,
        )
        if save_plots and name == best_name:
            # 07 and 08 for the best method must be identical (same eval result)
            p07 = _plot_path(plot_dir, f"07_best_fit_{name.lower()}.png")
            p08 = _plot_path(plot_dir, f"08_comparison_{name.lower()}.png")
            if p07 and p08 and os.path.isfile(p07) and os.path.isfile(p08):
                assert open(p07, "rb").read() == open(p08, "rb").read(), (
                    f"Plot mismatch: {p07} vs {p08}"
                )

    if show_plots:
        if use_viewer_fallback:
            print(f"\n  Opening saved plots from {plot_dir}/ ...")
            _open_saved_plots(plot_dir)
        elif "agg" in backend:
            print(
                "\n  Plots were not displayed (matplotlib backend is Agg). "
                "Run  pip install pyqt6  or pass --save."
            )
        else:
            print(f"\n  Showing plot windows (backend: {plt.get_backend()})...")
            plt.show()

    print("\nAll done.\n")


def _parse_cli_args() -> "argparse.Namespace":
    import argparse
    p = argparse.ArgumentParser(
        description="End-to-end smoke test / demo for hmm_lib",
    )
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("-m", "--m", type=int, default=1_000_000,
                   help="Number of observations per channel for JPT / CPD.")
    p.add_argument("--m-baum-welch", type=int, default=0,
                   help="Cap BaumWelch sample length (0 = skip BaumWelch).")
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=2.0,
                   help="Per-state emission concentration "
                        "(Dirichlet-like; smaller = more spread out).")
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--save", action="store_true",
                   help="Save plots to disk instead of opening windows.")
    p.add_argument("--hard-lambda-T", type=float, default=0.0,
                   dest="hard_lambda_T",
                   help="Tikhonov shrinkage toward I_K (λ_T) for HardCoupled and "
                        "StructuredHardCoupled.  Default 0 (no regularisation).")
    p.add_argument("--hard-warm-start", action="store_true",
                   help="Initialize HardCoupled and StructuredHardCoupled from "
                        "the Coupled fit (off by default).")
    p.add_argument("--hard-init",
                   choices=["identity_perturbed", "random"],
                   default="random",
                   help="Hard-coupled T/O init when not warm-started.  Default random.")
    p.add_argument("--hard-init-epsilon", type=float, default=0.1,
                   help="Identity-perturbation strength for hard-coupled "
                        "T init (default 0.1).")
    p.add_argument("--align-signal",
                   choices=["T", "pi"], default="T",
                   dest="align_signal",
                   help="HardCoupled / StructuredHardCoupled cross-channel "
                        "permutation signal: per-channel T ('T') or pi ('pi').")
    p.add_argument("--perm-method",
                   choices=["brute", "hungarian"], default=None,
                   dest="perm_method",
                   help="Internal cross-channel permutation search "
                        "(default: brute for K<=6, hungarian otherwise).")
    return p.parse_args()


if __name__ == "__main__":
    cli = _parse_cli_args()
    run_demo(
        K=cli.K, D=cli.D, N=cli.N, m=cli.m, m_baum_welch=cli.m_baum_welch,
        epsilon=cli.epsilon, emission_spread=cli.emission_spread,
        seed=cli.seed,
        show_plots=not cli.save,
        save_plots=cli.save,
        hard_lambda_T=cli.hard_lambda_T,
        hard_init=cli.hard_init,
        hard_init_epsilon=cli.hard_init_epsilon,
        hard_warm_start=cli.hard_warm_start,
        perm_method=cli.perm_method,
        align_signal=cli.align_signal,
    )
