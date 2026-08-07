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

Reuses ``tests/output/data/jpt_cache`` when ``(K,D,N,m,ε,spread,seed)`` match
(same as sweeps): temporal JPTs + sequences, plus a same-time ``M`` sidecar.
Fit checkpoints land under ``tests/output/data/demo_runs``; pass ``--resume``
after a crash to skip completed solvers. Prefer leaving the JPT cache on
(default); ``--no-jpt-cache`` disables problem reuse.

Plot windows use QtAgg (via PyQt6). Install dependencies with pip install -r requirements.txt.
If no GUI backend is available, plots are saved to tests/output/plots/demos/ and opened with
your system's image viewer.
"""

import subprocess
import sys
import os
import time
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

from hmm_lib.core.jpt import JPTBuilder, same_time_budget
from hmm_lib.solvers import UncoupledCPD, BaumWelch, STDecode
from hmm_lib.solvers.coupled.naming import method_legend
from hmm_lib.solvers.coupled.registry import make_named_solver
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
from hmm_lib.utils.matching.permutation import align_fit_result
from hmm_lib.utils.metrics import FitResult
from hmm_lib.utils.plot.figures import (
    plot_hmm,
    plot_hmm_comparison,
    plot_convergence_multi,
    plot_jpt_convergence_normalized,
    plot_benchmark_summary,
    plot_jpt_unfold_comparison,
    plot_emission_overlap,
)
from hmm_lib.utils.cpd.ops import (
    cpd_reconstruct_lambda,
)
from hmm_lib.utils.jpt.hmm_jpt import (
    hmm_to_cpd_factors,
    max_jpt_recon_discrepancy,
    normalized_jpt_mismatch,
    reconstruct_jpt_from_OTpi,
)
from tests.common.demo_checkpoint import (
    demo_run_dir,
    load_completed_fits,
    save_fit_result,
    write_run_meta,
)
from tests.common.jpt_cache import (
    cache_has_problem,
    cache_has_same_time,
    load_same_time,
    same_time_cache_path,
    save_same_time,
)
from tests.common.sweep_common import (
    add_jpt_cache_cli_args,
    jpt_cache_kwargs_from_args,
    make_problem,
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


def _is_bw(name: str) -> bool:
    return name.startswith("BW") or name == "BaumWelch"


def _convergence_histories(results):
    """||T - T_prev||_F per iteration for CPD solvers (exclude BaumWelch)."""
    return {
        name: res.T_delta_history
        for name, res in results.items()
        if not _is_bw(name) and res.T_delta_history
    }


def _perm_count_histories(results):
    """Non-identity channel permutations per iteration (coupled solvers only)."""
    return {
        name: res.perm_count_history
        for name, res in results.items()
        if not _is_bw(name) and res.perm_count_history
    }


def _reconstruct_jpts_from_fit(name, res):
    """Final JPT reconstruction via ``(O, T, pi)`` with ``[[pi; A, B, C]]``."""
    return [
        reconstruct_jpt_from_OTpi(O_n, res.T, res.pi) for O_n in res.O
    ]


def _reconstruct_jpts_cpd_from_fit(res):
    """Same tensor via explicit weighted CPD factors."""
    jpts = []
    for n in range(len(res.O)):
        A_n, B_n, C_n = hmm_to_cpd_factors(res.O[n], res.T, res.pi)
        jpts.append(cpd_reconstruct_lambda(A_n, B_n, C_n, res.pi))
    return jpts


def _jpt_recon_equivalence_check(res):
    """Verify OTpi and factor reconstructions yield the same JPT."""
    otpi = _reconstruct_jpts_from_fit("", res)
    cpd = _reconstruct_jpts_cpd_from_fit(res)
    return max_jpt_recon_discrepancy(otpi, cpd)


def _normalized_jpt_loss_histories(results, jpts_ref):
    """Normalized HMM JPT mismatch vs a reference tensor, per iteration."""
    histories = {}
    for name, res in results.items():
        if _is_bw(name) or not res.jpt_recon_history:
            continue
        histories[name] = [
            normalized_jpt_mismatch(jpts_ref, jpts_rec)
            for jpts_rec in res.jpt_recon_history
        ]
    return histories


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


def _remove_stale_comparison_plots(plot_dir: str, keep_methods) -> None:
    """Drop 08_comparison_*.png for methods not in the current run."""
    if not plot_dir or not os.path.isdir(plot_dir):
        return
    keep = {f"08_comparison_{m.lower()}.png" for m in keep_methods}
    for name in os.listdir(plot_dir):
        if name.startswith("08_comparison_") and name.endswith(".png") and name not in keep:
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
    aligned = align_fit_result(result, reference=hmm, method="brute")
    err_before = hmm_error(hmm, result)["total"]
    err_after = hmm_error(hmm, aligned)["total"]
    if err_after < err_before - 1e-6:
        print(f"    GT emission align ({label}): "
              f"total error {err_before:.4f} -> {err_after:.4f}")
    return aligned


def _build_eval_results(results_fit, hmm):
    """Raw solver outputs -> evaluation copies (GT emission-aligned)."""
    return {
        name: _align_for_evaluation(res, hmm, name)
        for name, res in results_fit.items()
    }


# Demo CP panel: Uncoupled + taxonomy 1–4 picks (+ ST_decode + BW separately).
_PIPELINE_CP_METHODS = ("Uncoupled", "1a", "1b", "2c", "3c", "4b")
_SYNC_METHOD = "4b"
_ST_DECODE_METHOD = "ST_decode"


def run_demo(
    K=4, D=15, N=3,
    m=20_000,
    m_baum_welch=None,
    m_bw_multistream=None,
    bw_mode="multistream",
    bw_backend="hmmlearn",
    bw_max_iter=100,
    epsilon=0.1,
    emission_spread=1.0,
    seed=42,
    show_plots=True,
    save_plots=False,
    plot_dir=None,
    hard_lambda_T=0.0,
    hard_warm_start=False,
    perm_method=None,
    use_cache: bool = True,
    force_regenerate: bool = False,
    cache_dir=None,
    resume: bool = False,
    fresh: bool = False,
    runs_dir=None,
):
    global _MATPLOTLIB_BACKEND
    if show_plots and _MATPLOTLIB_BACKEND is None:
        _MATPLOTLIB_BACKEND = _configure_matplotlib(True)

    backend = (plt.get_backend() or "").lower()
    use_viewer_fallback = show_plots and "agg" in backend
    if use_viewer_fallback and not save_plots:
        save_plots = True
        if plot_dir is None:
            plot_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), "output", "plots", "demos",
            )
        print(
            "\n  No GUI backend — saving plots and opening with your image viewer."
        )
    if save_plots and plot_dir is None:
        plot_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "output", "plots", "demos",
        )
    show = False  # defer display until all figures are built

    cache_kw = dict(
        use_cache=use_cache,
        force_regenerate=force_regenerate,
        cache_dir=cache_dir,
    )
    cache_hit = (
        use_cache
        and not force_regenerate
        and cache_has_problem(
            K=K, D=D, N=N, m=m,
            epsilon=epsilon, emission_spread=emission_spread, seed=seed,
            cache_dir=cache_dir, require_data=True,
        )
    )
    run_dir = demo_run_dir(
        K=K, D=D, N=N, m=m, epsilon=epsilon,
        emission_spread=emission_spread, seed=seed, runs_dir=runs_dir,
    )
    if fresh and run_dir.is_dir():
        import shutil
        shutil.rmtree(run_dir)
        print(f"  Cleared demo checkpoints under {run_dir}")

    results_fit = {}

    def _checkpoint(name: str, result: FitResult) -> None:
        results_fit[name] = result
        save_fit_result(run_dir, name, result)

    # ------------------------------------------------------------------
    header("1. Load problem (HMM + empirical JPTs)")
    # ------------------------------------------------------------------
    if cache_hit:
        print("  JPT cache hit — reusing stored HMM, sequences, and JPTs")
    elif use_cache:
        print("  JPT cache miss — generating problem (will write cache)")
    else:
        print("  JPT cache disabled — generating problem "
              "(not recommended; disables resume of sampling)")

    t0 = time.perf_counter()
    hmm, jpts, data, jpt_elapsed_s = make_problem(
        K=K, D=D, N=N, m=m,
        epsilon=epsilon, emission_spread=emission_spread, seed=seed,
        store_data=True,
        **cache_kw,
    )
    problem_elapsed_s = time.perf_counter() - t0
    print(f"  Ready in {problem_elapsed_s:.1f}s (JPT build: {jpt_elapsed_s:.2f}s)")
    print(hmm)
    print(f"  pi           : {np.array2string(hmm.pi, precision=3, floatmode='fixed')}")
    print(f"  Spectral gap : {spectral_gap(hmm.T):.4f}")
    print(f"  Mixing time  : {mixing_time(hmm.T):.1f} steps")
    print(f"  Eff. samples : {effective_sample_size(m, hmm.T):.0f} (from m={m})")

    stats = summary_stats(hmm)
    print(f"  Emission overlap (mean): {stats['emission_overlap_mean']:.4f}")

    jpts_true = [hmm.true_jpt(n) for n in range(N)]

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
    print(f"  {N} empirical JPTs, each shape {jpts[0].shape}; "
          f"{m:,} observations per channel")

    write_run_meta(run_dir, {
        "K": K, "D": D, "N": N, "m": m,
        "epsilon": epsilon, "emission_spread": emission_spread, "seed": seed,
        "bw_mode": bw_mode, "bw_backend": bw_backend, "bw_max_iter": bw_max_iter,
        "m_baum_welch": m_baum_welch, "m_bw_multistream": m_bw_multistream,
        "hard_lambda_T": hard_lambda_T, "hard_warm_start": hard_warm_start,
        "perm_method": perm_method,
        "problem_elapsed_s": problem_elapsed_s,
        "jpt_elapsed_s": jpt_elapsed_s,
    })

    # ------------------------------------------------------------------
    header("2. Fit all solvers")
    # ------------------------------------------------------------------
    if resume:
        results_fit = load_completed_fits(run_dir)
        if results_fit:
            print(
                f"  Resume: {len(results_fit)} checkpoint(s) — "
                + ", ".join(results_fit.keys())
            )
        else:
            print(f"  Resume: no fit checkpoints under {run_dir}")
    if perm_method is None:
        from tests.common.sweep_common import default_perm_method
        perm_method = default_perm_method(K)

    if "Uncoupled" in results_fit:
        print("\n  [Uncoupled] (checkpoint)")
        print(f"    Time: {results_fit['Uncoupled'].elapsed_s:.2f}s, "
              f"iters: {results_fit['Uncoupled'].n_iter}")
    else:
        print("\n  [Uncoupled]")
        r_u = UncoupledCPD(
            K=K, max_iter=500, rng=np.random.default_rng(seed),
            perm_method=perm_method, store_jpt_recon_history=True,
        ).fit(jpts)
        _checkpoint("Uncoupled", r_u)
        print(f"    Time: {r_u.elapsed_s:.2f}s, iters: {r_u.n_iter}  "
              f"(T = mean of T-aligned per-channel estimates)")

    # Coupled taxonomy panel: 1a baseline; 1b/2c/3c/4b = strong mild picks.
    # 4b = sync_cpd+stacked_nnls (needs cross_pairs).
    coupled_ids = [mid for mid in _PIPELINE_CP_METHODS if mid != "Uncoupled"]
    warm = results_fit.get("1a")
    cross_pairs = None
    for mid in coupled_ids:
        label = method_legend(mid)
        if mid in results_fit:
            r = results_fit[mid]
            print(f"\n  [{label}] (checkpoint)")
            print(f"    Time: {r.elapsed_s:.2f}s, iters: {r.n_iter}")
            if mid == "1a":
                warm = r
            continue
        print(f"\n  [{label}]")
        kw = dict(
            K=K,
            max_iter=500,
            rng=np.random.default_rng(seed),
            verbose=False,
            perm_method=perm_method,
            store_jpt_recon_history=True,
            align_reference="prev_T",
            lambda_T=hard_lambda_T if mid in ("1b", "2c") else 0.0,
        )
        if mid == "1a":
            # Soft baseline: keep make_named_solver rho default (0.85).
            pass
        needs_pairs = mid == _SYNC_METHOD or mid.startswith("4")
        if needs_pairs:
            if cross_pairs is None:
                cross_pairs = JPTBuilder.cross_channel_pairs(data, D=D).M
        if hard_warm_start and mid not in ("1a",) and not needs_pairs and warm is not None:
            kw["warm_start"] = warm
        solver = make_named_solver(mid, **kw)
        if needs_pairs:
            r = solver.fit(jpts, cross_pairs=cross_pairs)
        else:
            r = solver.fit(jpts)
        _checkpoint(mid, r)
        if mid == "1a":
            warm = r
        note = []
        if mid == "1a":
            note.append("legacy Coupled baseline")
        if needs_pairs:
            note.append("pairwise sync on O; cross_pairs")
            if r.sync_apply_history:
                frac = float(np.mean(r.sync_apply_history))
                note.append(f"sync applied {100 * frac:.0f}% of iters")
        if hard_warm_start and mid not in ("1a",) and not needs_pairs:
            note.append("1a warm-start")
        if hard_lambda_T and mid in ("1b", "2c"):
            note.append(f"lambda_T={hard_lambda_T}")
        note_s = f"  ({', '.join(note)})" if note else ""
        print(f"    Time: {r.elapsed_s:.2f}s, iters: {r.n_iter}{note_s}")

    # Same-time order-N CPD on M + consensus MAP decode → T
    print(f"\n  [{_ST_DECODE_METHOD}]")
    # Pipeline defaults can hit D^N ~ 30^5 ≈ 24M (~194 MB); allow that once.
    st_max_entries = max(2_000_000, min(40_000_000, int(D**N) + 1))
    st_budget = same_time_budget(D, N, K, max_entries=st_max_entries)
    if _ST_DECODE_METHOD in results_fit:
        r = results_fit[_ST_DECODE_METHOD]
        print(f"    (checkpoint) Time: {r.elapsed_s:.2f}s, iters: {r.n_iter}")
    elif not st_budget.ok:
        print(f"    Skipped — {st_budget}")
    else:
        st_path = same_time_cache_path(
            K=K, D=D, N=N, m=m, epsilon=epsilon,
            emission_spread=emission_spread, seed=seed, cache_dir=cache_dir,
        )
        M = None
        if (
            use_cache
            and not force_regenerate
            and cache_has_same_time(
                K=K, D=D, N=N, m=m, epsilon=epsilon,
                emission_spread=emission_spread, seed=seed, cache_dir=cache_dir,
            )
        ):
            print(f"    Same-time cache hit — {st_path.name}")
            M = load_same_time(st_path)
        solver_st = STDecode(
            K=K,
            max_iter=80,
            n_inits=4,
            max_entries=st_max_entries,
            return_states=False,
            rng=np.random.default_rng(seed),
        )
        r_st = solver_st.fit(data, D=D, M=M)
        if use_cache and M is None and solver_st.M_ is not None:
            save_same_time(
                st_path, solver_st.M_,
                K=K, D=D, N=N, m=m, epsilon=epsilon,
                emission_spread=emission_spread, seed=seed,
            )
            print(f"    Same-time cache write — {st_path.name}")
        _checkpoint(_ST_DECODE_METHOD, r_st)
        print(
            f"    Time: {r_st.elapsed_s:.2f}s, CPD iters: {r_st.n_iter}  "
            f"(D^N={st_budget.n_entries:,}, {st_budget.bytes_f64/1e6:.0f} MB; "
            f"same-time CP + consensus decode→T; "
            f"rec={solver_st.rec_error_:.3e}; ties={solver_st.n_tied_})"
        )

    print("\n  [BaumWelch]")
    if m_baum_welch is not None and m_baum_welch <= 0:
        print("    Skipped (--m-baum-welch 0)")
    else:
        # Independent/joint stay capped (slow). Multistream is NumPy FB and
        # can take the full CPD sample budget by default.
        m_bw_indep = m if m_baum_welch is None else min(m_baum_welch, m)
        m_bw_multi = m if m_bw_multistream is None else min(m_bw_multistream, m)
        if bw_mode == "both":
            bw_modes = ["multistream", "independent"]
        else:
            bw_modes = [bw_mode]
        for mode in bw_modes:
            label = {
                "multistream": "BW_multistream",
                "independent": "BW_independent",
                "joint": "BW_joint",
            }[mode]
            if label in results_fit:
                r = results_fit[label]
                print(f"\n  [{label}] (checkpoint)")
                print(f"    Time: {r.elapsed_s:.2f}s, iters: {r.n_iter}")
                continue
            m_bw = m_bw_multi if mode == "multistream" else m_bw_indep
            print(f"\n  [{label}]")
            if m_bw < m:
                print(f"    Using {m_bw:,} of {m:,} samples")
            else:
                print(f"    Using all {m:,} samples")
            solver_bw = BaumWelch(
                K=K,
                max_iter=bw_max_iter,
                mode=mode,
                backend=bw_backend,
                rng=np.random.default_rng(seed),
                verbose=False,
            )
            r_bw = solver_bw.fit(
                data, D=D, max_samples=m_bw if m_bw < m else None,
            )
            _checkpoint(label, r_bw)
            backend_note = (
                f"backend={bw_backend}"
                if mode != "multistream" else "backend=numpy"
            )
            print(
                f"    Time: {r_bw.elapsed_s:.2f}s, iters: {r_bw.n_iter}  "
                f"(mode={mode}, {backend_note}, max_iter={bw_max_iter})"
            )

    # Ground-truth emission alignment (one shared perm) for evaluation/plots only
    print("\n  Aligning fits to ground truth for evaluation ...")
    results = _build_eval_results(results_fit, hmm)

    # ------------------------------------------------------------------
    header("3. Error comparison")
    # ------------------------------------------------------------------
    jpt_floor = normalized_jpt_mismatch(jpts_true, jpts)
    error_dicts = {}
    print(f"\n  Sampling floor ||(m)P - ∞P|| / ||∞P||: {jpt_floor:.4f}")
    print(
        f"\n  {'Method':<26} {'C(T,T_hat)':<12} {'C(O,O_hat)':<12} {'Total':<10} "
        f"{'JPT_emp':<10} {'JPT_true':<10} {'OTpi=CPD':<10}"
    )
    print("  " + "-" * 90)
    for name, res in results.items():
        err = hmm_error(hmm, res)
        jpts_rec = _reconstruct_jpts_from_fit(name, res)
        jpt_emp = normalized_jpt_mismatch(jpts, jpts_rec)
        jpt_true = normalized_jpt_mismatch(jpts_true, jpts_rec)
        otpi_cpd = _jpt_recon_equivalence_check(res)
        error_dicts[name] = {
            **err,
            "jpt_emp": jpt_emp,
            "jpt_true": jpt_true,
            "otpi_cpd": otpi_cpd,
        }
        print(
            f"  {name:<26} {err['T']:<12.4f} {err['O']:<12.4f} {err['total']:<10.4f} "
            f"{jpt_emp:<10.4f} {jpt_true:<10.4f} {otpi_cpd:<10.2e}"
        )

    # ------------------------------------------------------------------
    header("4. Bounds summary")
    # ------------------------------------------------------------------
    for target_err in [1e-2, 1e-3, 5e-4]:
        m_exp = required_samples(D, hmm.T, target_err, method="expected")
        m_hp = required_samples(D, hmm.T, target_err, method="highprob")
        print(f"  Target ||error||_F = {target_err:.0e}: "
              f"m_expected >= {m_exp:.1e},  m_highprob >= {m_hp:.1e}")

    # ------------------------------------------------------------------
    header("5. Visualisations")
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

    perm_histories = _perm_count_histories(results_fit)
    if perm_histories:
        plot_convergence_multi(
            perm_histories,
            ylabel="Channels permuted",
            log_y=False,
            log_x=True,
            title="Cross-Channel Permutation Matching per Iteration",
            show=show,
            save_path=_plot_path(plot_dir, "05c_permutation_counts.png") if save_plots else None,
        )

    jpt_histories_emp = _normalized_jpt_loss_histories(results_fit, jpts)
    jpt_histories_true = _normalized_jpt_loss_histories(results_fit, jpts_true)
    if jpt_histories_emp:
        floor_true = normalized_jpt_mismatch(jpts_true, jpts)
        plot_jpt_convergence_normalized(
            jpt_histories_true,
            jpt_histories_emp,
            floor_true=floor_true,
            show=show,
            save_path=_plot_path(plot_dir, "05b_convergence_jpt.png") if save_plots else None,
        )

    plot_benchmark_summary(
        error_dicts,
        times,
        title="Solver Benchmark Summary",
        show=show,
        save_path=_plot_path(plot_dir, "06_benchmark_summary.png") if save_plots else None,
        footnote=(
            f"Mild regime here: emission_spread={emission_spread:g}, m={m:,}, "
            f"mean emission overlap={stats['emission_overlap_mean']:.3f}. "
            "With well-separated emissions and many samples, each channel alone "
            "already identifies (T,O), so Uncoupled matches Coupled variants; "
            "coupling matters more at low spread / smaller m "
            "(try --emission-spread 1.0)."
        ),
    )

    if save_plots:
        _remove_stale_best_fit_plots(plot_dir)
        _remove_stale_comparison_plots(plot_dir, results.keys())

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
    p.add_argument("--m-baum-welch", type=int, default=None,
                   help="Cap for independent/joint BW sample length "
                        "(default: same as -m). Pass 0 to skip all BW.")
    p.add_argument("--m-bw-multistream", type=int, default=None,
                   help="Optional cap for multistream BW only "
                        "(default: same as -m).")
    p.add_argument("--bw-mode",
                   choices=["both", "multistream", "independent", "joint"],
                   default="multistream",
                   help="BaumWelch runs: multistream only (default), "
                        "both, independent, or joint.")
    p.add_argument("--bw-backend",
                   choices=["hmmlearn", "pomegranate"],
                   default="hmmlearn",
                   help="EM engine for independent/joint only "
                        "(multistream is always NumPy; default hmmlearn).")
    p.add_argument("--bw-max-iter", type=int, default=100,
                   help="BaumWelch max EM iterations (default 100).")
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=2.0,
                   help="Per-state emission concentration "
                        "(Dirichlet-like; smaller = more spread out).")
    p.add_argument("--seed", type=int, default=274349274)
    p.add_argument("--save", action="store_true",
                   help="Save plots to disk instead of opening windows.")
    p.add_argument("--hard-lambda-T", type=float, default=0.0,
                   dest="hard_lambda_T",
                   help="Tikhonov shrinkage toward I_K (λ_T) for 1b / 2c. "
                        "Default 0.")
    p.add_argument("--hard-warm-start", action="store_true",
                   help="Initialize 1b/2c/3c from the 1a (legacy Coupled) fit "
                        "(off by default).")
    p.add_argument("--perm-method",
                   choices=["brute", "hungarian", "qap", "spectral"], default=None,
                   dest="perm_method",
                   help="Internal cross-channel permutation search "
                        "(default: brute for K<=6, qap otherwise).")
    p.add_argument(
        "--resume", action="store_true",
        help="Skip solvers already checkpointed under "
             "tests/output/data/demo_runs (crash-safe).",
    )
    p.add_argument(
        "--fresh", action="store_true",
        help="Delete demo fit checkpoints for this problem key before running.",
    )
    add_jpt_cache_cli_args(p)
    return p.parse_args()


if __name__ == "__main__":
    cli = _parse_cli_args()
    run_demo(
        K=cli.K, D=cli.D, N=cli.N, m=cli.m, m_baum_welch=cli.m_baum_welch,
        m_bw_multistream=cli.m_bw_multistream,
        bw_mode=cli.bw_mode, bw_backend=cli.bw_backend,
        bw_max_iter=cli.bw_max_iter,
        epsilon=cli.epsilon, emission_spread=cli.emission_spread,
        seed=cli.seed,
        show_plots=not cli.save,
        save_plots=cli.save,
        hard_lambda_T=cli.hard_lambda_T,
        hard_warm_start=cli.hard_warm_start,
        perm_method=cli.perm_method,
        resume=cli.resume,
        fresh=cli.fresh,
        **jpt_cache_kwargs_from_args(cli),
    )
