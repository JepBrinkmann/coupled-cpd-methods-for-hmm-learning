"""
tests.sweeps.sweep_noise
------------------------
Sweep additive observation-noise for continuous→bin HMMs and plot total CPD
recovery error vs the **clean (noiseless) HMM**.

Generative model:
  - shared Markov chain ``(T, π)``
  - clean continuous Gaussian emissions with ``σ_sig = 1/(2K)`` (±20% per
    state, shuffled), means at ``(k+1/2)/K``
  - ground-truth discrete ``O`` = bin probabilities of those **clean**
    Gaussians (fixed target; does **not** depend on ``σ_n``)
  - observations: sample from ``N(μ, σ_sig² + σ_n²)`` (equiv. clean signal
    + additive ``ε ~ N(0, σ_n²)``), then equal-width binning to alphabet D

So solvers see a misspecified / corrupted observation law relative to the
scoring HMM. At infinite SNR (``σ_n = 0``) the model is correctly specified.

Sweep axis (default): **SNR** ``σ_sig² / σ_n²``, log-spaced from
``snr-min=0.5`` (noise variance = 2× signal) up to ``snr-max=4096``,
then an explicit **clean** point with ``σ_n = 0`` (SNR = ∞).
Equivalent NSR never exceeds 2 on the finite grid.

Results are checkpointed to JSON after every trial (``--results-json``,
default ``tests/output/data/sweeps/sweep_noise.json``).  Use ``--resume`` after a
crash, or replot without refitting::

    python -m tests.analysis.replot_sweep tests/output/data/sweeps/sweep_noise.json

Usage::

    python -m tests.sweeps.sweep_noise
    python -m tests.sweeps.sweep_noise --snr-min 0.5 --snr-max 4096 --num-points 20
    python -m tests.sweeps.sweep_noise --include-bw --bw-runs 2 --runs 10
    python -m tests.sweeps.sweep_noise --resume
"""

from __future__ import annotations

import argparse
import math
import os
import runpy
import time
from typing import List, Optional, Tuple

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np
from tqdm.auto import tqdm

from hmm_lib import HMM, JPTBuilder

from hmm_lib.utils.emissions.continuous import (
    bin_edges,
    continuous_means,
    default_signal_std,
    effective_std,
    emission_matrix_from_gaussians,
    sample_continuous_then_bin,
    state_signal_stds,
)
from tests.analysis.jpt_vs_samples import sample_states
from tests.common.sweep_common import (
    SWEEP_DEFAULT_M, SWEEP_DEFAULT_RUNS,
    active_cp_methods,
    add_bw_cli_args,
    add_companion_scaling_cli,
    add_results_cli_args,
    aggregate_sweep,
    bw_kwargs_from_args,
    companion_scaling_kwargs_from_args,
    BwTrialPolicy,
    BW_METHOD,
    configure_matplotlib,
    default_data_dir, default_plot_dir, default_output_dir,
    fits_dir_for_results_json,
    load_sweep_results,
    plot_sweep,
    print_sweep_table,
    quiet_nested_tqdm,
    resolve_results_json,
    resolve_sweep_values,
    save_sweep_results,
    save_trial_fit_artifact,
    trial_errors,
    try_resume_raw,
    with_optional_bw,
    _attach_timing,
    _backfill_bw_multistream,
    _log_trial_line,
    _trial_already_done,
)
from tests.common.sweep_scaling import companion_overrides

PARAM_NAME = "SNR"
PARAM_TEX = r"Signal-to-noise ratio  $\sigma_{\mathrm{sig}}^2 / \sigma_n^2$"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_argument_group(
        "Sweep values (provide --snr-values OR --snr-min/--snr-max; "
        "legacy --var-ratio-* still accepted)"
    )
    g.add_argument(
        "--snr-values", type=float, nargs="+", default=None,
        help="Explicit SNR = σ_sig²/σ_n² grid.",
    )
    g.add_argument(
        "--snr-min", type=float, default=None,
        help="Minimum SNR (noisiest). Default 0.5 (= NSR 2).",
    )
    g.add_argument(
        "--snr-max", type=float, default=None,
        help="Maximum finite SNR before the clean point. Default 4096.",
    )
    g.add_argument(
        "--include-clean", dest="include_clean", action="store_true",
        default=True,
        help="Append a true zero-noise point (σ_n=0, SNR=∞). Default: on.",
    )
    g.add_argument(
        "--no-include-clean", dest="include_clean", action="store_false",
        help="Omit the σ_n=0 clean point.",
    )
    # Legacy NSR CLI (converted to SNR = 1/NSR for NSR > 0).
    g.add_argument(
        "--var-ratio-values", type=float, nargs="+", default=None,
        help=argparse.SUPPRESS,
    )
    g.add_argument("--var-ratio-min", type=float, default=None,
                   help=argparse.SUPPRESS)
    g.add_argument("--var-ratio-max", type=float, default=None,
                   help=argparse.SUPPRESS)
    g.add_argument("--num-points", type=int, default=20)
    g.add_argument(
        "--scale", choices=["linear", "log"], default="log",
        help="Spacing of the SNR grid (default: log).",
    )
    p.add_argument("--n-trials", "--runs", dest="n_trials", type=int, default=SWEEP_DEFAULT_RUNS)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument(
        "--signal-std", type=float, default=None,
        help="Clean emission std (default: 1/(2K)).",
    )
    p.add_argument("--hard-lambda-T", type=float, default=0.0,
                   dest="hard_lambda_T")
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--tol", type=float, default=1e-15)
    p.add_argument("--seed", type=int, default=0,
                   help="Base seed; trial j uses seed+j.")
    p.add_argument("--plot-style", choices=["errorbar", "box"],
                   default="errorbar")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--output-dir", type=str, default=None)
    add_bw_cli_args(p)
    add_companion_scaling_cli(p)
    add_results_cli_args(p)
    return p.parse_args()


def _resolve_snr_grid(args: argparse.Namespace) -> np.ndarray:
    """Build ascending SNR grid from CLI (SNR-first or legacy NSR)."""
    include_clean = bool(getattr(args, "include_clean", True))

    def _maybe_append_clean(snrs: np.ndarray) -> np.ndarray:
        if not include_clean:
            return snrs
        if snrs.size and np.any(np.isinf(snrs)):
            return snrs
        return np.concatenate([snrs.astype(float), np.array([math.inf])])

    if args.snr_values is not None:
        snrs = np.asarray(
            resolve_sweep_values(
                args.snr_values, lo=None, hi=None,
                n_points=args.num_points, scale=args.scale,
                integer=False, param_name="snr",
            ),
            dtype=float,
        )
        return _maybe_append_clean(snrs)

    if args.var_ratio_values is not None:
        nsr = np.asarray(args.var_ratio_values, dtype=float)
        if np.any(nsr < 0):
            raise SystemExit("Legacy --var-ratio-values must be ≥ 0.")
        # NSR=0 → clean (∞ SNR); positive → 1/NSR.
        snrs_list: List[float] = []
        for r in nsr:
            if float(r) == 0.0:
                snrs_list.append(math.inf)
            else:
                snrs_list.append(1.0 / float(r))
        # Sort finite ascending, clean last.
        finite = sorted(s for s in snrs_list if math.isfinite(s))
        clean = [s for s in snrs_list if not math.isfinite(s)]
        return np.asarray(finite + clean, dtype=float)

    if args.var_ratio_min is not None or args.var_ratio_max is not None:
        nsr_lo = float(args.var_ratio_min if args.var_ratio_min is not None else 1.0 / 4096.0)
        nsr_hi = float(args.var_ratio_max if args.var_ratio_max is not None else 2.0)
        if nsr_lo < 0 or nsr_hi < 0:
            raise SystemExit("Legacy --var-ratio-min/max must be ≥ 0.")
        if nsr_lo == 0.0 or nsr_hi == 0.0:
            # Include clean via NSR=0; build positive part from the other bound.
            pos = max(nsr_lo, nsr_hi)
            if pos <= 0:
                raise SystemExit("Need a positive NSR bound together with 0.")
            snr_min = 1.0 / pos
            snr_max = 4096.0
            snrs = np.asarray(
                resolve_sweep_values(
                    None, lo=snr_min, hi=snr_max,
                    n_points=args.num_points, scale=args.scale,
                    integer=False, param_name="snr",
                ),
                dtype=float,
            )
            return _maybe_append_clean(snrs)
        snr_min = 1.0 / max(nsr_lo, nsr_hi)
        snr_max = 1.0 / min(nsr_lo, nsr_hi)
        snrs = np.asarray(
            resolve_sweep_values(
                None, lo=snr_min, hi=snr_max,
                n_points=args.num_points, scale=args.scale,
                integer=False, param_name="snr",
            ),
            dtype=float,
        )
        return _maybe_append_clean(snrs)

    snr_min = float(args.snr_min if args.snr_min is not None else 0.5)
    snr_max = float(args.snr_max if args.snr_max is not None else 4096.0)
    if snr_min <= 0 or snr_max <= 0:
        raise SystemExit("--snr-min/--snr-max must be > 0 (log axis).")
    if snr_min > snr_max:
        snr_min, snr_max = snr_max, snr_min
    snrs = np.asarray(
        resolve_sweep_values(
            None, lo=snr_min, hi=snr_max,
            n_points=args.num_points, scale=args.scale,
            integer=False, param_name="snr",
        ),
        dtype=float,
    )
    return _maybe_append_clean(snrs)


def _snr_noise_stds(snrs: np.ndarray, signal_std: float) -> np.ndarray:
    """σ_n = σ_sig/√SNR; σ_n = 0 when SNR is infinite."""
    out = np.zeros(len(snrs), dtype=float)
    for i, s in enumerate(snrs):
        sf = float(s)
        if math.isfinite(sf) and sf > 0:
            out[i] = float(signal_std) / math.sqrt(sf)
        else:
            out[i] = 0.0
    return out


def _fmt_snr_list(snrs) -> List[str]:
    out = []
    for v in snrs:
        if not math.isfinite(float(v)):
            out.append("∞")
        else:
            out.append(str(round(float(v), 6)))
    return out


def make_noise_problem(
    K: int,
    D: int,
    N: int,
    m: int,
    *,
    epsilon: float,
    signal_std: float,
    noise_std: float,
    seed: int,
) -> Tuple[HMM, List[np.ndarray], List[np.ndarray]]:
    """
    Clean discrete HMM + noisy continuous→bin observations.

    Ground truth ``O`` uses clean widths ``σ_sig`` only. Data are sampled
    with effective width ``√(σ_sig² + σ_n²)`` (additive Gaussian noise),
    then binned. Each channel gets a distinct state-column permutation of
    the emission template (same idea as ``HMM.random``).
    """
    rng = np.random.default_rng(seed)
    base = HMM.random(
        K=K, D=max(D, 2), N=N, epsilon=epsilon, emission_spread=2.0, rng=rng,
    )
    T, pi = base.T, base.pi

    mus0 = continuous_means(K)
    sig0 = state_signal_stds(K, signal_std, max_rel=0.20, rng=rng)
    edges = bin_edges(mus0, sig0, D=D)
    # Score against clean O; corrupt observations only.
    O_template = emission_matrix_from_gaussians(mus0, sig0, edges)
    sigma_eff0 = effective_std(sig0, noise_std)

    states = sample_states(T, pi, m, rng)

    O_list: List[np.ndarray] = []
    data: List[np.ndarray] = []
    used_perms: set[tuple[int, ...]] = set()
    max_unique = math.factorial(K) if K <= 10 else N + 1
    for _ in range(N):
        for _try in range(64):
            perm = tuple(int(i) for i in rng.permutation(K))
            if perm not in used_perms or len(used_perms) >= max_unique:
                break
        used_perms.add(perm)
        idx = list(perm)
        O_n = O_template[:, idx]
        mus_n = mus0[idx]
        sig_data = sigma_eff0[idx]
        rng_ch = np.random.default_rng(rng.integers(0, 2**31 - 1))
        obs = sample_continuous_then_bin(states, mus_n, sig_data, edges, rng_ch)
        O_list.append(O_n)
        data.append(obs)

    hmm = HMM(T=T, O=O_list, pi=pi)
    jpts = JPTBuilder.empirical_set(data, D=D).arrays()
    return hmm, jpts, data


def run_noise_sweep(
    snrs: np.ndarray,
    noise_stds: np.ndarray,
    *,
    n_trials: int,
    K: int,
    D: int,
    N: int,
    m: int,
    epsilon: float,
    signal_std: float,
    max_iter: int,
    tol: float,
    hard_lambda_T: float,
    seed0: int,
    show_progress: bool,
    include_bw: bool = False,
    bw_max_iter: int = 100,
    bw_max_samples: Optional[int] = None,
    bw_runs: Optional[int] = None,
    bw_max_trial_sec: Optional[float] = 300.0,
    companion_scaling: str = "none",
    results_path: Optional[str] = None,
    resume: bool = False,
    meta: Optional[dict] = None,
    plot: Optional[dict] = None,
):
    methods = with_optional_bw(active_cp_methods(), include_bw)
    values = [float(v) for v in snrs]
    bw_runs_eff = n_trials if bw_runs is None else max(0, min(int(bw_runs), n_trials))
    raw, raw_time, n_skipped, problem_seeds, methods = try_resume_raw(
        results_path, sweep_values=values, methods=methods, resume=resume,
        expected_meta={
            "K": K, "D": D, "N": N, "m": m,
            "epsilon": epsilon, "signal_std": signal_std,
            **(meta or {}),
        },
    )

    meta_out = dict(meta or {})
    meta_out.setdefault("K", K)
    meta_out.setdefault("D", D)
    meta_out.setdefault("N", N)
    meta_out.setdefault("m", m)
    meta_out.setdefault("epsilon", epsilon)
    meta_out.setdefault("signal_std", signal_std)
    meta_out.setdefault("n_trials", n_trials)
    meta_out.setdefault("seed0", seed0)
    meta_out.setdefault("noise_stds", [float(s) for s in noise_stds])
    meta_out["snrs"] = [
        "inf" if not math.isfinite(float(s)) else float(s) for s in values
    ]
    meta_out["nsr"] = [
        0.0 if not math.isfinite(float(s)) else float(1.0 / float(s))
        for s in values
    ]
    meta_out["include_clean"] = any(not math.isfinite(float(s)) for s in values)
    meta_out.setdefault("init_seed_policy", "same_as_problem")
    meta_out.setdefault("max_iter", max_iter)
    meta_out.setdefault("tol", tol)
    meta_out.setdefault("hard_lambda_T", hard_lambda_T)
    # Protocol: score vs clean (noiseless) O; data use σ_eff = √(σ_sig²+σ_n²).
    meta_out["score_target"] = "clean_O"
    meta_out["axis"] = "snr"
    meta_out["include_bw"] = bool(include_bw)
    meta_out["bw_runs"] = int(bw_runs_eff)
    meta_out["bw_max_iter"] = int(bw_max_iter)
    if bw_max_samples is not None:
        meta_out["bw_max_samples"] = int(bw_max_samples)
    meta_out["companion_scaling"] = str(companion_scaling)
    bw_policy = BwTrialPolicy.from_meta(
        include_bw, bw_runs_eff, meta_out, max_trial_sec=bw_max_trial_sec,
    )
    meta_out.update(bw_policy.meta_updates())

    base_problem = {
        "K": K, "D": D, "N": N, "m": m,
        "epsilon": epsilon, "signal_std": signal_std,
    }

    if include_bw:
        noise_stds_list = list(meta_out.get("noise_stds") or [])

        def _noise_problem_cfg(_i: int, snr: float) -> dict:
            cfg = dict(base_problem)
            cfg["noise_std"] = float(noise_stds_list[_i]) if _i < len(noise_stds_list) else 0.0
            cfg.update(
                companion_overrides(
                    "snr", snr, base_problem, profile=companion_scaling,
                )
            )
            return cfg

        def _make_noise_problem(*, seed: int, **cfg):
            return make_noise_problem(seed=seed, **cfg)

        _backfill_bw_multistream(
            raw=raw,
            raw_time=raw_time,
            problem_seeds=problem_seeds,
            methods=methods,
            sweep_values=values,
            n_trials=n_trials,
            seeds=[seed0 + j for j in range(n_trials)],
            base_config={},
            override_param="noise",
            bw_runs_eff=bw_runs_eff,
            bw_max_iter=bw_max_iter,
            bw_max_samples=bw_max_samples,
            results_path=results_path,
            sweep_name="noise",
            param_name=PARAM_NAME,
            meta_out=meta_out,
            plot=plot,
            make_problem_fn=_make_noise_problem,
            problem_cfg_fn=_noise_problem_cfg,
            bw_policy=bw_policy,
            companion_scaling=companion_scaling,
        )

    total = len(values) * n_trials
    bar = tqdm(
        total=total,
        desc="sweep[snr]",
        unit="trial",
        disable=not show_progress,
        leave=True,
        initial=n_skipped,
    )
    done = n_skipped

    for i, (snr, noise_std) in enumerate(zip(snrs, noise_stds)):
        cfg = dict(base_problem)
        cfg.update(
            companion_overrides(
                "snr", float(snr), base_problem, profile=companion_scaling,
            )
        )
        effective_m = int(cfg["m"])
        for j in range(n_trials):
            if _trial_already_done(raw, methods, i, j):
                continue

            problem_seed = seed0 + j
            include_bw_trial = bw_policy.should_run(j, effective_m)
            t_trial0 = time.perf_counter()
            with quiet_nested_tqdm():
                hmm, jpts, data = make_noise_problem(
                    K=K, D=D, N=N, m=effective_m,
                    epsilon=epsilon,
                    signal_std=signal_std,
                    noise_std=float(noise_std),
                    seed=problem_seed,
                )
                trials = trial_errors(
                    hmm, jpts,
                    problem_seed=problem_seed,
                    max_iter=max_iter, tol=tol,
                    hard_lambda_T=hard_lambda_T,
                    data=data,
                    include_bw=include_bw_trial,
                    bw_max_iter=bw_max_iter,
                    bw_max_samples=bw_max_samples,
                )
            duration_s = time.perf_counter() - t_trial0

            for tr in trials:
                raw[tr.method][i].append(tr.total_err)
                raw_time[tr.method][i].append(tr.elapsed_s)
                if tr.method == BW_METHOD:
                    bw_policy.record_bw(tr.elapsed_s, effective_m)
            problem_seeds[i].append(problem_seed)
            meta_out.update(bw_policy.meta_updates())

            done += 1
            trial_scores = {tr.method: float(tr.total_err) for tr in trials}
            eta_s = duration_s * (total - done)
            _log_trial_line(
                sweep_name=PARAM_NAME,
                value=("inf" if not math.isfinite(float(snr)) else snr),
                trial_idx=j,
                n_trials=n_trials, done=done, total=total,
                trial_scores=trial_scores, methods=methods,
                duration_s=duration_s, eta_s=eta_s,
            )
            snr_tag = "∞" if not math.isfinite(float(snr)) else f"{snr:g}"
            bar.set_postfix_str(
                f"SNR={snr_tag}  dt={duration_s:.0f}s  "
                + "  ".join(f"{m[0]}={trial_scores[m]:.3f}" for m in methods
                            if m in trial_scores),
                refresh=False,
            )
            bar.update(1)

            if results_path:
                fits_dir = fits_dir_for_results_json(results_path)
                for tr in trials:
                    save_trial_fit_artifact(
                        fits_dir, i, j, tr,
                        sweep_value=(
                            "inf" if not math.isfinite(float(snr)) else float(snr)
                        ),
                    )
                save_sweep_results(
                    results_path,
                    sweep_name="noise",
                    param_name=PARAM_NAME,
                    sweep_values=values,
                    methods=methods,
                    raw=raw,
                    raw_time=raw_time,
                    meta=meta_out,
                    plot=plot,
                    problem_seeds=problem_seeds,
                )

    bar.close()

    summary = aggregate_sweep(values, raw, methods=methods)
    _attach_timing(summary, values, raw_time, methods)

    if results_path:
        save_sweep_results(
            results_path,
            sweep_name="noise",
            param_name=PARAM_NAME,
            sweep_values=values,
            methods=methods,
            raw=raw,
            raw_time=raw_time,
            meta=meta_out,
            plot=plot,
            summary=summary,
            problem_seeds=problem_seeds,
        )
        print(f"Saved sweep results → {results_path}")
        print(f"Fit artifacts       → {fits_dir_for_results_json(results_path)}/")

    return values, summary


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    data_dir = args.output_dir or default_data_dir("sweeps")
    plot_dir = default_plot_dir("sweeps")
    out_dir = data_dir  # JSON / fits; figures use plot_dir
    os.makedirs(out_dir, exist_ok=True)

    if args.signal_std is None:
        args.signal_std = default_signal_std(args.K)

    results_path = resolve_results_json(
        args, out_dir,
        "sweep_noise_scaled.json" if args.companion_scaling == "scaled"
        else "sweep_noise.json",
    )
    fig_name = (
        "sweep_noise_scaled.pdf" if args.companion_scaling == "scaled"
        else "sweep_noise.pdf"
    )
    fig_path = os.path.join(plot_dir, fig_name)
    plot_cfg = dict(
        xlabel=PARAM_TEX,
        title="HMM error vs signal-to-noise ratio",
        save_path=fig_path,
        log_x=(args.scale == "log"),
        log_y=True,
        style=args.plot_style,
    )

    if args.replot_from:
        values, summary, _payload = load_sweep_results(args.replot_from)
        print_sweep_table(PARAM_NAME, values, summary)
        if not args.no_plot:
            plot_sweep(
                values, summary,
                xlabel=plot_cfg["xlabel"],
                title=plot_cfg["title"],
                save_path=args.output_dir and fig_path or plot_cfg["save_path"],
                log_x=bool(plot_cfg.get("log_x", False)),
                log_y=plot_cfg["log_y"],
                style=args.plot_style,
            )
        return

    snrs = _resolve_snr_grid(args)
    noise_stds = _snr_noise_stds(snrs, float(args.signal_std))
    nsr = np.array([
        0.0 if not math.isfinite(float(s)) else 1.0 / float(s) for s in snrs
    ])

    print(
        f"Sweeping SNR = σ_sig²/σ_n² over {_fmt_snr_list(snrs)} "
        f"(NSR={[round(float(v), 6) for v in nsr]}, "
        f"σ_sig={args.signal_std:g}, "
        f"σ_n={[float(s) for s in np.round(noise_stds, 5)]})"
    )
    print(
        f"(K={args.K}, D={args.D}, N={args.N}, m={args.m}, "
        f"eps={args.epsilon}, runs={args.n_trials}, scale={args.scale})"
    )
    print(f"Results JSON: {results_path}"
          + ("  (--resume)" if args.resume else ""))

    values, summary = run_noise_sweep(
        snrs, noise_stds,
        n_trials=args.n_trials,
        K=args.K, D=args.D, N=args.N, m=args.m,
        epsilon=args.epsilon, signal_std=args.signal_std,
        max_iter=args.max_iter, tol=args.tol,
        hard_lambda_T=args.hard_lambda_T,
        seed0=args.seed,
        show_progress=not args.no_progress,
        results_path=results_path,
        resume=args.resume,
        plot=plot_cfg,
        **bw_kwargs_from_args(args),
        **companion_scaling_kwargs_from_args(args),
    )
    print()
    print_sweep_table(PARAM_NAME, values, summary)

    if not args.no_plot:
        plot_sweep(
            values, summary,
            xlabel=plot_cfg["xlabel"],
            title=plot_cfg["title"],
            save_path=fig_path,
            log_x=(args.scale == "log"), log_y=True,
            style=args.plot_style,
        )


if __name__ == "__main__":
    main()
