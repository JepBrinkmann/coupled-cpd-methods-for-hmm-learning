"""
tests.sweeps.sweep_permutation
------------------------------
Compare transition-matrix permutation matchers (brute / hungarian / qap /
spectral) **without** a full HMM-learner bake-off.

Protocol
  1. Build a continuous→bin problem (``make_noise_problem``) at high ``m``.
     Ground-truth ``O`` is clean (``σ_sig`` only); observations use
     ``σ_eff`` — same ``score_target: clean_O`` protocol as ``sweep_noise``.
  2. Short per-channel CP-ALS probe → ``T̂ⁿ ≈`` HMM recovery from factors
     (same ``pinv``-style path as Uncoupled, **before** cross-channel align).
  3. Align each ``T̂ⁿ`` (n>0) to ``T̂⁰`` with every matcher; score vs brute
     when ``K≤6``, plus post-align Frobenius residual and wall time.

Plots
  * **ε × observation-noise heatmaps** at fixed ``K ∈ {4,6,8}`` (no brute at
    ``K>6``): match-to-brute rate (K≤6) and mean residual cost.
  * **Accuracy + time vs K** at fixed ε and noise (brute omitted for K>6).

See ``docs/solvers/permutation_matching.md``.  ε×noise ≠ ε×m — keep ``m`` high.

Usage::

    python -m tests.sweeps.sweep_permutation
    python -m tests.sweeps.sweep_permutation --runs 5 --m 1000000
    python -m tests.sweeps.sweep_permutation --only heatmap
    python -m tests.sweeps.sweep_permutation --only k-curve
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np
from tqdm.auto import tqdm

from hmm_lib.core.jpt import unfold
from hmm_lib.utils.cpd.ops import als_update, cpd_reconstruct_lambda
from hmm_lib.utils.jpt.hmm_jpt import cpd_factors_to_hmm
from hmm_lib.utils.math import proj_col_stochastic
from hmm_lib.utils.matching.permutation import (
    TRANSITION_PERM_METHODS,
    _transition_cost,
    find_best_permutation_hungarian,
    find_best_permutation_transition_brute,
    find_best_permutation_transition_qap,
    find_best_permutation_transition_spectral,
)
from tests.analysis.jpt_vs_samples import default_signal_std
from tests.common.sweep_common import (
    SWEEP_DEFAULT_D,
    SWEEP_DEFAULT_M,
    SWEEP_DEFAULT_N,
    configure_matplotlib,
    default_data_dir, default_plot_dir, default_output_dir,
    quiet_nested_tqdm,
    resolve_sweep_values,
)
from tests.sweeps.sweep_noise import make_noise_problem

PERM_METHODS_ALL = tuple(TRANSITION_PERM_METHODS)


def _perm_from_Pi(Pi: np.ndarray) -> np.ndarray:
    return np.argmax(Pi, axis=1).astype(int)


def run_perm_method(
    method: str,
    T_ref: np.ndarray,
    T_cand: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    if method == "brute":
        return find_best_permutation_transition_brute(T_ref, T_cand)
    if method == "hungarian":
        return _perm_from_Pi(find_best_permutation_hungarian(T_ref, T_cand))
    if method == "qap":
        return find_best_permutation_transition_qap(T_ref, T_cand, rng=rng)
    if method == "spectral":
        return find_best_permutation_transition_spectral(T_ref, T_cand)
    raise ValueError(f"unknown method {method!r}")


def methods_for_K(K: int) -> Tuple[str, ...]:
    if K <= 6:
        return PERM_METHODS_ALL
    return tuple(m for m in PERM_METHODS_ALL if m != "brute")


def estimate_per_channel_T(
    jpts: List[np.ndarray],
    K: int,
    *,
    max_iter: int,
    tol: float,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Short independent CP-ALS per channel → list of ``T̂ⁿ`` (unaligned)."""
    Ts: List[np.ndarray] = []
    for P in jpts:
        ch_rng = np.random.default_rng(int(rng.integers(0, 2**63)))
        I, J, L = P.shape
        A = proj_col_stochastic(ch_rng.uniform(0.0, 1.0, (I, K)))
        B = proj_col_stochastic(ch_rng.uniform(0.0, 1.0, (J, K)))
        C = proj_col_stochastic(ch_rng.uniform(0.0, 1.0, (L, K)))
        lam = np.ones(K) / K
        P1, P2, P3 = unfold(P, 0), unfold(P, 1), unfold(P, 2)
        norm_P = float(np.linalg.norm(P))
        prev_fit: Optional[float] = None
        for _ in range(max_iter):
            A = proj_col_stochastic(als_update(P1, B, C))
            nA = np.linalg.norm(A, axis=0)
            B = proj_col_stochastic(als_update(P2, A, C))
            nB = np.linalg.norm(B, axis=0)
            C = proj_col_stochastic(als_update(P3, A, B))
            nC = np.linalg.norm(C, axis=0)
            lam = nA * nB * nC
            s = float(lam.sum())
            lam = lam / s if s > 1e-15 else np.ones(K) / K
            if norm_P > 1e-15:
                residual = float(np.linalg.norm(P - cpd_reconstruct_lambda(A, B, C, lam)))
                fit = 1.0 - residual / norm_P
                if prev_fit is not None and abs(fit - prev_fit) < tol:
                    break
                prev_fit = fit
        T_n, _, _ = cpd_factors_to_hmm(lam, B, C)
        Ts.append(proj_col_stochastic(T_n))
    return Ts


def score_alignments(
    Ts: List[np.ndarray],
    methods: Sequence[str],
    rng: np.random.Generator,
) -> Dict[str, Dict[str, List[float]]]:
    """
    Align each channel n>0 to channel 0.

    Returns per method lists over channel pairs:
      match_brute, residual, time_ms
    """
    T0 = Ts[0]
    K = T0.shape[0]
    use_brute_ref = K <= 6 and "brute" in methods
    out: Dict[str, Dict[str, List[float]]] = {
        m: {"match_brute": [], "residual": [], "time_ms": []} for m in methods
    }
    for n in range(1, len(Ts)):
        Tc = Ts[n]
        brute_perm = (
            find_best_permutation_transition_brute(T0, Tc) if use_brute_ref else None
        )
        c_brute = (
            _transition_cost(T0, Tc, brute_perm) if brute_perm is not None else None
        )
        for method in methods:
            t0 = time.perf_counter()
            hat = run_perm_method(method, T0, Tc, rng)
            dt_ms = (time.perf_counter() - t0) * 1e3
            resid = _transition_cost(T0, Tc, hat)
            out[method]["time_ms"].append(dt_ms)
            out[method]["residual"].append(resid)
            if brute_perm is not None and c_brute is not None:
                match = float(np.array_equal(hat, brute_perm) or abs(resid - c_brute) <= 1e-8)
                out[method]["match_brute"].append(match)
            else:
                out[method]["match_brute"].append(float("nan"))
    return out


def one_trial(
    *,
    K: int,
    D: int,
    N: int,
    n_samples: int,
    epsilon: float,
    var_ratio: float,
    signal_std: float,
    probe_max_iter: int,
    probe_tol: float,
    seed: int,
) -> Dict[str, Dict[str, List[float]]]:
    noise_std = float(np.sqrt(var_ratio) * signal_std)
    with quiet_nested_tqdm():
        _hmm, jpts, _data = make_noise_problem(
            K=K, D=D, N=N, m=n_samples,
            epsilon=epsilon, signal_std=signal_std, noise_std=noise_std, seed=seed,
        )
        rng = np.random.default_rng(seed + 17)
        Ts = estimate_per_channel_T(
            jpts, K, max_iter=probe_max_iter, tol=probe_tol, rng=rng,
        )
    methods = methods_for_K(K)
    return score_alignments(Ts, methods, rng)


# ---------------------------------------------------------------------------
# Aggregation / I/O
# ---------------------------------------------------------------------------

def _mean_nan(xs: List[float]) -> float:
    a = np.asarray(xs, dtype=float)
    if a.size == 0 or np.all(np.isnan(a)):
        return float("nan")
    return float(np.nanmean(a))


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Heatmap: ε × noise
# ---------------------------------------------------------------------------

def run_heatmap(
    *,
    K_values: Sequence[int],
    epsilons: np.ndarray,
    var_ratios: np.ndarray,
    n_trials: int,
    D: int,
    N: int,
    n_samples: int,
    signal_std_fn,
    probe_max_iter: int,
    probe_tol: float,
    seed0: int,
    out_dir: Path,
    plot_dir: Path,
    show_progress: bool,
) -> dict:
    payload = {
        "kind": "perm_heatmap",
        "K_values": list(K_values),
        "epsilons": [float(e) for e in epsilons],
        "var_ratios": [float(v) for v in var_ratios],
        "n_trials": n_trials,
        "D": D, "N": N, "m": n_samples,
        "probe_max_iter": probe_max_iter,
        "results": {},
    }

    n_eps, n_noise = len(epsilons), len(var_ratios)
    total = len(K_values) * n_eps * n_noise * n_trials
    pbar = tqdm(total=total, desc="perm heatmap", disable=not show_progress)

    for K in K_values:
        methods = methods_for_K(K)
        # method -> metric -> (n_eps, n_noise) means
        grids = {
            m: {
                "match_brute": np.full((n_eps, n_noise), np.nan),
                "residual": np.full((n_eps, n_noise), np.nan),
                "time_ms": np.full((n_eps, n_noise), np.nan),
            }
            for m in methods
        }
        signal_std = float(signal_std_fn(K))
        for i, eps in enumerate(epsilons):
            for j, vr in enumerate(var_ratios):
                bucket = {m: {"match_brute": [], "residual": [], "time_ms": []} for m in methods}
                for t in range(n_trials):
                    seed = seed0 + 100_003 * K + 10_007 * i + 1009 * j + t
                    scores = one_trial(
                        K=K, D=D, N=N, n_samples=n_samples, epsilon=float(eps), var_ratio=float(vr),
                        signal_std=signal_std, probe_max_iter=probe_max_iter,
                        probe_tol=probe_tol, seed=seed,
                    )
                    for m in methods:
                        for key in ("match_brute", "residual", "time_ms"):
                            bucket[m][key].extend(scores[m][key])
                    pbar.update(1)
                for m in methods:
                    for key in ("match_brute", "residual", "time_ms"):
                        grids[m][key][i, j] = _mean_nan(bucket[m][key])
        payload["results"][str(K)] = {
            m: {k: v.tolist() for k, v in grids[m].items()} for m in methods
        }
        _plot_heatmaps_for_K(
            K, methods, epsilons, var_ratios, grids, plot_dir,
        )
        save_json(out_dir / "sweep_permutation_heatmap.json", payload)

    pbar.close()
    return payload


def _plot_heatmaps_for_K(
    K: int,
    methods: Sequence[str],
    epsilons: np.ndarray,
    var_ratios: np.ndarray,
    grids: dict,
    out_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    configure_matplotlib()
    # Two rows when match_brute is available (K<=6): match + residual
    # Else: residual + time
    has_match = K <= 6
    n_m = len(methods)
    nrows = 2
    fig, axes = plt.subplots(
        nrows, n_m, figsize=(3.2 * n_m, 5.2), squeeze=False,
        constrained_layout=True,
    )
    eps_labels = [f"{e:g}" for e in epsilons]
    noise_labels = [f"{v:g}" for v in var_ratios]

    for col, method in enumerate(methods):
        if has_match:
            data = np.asarray(grids[method]["match_brute"], dtype=float)
            ax = axes[0, col]
            im = ax.imshow(data, origin="lower", aspect="auto", vmin=0.0, vmax=1.0,
                           cmap="viridis")
            ax.set_title(f"{method}\nmatch-to-brute")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            top_metric = "match_brute"
        else:
            data = np.asarray(grids[method]["time_ms"], dtype=float)
            ax = axes[0, col]
            im = ax.imshow(data, origin="lower", aspect="auto", cmap="magma")
            ax.set_title(f"{method}\ntime (ms)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        resid = np.asarray(grids[method]["residual"], dtype=float)
        ax2 = axes[1, col]
        im2 = ax2.imshow(resid, origin="lower", aspect="auto", cmap="cividis")
        ax2.set_title(f"{method}\n‖T₀−Tₙ[π]‖_F")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

        for ax in (axes[0, col], axes[1, col]):
            ax.set_xticks(range(len(var_ratios)))
            ax.set_xticklabels(noise_labels, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(epsilons)))
            ax.set_yticklabels(eps_labels, fontsize=8)
            ax.set_xlabel(r"$\sigma_n^2 / \sigma_{\mathrm{sig}}^2$")
            if col == 0:
                ax.set_ylabel(r"$\varepsilon$")

    fig.suptitle(
        f"Permutation matchers — ε × obs. noise  (K={K}, probe CP-ALS)",
        fontsize=12, fontweight="bold",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"sweep_permutation_heatmap_K{K}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Curve: vs K
# ---------------------------------------------------------------------------

def run_k_curve(
    *,
    K_values: Sequence[int],
    epsilon: float,
    var_ratio: float,
    n_trials: int,
    D: int,
    N: int,
    n_samples: int,
    probe_max_iter: int,
    probe_tol: float,
    seed0: int,
    out_dir: Path,
    plot_dir: Path,
    show_progress: bool,
) -> dict:
    payload = {
        "kind": "perm_k_curve",
        "K_values": list(K_values),
        "epsilon": epsilon,
        "var_ratio": var_ratio,
        "n_trials": n_trials,
        "D": D, "N": N, "m": n_samples,
        "probe_max_iter": probe_max_iter,
        "results": {m: {"match_brute": [], "residual": [], "time_ms": []}
                    for m in PERM_METHODS_ALL},
    }
    # fill with nan lists per K
    for m in PERM_METHODS_ALL:
        for key in ("match_brute", "residual", "time_ms"):
            payload["results"][m][key] = [float("nan")] * len(K_values)
            payload["results"][m][key + "_std"] = [float("nan")] * len(K_values)

    total = sum(n_trials for _ in K_values)
    pbar = tqdm(total=total, desc="perm vs K", disable=not show_progress)

    for ki, K in enumerate(K_values):
        methods = methods_for_K(K)
        signal_std = float(default_signal_std(K))
        bucket = {m: {"match_brute": [], "residual": [], "time_ms": []} for m in methods}
        for t in range(n_trials):
            seed = seed0 + 50_000 * K + t
            scores = one_trial(
                K=K, D=D, N=N, n_samples=n_samples, epsilon=epsilon, var_ratio=var_ratio,
                signal_std=signal_std, probe_max_iter=probe_max_iter,
                probe_tol=probe_tol, seed=seed,
            )
            for m in methods:
                for key in ("match_brute", "residual", "time_ms"):
                    bucket[m][key].extend(scores[m][key])
            pbar.update(1)
        for m in methods:
            for key in ("match_brute", "residual", "time_ms"):
                vals = np.asarray(bucket[m][key], dtype=float)
                payload["results"][m][key][ki] = float(np.nanmean(vals))
                payload["results"][m][key + "_std"][ki] = (
                    float(np.nanstd(vals)) if vals.size else float("nan")
                )
        save_json(out_dir / "sweep_permutation_k.json", payload)

    pbar.close()
    _plot_k_curve(K_values, payload["results"], epsilon, var_ratio, plot_dir)
    return payload


def _plot_k_curve(
    K_values: Sequence[int],
    results: dict,
    epsilon: float,
    var_ratio: float,
    out_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    configure_matplotlib()
    fig, (ax_a, ax_t) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    colors = {
        "brute": "#1f77b4",
        "hungarian": "#d62728",
        "qap": "#2ca02c",
        "spectral": "#9467bd",
    }
    x = np.asarray(K_values, dtype=float)
    for method in PERM_METHODS_ALL:
        match = np.asarray(results[method]["match_brute"], dtype=float)
        time_ms = np.asarray(results[method]["time_ms"], dtype=float)
        tstd = np.asarray(results[method]["time_ms_std"], dtype=float)
        c = colors.get(method, "#333")
        # match only where defined
        if np.any(np.isfinite(match)):
            ax_a.plot(x, match, "-o", color=c, lw=2, ms=5, label=method)
        ax_t.errorbar(
            x, time_ms, yerr=np.where(np.isfinite(tstd), tstd, 0.0),
            fmt="-o", color=c, lw=2, ms=5, label=method, capsize=3,
        )

    ax_a.set_xlabel("K")
    ax_a.set_ylabel("Match rate vs brute")
    ax_a.set_ylim(-0.05, 1.05)
    ax_a.set_title("Accuracy (vs brute; K≤6 only)")
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(fontsize=8)

    ax_t.set_xlabel("K")
    ax_t.set_ylabel("Mean align time (ms)")
    ax_t.set_yscale("log")
    ax_t.set_title("Speed per channel-pair align")
    ax_t.grid(True, alpha=0.3, which="both")
    ax_t.legend(fontsize=8)

    fig.suptitle(
        rf"Permutation matchers vs $K$  ($\varepsilon={epsilon:g}$, "
        rf"$\sigma_n^2/\sigma_{{\mathrm{{sig}}}}^2={var_ratio:g}$)",
        fontsize=12, fontweight="bold",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "sweep_permutation_vs_K.png", dpi=150)
    plt.close(fig)

    # Second figure: residual vs K
    fig2, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    for method in PERM_METHODS_ALL:
        resid = np.asarray(results[method]["residual"], dtype=float)
        rstd = np.asarray(results[method]["residual_std"], dtype=float)
        c = colors.get(method, "#333")
        if np.all(np.isnan(resid)):
            continue
        ax.errorbar(
            x, resid, yerr=np.where(np.isfinite(rstd), rstd, 0.0),
            fmt="-o", color=c, lw=2, ms=5, label=method, capsize=3,
        )
    ax.set_xlabel("K")
    ax.set_ylabel(r"Mean $\|T_0 - T_n[\pi]\|_F$ after align")
    ax.set_title("Post-alignment residual")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig2.savefig(out_dir / "sweep_permutation_vs_K_residual.png", dpi=150)
    plt.close(fig2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--only", choices=["all", "heatmap", "k-curve"], default="all",
        help="Which experiment(s) to run.",
    )
    p.add_argument("--n-trials", "--runs", dest="n_trials", type=int, default=5)
    p.add_argument("--m", type=int, default=SWEEP_DEFAULT_M)
    p.add_argument("--D", type=int, default=SWEEP_DEFAULT_D)
    p.add_argument("--N", type=int, default=SWEEP_DEFAULT_N)
    p.add_argument("--probe-max-iter", type=int, default=60)
    p.add_argument("--probe-tol", type=float, default=1e-10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--output-dir", type=str, default=None)

    # heatmap grids
    p.add_argument(
        "--heatmap-K", type=int, nargs="+", default=[4, 6, 8],
        help="Fixed K values for ε×noise heatmaps.",
    )
    p.add_argument(
        "--epsilon-values", type=float, nargs="+", default=None,
    )
    p.add_argument("--epsilon-min", type=float, default=0.05)
    p.add_argument("--epsilon-max", type=float, default=2.0)
    p.add_argument("--epsilon-points", type=int, default=5)
    p.add_argument(
        "--var-ratio-values", type=float, nargs="+", default=None,
    )
    p.add_argument("--var-ratio-min", type=float, default=0.0)
    p.add_argument("--var-ratio-max", type=float, default=5.0)
    p.add_argument("--var-ratio-points", type=int, default=5)

    # k-curve
    p.add_argument(
        "--K-values", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8, 9],
    )
    p.add_argument("--curve-epsilon", type=float, default=0.1)
    p.add_argument("--curve-var-ratio", type=float, default=0.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.output_dir or default_data_dir("sweeps")) / "permutation"
    plot_dir = Path(default_plot_dir("sweeps")) / "permutation"
    data_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    out_dir = data_dir  # JSON checkpoints; figures go to plot_dir via helpers below
    show = not args.no_progress

    epsilons = resolve_sweep_values(
        args.epsilon_values,
        lo=args.epsilon_min, hi=args.epsilon_max,
        n_points=args.epsilon_points, scale="log", integer=False,
        param_name="epsilon",
    )
    var_ratios = resolve_sweep_values(
        args.var_ratio_values,
        lo=args.var_ratio_min, hi=args.var_ratio_max,
        n_points=args.var_ratio_points, scale="linear", integer=False,
        param_name="var-ratio",
    )

    print(f"Data: {data_dir}")
    print(f"Plots: {plot_dir}")
    print(f"m={args.m}, N={args.N}, D={args.D}, runs={args.n_trials}, "
          f"probe_iter={args.probe_max_iter}")

    if args.only in ("all", "heatmap"):
        print(f"Heatmap K={args.heatmap_K}")
        print(f"  ε grid: {np.asarray(epsilons)}")
        print(f"  noise-ratio grid: {np.asarray(var_ratios)}")
        run_heatmap(
            K_values=args.heatmap_K,
            epsilons=np.asarray(epsilons, dtype=float),
            var_ratios=np.asarray(var_ratios, dtype=float),
            n_trials=args.n_trials,
            D=args.D, N=args.N, n_samples=args.m,
            signal_std_fn=default_signal_std,
            probe_max_iter=args.probe_max_iter,
            probe_tol=args.probe_tol,
            seed0=args.seed,
            out_dir=data_dir,
            plot_dir=plot_dir,
            show_progress=show,
        )

    if args.only in ("all", "k-curve"):
        print(f"K-curve K={args.K_values}  ε={args.curve_epsilon}  "
              f"var_ratio={args.curve_var_ratio}")
        run_k_curve(
            K_values=args.K_values,
            epsilon=args.curve_epsilon,
            var_ratio=args.curve_var_ratio,
            n_trials=args.n_trials,
            D=args.D, N=args.N, n_samples=args.m,
            probe_max_iter=args.probe_max_iter,
            probe_tol=args.probe_tol,
            seed0=args.seed + 7,
            out_dir=data_dir,
            plot_dir=plot_dir,
            show_progress=show,
        )

    print("Done.")


if __name__ == "__main__":
    main()
