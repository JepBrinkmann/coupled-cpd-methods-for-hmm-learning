"""
tests.analysis.jpt_vs_samples
--------------------
Empirical JPT estimation error versus the number of sampled observations m.

Produces a 1×2 figure (continuous Gaussian emissions → bin throughout):
  Left   — normalised error, σ_n = 0, one curve per bin count D
  Right  — normalised error, fixed D, one curve per log-spaced SNR
           (SNR = σ_sig²/σ_n² ∈ {10^{-2},…,10^{2}} plus noiseless)

Both tensors are normalised to sum to 1.  **P_true is always the clean
noiseless law**: O integrates N(μ_k, σ_sig²) over each bin.  Observations
are sampled with σ_eff = √(σ_sig² + σ_n²).  Against that clean reference,
noisy empirical JPTs should approach a positive floor as m → ∞ (bias from
noise), not keep tracking 1/√m forever.

A fast in-script sampler is used (Numba state path + vectorised emissions)
so that m = 1e8 is feasible.

Usage::

    python -m tests.analysis.jpt_vs_samples
    python -m tests.analysis.jpt_vs_samples --D-values 10 20 30 50 100 200 \\
        --noise-values 0 0.25 0.5 1.0 2.0 --m-max 100000000 --n-points 20

Crash-safe checkpoint / resume (writes ``jpt_vs_samples.npz`` after every
``(trial, D)`` / ``(trial, σ_n)`` combo)::

    python -m tests.analysis.jpt_vs_samples --m-max 1e8 --n-points 20 --resume
    python -m tests.analysis.jpt_vs_samples --replot-from tests/output/data/analysis/jpt_vs_samples.npz
"""

from __future__ import annotations

import argparse
import os
import runpy
import time
from typing import Callable, Dict, Tuple, Union

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np
from tqdm.auto import tqdm

from hmm_lib import HMM
from hmm_lib.core.jpt import JPTBuilder
from hmm_lib.utils.emissions.continuous import (
    bin_edges,
    continuous_means,
    default_signal_std,
    effective_std,
    emission_matrix_from_gaussians,
    gaussian_bin_probs,
    noise_std_from_snr,
    sample_continuous_then_bin,
    snr_power,
    state_signal_stds,
)

from tests.common.sweep_common import (
    configure_matplotlib, default_data_dir, default_plot_dir, default_output_dir,
)

Key = Union[int, float]

# Protocol tag stored in checkpoints: P_true from clean σ_sig only.
SCORE_TARGET = "clean_O"


# ---------------------------------------------------------------------------
# Fast sampler (single channel, vectorised emission generation)
# ---------------------------------------------------------------------------

def _sample_states_python(
    T_cum: np.ndarray, pi_cum: np.ndarray, u: np.ndarray,
) -> np.ndarray:
    """Sequential Markov sampler (pure Python / NumPy fallback)."""
    m = u.shape[0]
    states = np.empty(m, dtype=np.int32)
    states[0] = np.searchsorted(pi_cum, u[0])
    for t in range(1, m):
        states[t] = np.searchsorted(T_cum[:, states[t - 1]], u[t])
    return states


try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover
    _njit = None


if _njit is not None:
    @_njit(cache=True)
    def _sample_states_numba(T_cum, pi_cum, u):
        """Compiled Markov chain: ~100–400× faster than the Python loop."""
        m = u.shape[0]
        K = pi_cum.shape[0]
        states = np.empty(m, dtype=np.int32)
        s = 0
        for i in range(K):
            if u[0] < pi_cum[i]:
                s = i
                break
            s = i
        states[0] = s
        for t in range(1, m):
            col = states[t - 1]
            ut = u[t]
            s = 0
            for i in range(K):
                if ut < T_cum[i, col]:
                    s = i
                    break
                s = i
            states[t] = s
        return states
else:  # pragma: no cover
    _sample_states_numba = None


def sample_states(
    T: np.ndarray, pi: np.ndarray, m: int, rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample a length-``m`` hidden-state path.

    Uses a Numba-compiled loop when available (needed for ``m ~ 1e8``);
    otherwise falls back to a Python loop.  Continuous emissions / JPT
    building are comparatively cheap — this is the usual bottleneck.
    """
    T_cum = np.ascontiguousarray(np.cumsum(T, axis=0), dtype=np.float64)
    pi_cum = np.ascontiguousarray(np.cumsum(pi), dtype=np.float64)
    u = np.ascontiguousarray(rng.random(m), dtype=np.float64)
    if _sample_states_numba is not None:
        return _sample_states_numba(T_cum, pi_cum, u)
    return _sample_states_python(T_cum, pi_cum, u)


# Default log-spaced power-SNR grid (+ noiseless).  Omit 10^3 — nearly
# indistinguishable from σ_n=0 at this σ_sig.
DEFAULT_SNR_VALUES: tuple[float, ...] = (
    1e-2, 1e-1, 1.0, 1e1, 1e2,
)


def format_snr_label(noise_std: float, signal_std: float) -> str:
    """Legend label: SNR only (log-friendly powers of ten / plain ints)."""
    snr = snr_power(signal_std, noise_std)
    if not np.isfinite(snr):
        return r"SNR $=\infty$"
    log10 = float(np.log10(snr))
    if abs(log10 - round(log10)) < 1e-9:
        e = int(round(log10))
        if e == 0:
            return r"SNR $=1$"
        return rf"SNR $=10^{{{e}}}$"
    if abs(snr - round(snr)) < 1e-9 and 1 <= snr < 1000:
        return rf"SNR $={int(round(snr))}$"
    return rf"SNR $={snr:.3g}$"


def default_noise_stds(signal_std: float) -> list[float]:
    """
    Noiseless + log-spaced SNR grid → σ_n = σ_sig/√SNR.

    Default SNRs: ``10^{-2}, 10^{-1}, 1, 10, 10^{2}, 10^{3}`` (+ ``∞``).
    """
    out = [0.0]  # noiseless first
    out.extend(
        noise_std_from_snr(signal_std, snr) for snr in DEFAULT_SNR_VALUES
    )
    return out


# ---------------------------------------------------------------------------
# CLI / grids
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--D-values", type=int, nargs="+",
                   default=[10, 20, 30, 50, 100, 200])
    p.add_argument("--noise-values", type=float, nargs="+",
                   default=None,
                   help="Additive σ_n values (advanced).  Default is derived "
                        "from --snr-values via σ_n = σ_sig/√SNR.")
    p.add_argument("--snr-values", type=float, nargs="+",
                   default=None,
                   help="Power-SNR grid σ_sig²/σ_n² for the noise panel "
                        "(default: 1e-2 1e-1 1 1e1 1e2, plus noiseless). "
                        "Ignored if --noise-values is set.")
    p.add_argument("--noise-D", type=int, default=30,
                   help="Bin count D for the continuous→noise→bin row.")
    p.add_argument("--signal-std", type=float, default=None,
                   help="Clean emission std before additive noise "
                        "(default: 1/(2K), half the mean spacing).")
    p.add_argument("--K", type=int, default=4,
                   help="Number of hidden states (kept small for speed).")
    p.add_argument("--m-min", type=float, default=1e2)
    p.add_argument("--m-max", type=float, default=1e8)
    p.add_argument("--n-points", type=int, default=13,
                   help="Number of log-spaced sample sizes between m-min and m-max.")
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--emission-spread", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-trials", type=int, default=1,
                   help="Number of HMM realisations averaged per (D, m).")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-progress", action="store_true",
                   help="Disable the tqdm progress bar.")
    p.add_argument("--replot-from", type=str, default=None,
                   help="Load a previously saved jpt_vs_samples.npz and replot only.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the checkpoint NPZ in --output-dir "
                        "(skip finished trial/D and trial/noise combos).")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Checkpoint NPZ path (default: "
                        "<output-dir>/jpt_vs_samples.npz).")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def build_m_grid(m_min: float, m_max: float, n_points: int) -> np.ndarray:
    return np.unique(
        np.round(np.geomspace(m_min, m_max, n_points)).astype(np.int64)
    )


# ---------------------------------------------------------------------------
# Continuous → bin: shared one-condition runner
# ---------------------------------------------------------------------------

def _run_one_condition(
    T: np.ndarray, pi: np.ndarray, states: np.ndarray,
    mus: np.ndarray, edges: np.ndarray, D: int,
    signal_std: float, noise_std: float,
    m_grid: np.ndarray, rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Run all m's for one (D, σ_n).

    ``P_true`` uses the **clean** emission law N(μ, σ_sig²) only.  Data are
    sampled with σ_eff = √(σ_sig² + σ_n²).  For σ_n > 0 the empirical JPT
    therefore converges to a biased law and the error floors above zero.
    """
    # Clean reference (never depends on noise_std).
    O_clean = emission_matrix_from_gaussians(mus, signal_std, edges)
    P_true = JPTBuilder.from_OTpi(O_clean, T, pi).P
    denom = max(float(np.linalg.norm(P_true)), 1e-15)

    sigma_eff = effective_std(signal_std, noise_std)
    obs = sample_continuous_then_bin(states, mus, sigma_eff, edges, rng)

    abs_err = np.zeros(len(m_grid))
    rel_err = np.zeros(len(m_grid))
    for i, m in enumerate(m_grid):
        P_emp = JPTBuilder.from_observations(obs[:int(m)], D=D).P
        diff = float(np.linalg.norm(P_emp - P_true))
        abs_err[i] = diff
        rel_err[i] = diff / denom
    return abs_err, rel_err, float(abs_err[-1])


# ---------------------------------------------------------------------------
# D sweep (top row): continuous → bin, σ_n = 0
# ---------------------------------------------------------------------------

def run_sweep(
    args: argparse.Namespace,
    *,
    checkpoint_path: str | None = None,
    abs_results: dict[int, np.ndarray] | None = None,
    rel_results: dict[int, np.ndarray] | None = None,
) -> Tuple[np.ndarray, dict, dict]:
    """
    Outer loop over trials, inner loop over bin counts D, with σ_n = 0.

    (T, pi) and a single length-m_max state trajectory are sampled once per
    trial.  All D's share that state sequence; each D gets its own equal-width
    bins over a support sized for the clean signal std.

    When ``checkpoint_path`` is set, each finished (trial, D) is written
    immediately (NaN cells = not yet done) so ``--resume`` can skip them.
    """
    m_grid = build_m_grid(args.m_min, args.m_max, args.n_points)
    print(f"m grid : {list(m_grid)}")
    print(f"D values: {args.D_values}  (σ_n = 0)")
    print(f"K={args.K}, eps={args.epsilon}, signal_std={args.signal_std}, "
          f"n_trials={args.n_trials}")

    if abs_results is None or rel_results is None:
        abs_results = {
            D: np.full((args.n_trials, len(m_grid)), np.nan)
            for D in args.D_values
        }
        rel_results = {
            D: np.full((args.n_trials, len(m_grid)), np.nan)
            for D in args.D_values
        }

    mus = continuous_means(args.K)

    total = args.n_trials * len(args.D_values)
    done0 = sum(
        1 for D in args.D_values
        for j in range(args.n_trials)
        if np.all(np.isfinite(abs_results[D][j]))
    )
    bar = tqdm(
        total=total,
        initial=done0,
        desc=f"jpt_D_sweep[K={args.K},m_max={int(m_grid.max()):,}]",
        unit="combo",
        disable=getattr(args, "no_progress", False),
        leave=True,
    )
    m_max = int(m_grid.max())
    for j in range(args.n_trials):
        # Skip regenerating states if every D for this trial is already done.
        if all(np.all(np.isfinite(abs_results[D][j])) for D in args.D_values):
            continue

        seed = args.seed + j
        rng = np.random.default_rng(seed)

        base_hmm = HMM.random(
            K=args.K, D=max(args.D_values[0], 2), N=1,
            epsilon=args.epsilon, emission_spread=args.emission_spread,
            rng=rng,
        )
        T, pi = base_hmm.T, base_hmm.pi

        t0 = time.time()
        states = sample_states(T, pi, m_max, rng)
        t_states = time.time() - t0
        bar.set_postfix_str(
            f"trial={j+1}/{args.n_trials}  states={t_states:.1f}s",
            refresh=True,
        )

        for D in args.D_values:
            if np.all(np.isfinite(abs_results[D][j])):
                continue
            edges = bin_edges(mus, args.signal_std, D=D)
            rng_D = np.random.default_rng(rng.integers(0, 2**31 - 1))
            abs_err, rel_err, last_abs = _run_one_condition(
                T, pi, states, mus=mus, edges=edges, D=D,
                signal_std=args.signal_std, noise_std=0.0,
                m_grid=m_grid, rng=rng_D,
            )
            abs_results[D][j] = abs_err
            rel_results[D][j] = rel_err
            bar.set_postfix_str(
                f"trial={j+1}/{args.n_trials}  D={D}  "
                f"abs(m_max)={last_abs:.2e}",
                refresh=False,
            )
            bar.update(1)
            if checkpoint_path:
                _save_checkpoint(
                    checkpoint_path, m_grid, abs_results, rel_results,
                    {}, {}, args, phase="D", quiet=True,
                )
    bar.close()
    if checkpoint_path:
        _save_checkpoint(
            checkpoint_path, m_grid, abs_results, rel_results,
            {}, {}, args, phase="D_done", quiet=False,
        )
    return m_grid, abs_results, rel_results


# ---------------------------------------------------------------------------
# Noise sweep (bottom row): fixed D, vary σ_n
# ---------------------------------------------------------------------------


def run_noise_sweep(
    args: argparse.Namespace, m_grid: np.ndarray,
    *,
    checkpoint_path: str | None = None,
    abs_results: Dict[float, np.ndarray] | None = None,
    rel_results: Dict[float, np.ndarray] | None = None,
    abs_D: dict | None = None,
    rel_D: dict | None = None,
) -> Tuple[Dict[float, np.ndarray], Dict[float, np.ndarray]]:
    """
    Fixed-D continuous→bin sweep over additive noise stds.

    Uses the same seeds as ``run_sweep`` so (T, π) match the top-row trials.
    """
    noise_values = [float(s) for s in args.noise_values]
    D = int(args.noise_D)
    print(f"Noise values (σ_n): {noise_values}")
    print(
        "SNR = σ_sig²/σ_n²: "
        + ", ".join(
            "∞" if s <= 0 else f"{snr_power(args.signal_std, s):.4g}"
            for s in noise_values
        )
    )
    print(f"noise_D={D}, signal_std={args.signal_std}")

    if abs_results is None or rel_results is None:
        abs_results = {
            s: np.full((args.n_trials, len(m_grid)), np.nan)
            for s in noise_values
        }
        rel_results = {
            s: np.full((args.n_trials, len(m_grid)), np.nan)
            for s in noise_values
        }

    mus = continuous_means(args.K)
    edges = bin_edges(mus, args.signal_std, D=D)

    total = args.n_trials * len(noise_values)
    done0 = sum(
        1 for s in noise_values
        for j in range(args.n_trials)
        if np.all(np.isfinite(abs_results[s][j]))
    )
    bar = tqdm(
        total=total,
        initial=done0,
        desc=f"jpt_noise_sweep[D={D},m_max={int(m_grid.max()):,}]",
        unit="combo",
        disable=getattr(args, "no_progress", False),
        leave=True,
    )
    m_max = int(m_grid.max())
    for j in range(args.n_trials):
        if all(np.all(np.isfinite(abs_results[s][j])) for s in noise_values):
            continue

        seed = args.seed + j
        rng = np.random.default_rng(seed)

        base_hmm = HMM.random(
            K=args.K, D=args.D_values[0], N=1,
            epsilon=args.epsilon, emission_spread=args.emission_spread,
            rng=rng,
        )
        T, pi = base_hmm.T, base_hmm.pi
        states = sample_states(T, pi, m_max, rng)

        for noise_std in noise_values:
            if np.all(np.isfinite(abs_results[noise_std][j])):
                continue
            rng_n = np.random.default_rng(rng.integers(0, 2**31 - 1))
            abs_err, rel_err, last_abs = _run_one_condition(
                T, pi, states, mus=mus, edges=edges, D=D,
                signal_std=args.signal_std, noise_std=noise_std,
                m_grid=m_grid, rng=rng_n,
            )
            abs_results[noise_std][j] = abs_err
            rel_results[noise_std][j] = rel_err
            bar.set_postfix_str(
                f"trial={j+1}/{args.n_trials}  σ_n={noise_std:g}  "
                f"abs(m_max)={last_abs:.2e}",
                refresh=False,
            )
            bar.update(1)
            if checkpoint_path:
                _save_checkpoint(
                    checkpoint_path, m_grid,
                    abs_D or {}, rel_D or {},
                    abs_results, rel_results, args,
                    phase="noise", quiet=True,
                )
    bar.close()
    if checkpoint_path:
        _save_checkpoint(
            checkpoint_path, m_grid,
            abs_D or {}, rel_D or {},
            abs_results, rel_results, args,
            phase="done", quiet=False,
        )
    return abs_results, rel_results


# ---------------------------------------------------------------------------
# Tables / plotting
# ---------------------------------------------------------------------------

def print_table(
    m_grid, results, label: str, *, key_header: str = "D \\ m",
) -> None:
    print()
    print("=" * 78)
    print(f"  {label}  ||P_emp - P_true||_F  (mean over finished trials)")
    print("=" * 78)
    header = f"{key_header:>10s} | " + " ".join(f"{int(m):>10d}" for m in m_grid)
    print(header)
    print("-" * len(header))
    for key, arr in results.items():
        mean_err = np.nanmean(arr, axis=0)
        if isinstance(key, float):
            key_s = f"{key:g}"
        else:
            key_s = str(key)
        row = f"{key_s:>10s} | " + " ".join(f"{e:>10.3e}" for e in mean_err)
        print(row)


def _plot_panel(
    ax, m_grid, results, *, ylabel: str, title: str,
    label_fn: Callable[[Key], str],
    show_ref_slope: bool = True,
) -> None:
    """One log-log panel: one curve per key + mean-shaded band + 1/sqrt(m)."""
    from hmm_lib.utils.plot.style import series_style

    keys = sorted(results.keys())
    for i, key in enumerate(keys):
        color, marker, _ls = series_style(i)
        arr = results[key]
        mean_err = np.nanmean(arr, axis=0)
        ax.plot(
            m_grid, mean_err, "-" + marker, color=color, lw=1.8, ms=5.5,
            mec="white", mew=0.7, label=label_fn(key),
        )
        if arr.shape[0] > 1 and np.any(np.isfinite(arr)):
            std = np.nanstd(arr, axis=0)
            ax.fill_between(m_grid, mean_err - std, mean_err + std,
                            color=color, alpha=0.15)

    if show_ref_slope and len(m_grid) >= 2 and keys:
        anchor_idx = len(m_grid) // 4
        m_anchor = float(m_grid[anchor_idx])
        e_anchor = float(np.nanmedian(
            [np.nanmean(results[k], axis=0)[anchor_idx] for k in keys]
        ))
        ref = e_anchor * np.sqrt(m_anchor / m_grid.astype(float))
        ax.plot(m_grid, ref, "--", color="gray", lw=1.0, alpha=0.7,
                label=r"$\propto 1/\sqrt{m}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of HMM samples  m")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(framealpha=0.9, fontsize=8)


def plot(
    m_grid,
    abs_D, rel_D,
    abs_noise, rel_noise,
    args,
    save_path: str | None,
) -> None:
    """1×2 normalised error: left = vary D (clean), right = vary noise."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    rel_ylabel = (
        r"$\|{}^{(m)}\underline{\mathbf{P}} - {}^{\infty}\underline{\mathbf{P}}\|_F"
        r" / \|{}^{\infty}\underline{\mathbf{P}}\|_F$"
    )

    _plot_panel(
        axes[0], m_grid, rel_D,
        ylabel=rel_ylabel,
        title=r"Normalised JPT error (vary $D$, $\sigma_n=0$)",
        label_fn=lambda D: f"D = {D}",
    )
    _plot_panel(
        axes[1], m_grid, rel_noise,
        ylabel=rel_ylabel,
        title=(
            f"Normalised JPT error (D={args.noise_D}, vary SNR; "
            r"${}^{\infty}\underline{\mathbf{P}}$ clean)"
        ),
        label_fn=lambda s: format_snr_label(float(s), float(args.signal_std)),
    )
    axes[1].text(
        0.02, 0.02,
        r"SNR $=\sigma_{\mathrm{sig}}^2/\sigma_n^2$ "
        r"($\sigma_n=\sigma_{\mathrm{sig}}/\sqrt{\mathrm{SNR}}$); "
        r"${}^{\infty}\underline{\mathbf{P}}$ clean $\Rightarrow$ bias floor",
        transform=axes[1].transAxes,
        fontsize=7.5, style="italic", color="0.3",
        va="bottom", ha="left",
    )

    fig.suptitle(
        f"JPT estimation error vs sample size  "
        f"(K={args.K}, eps={args.epsilon}, "
        f"$\\sigma_{{\\mathrm{{sig}}}}={args.signal_std:g}$)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved {save_path}")
    plt.close(fig)



def _save_checkpoint(
    path: str,
    m_grid: np.ndarray,
    abs_D: dict, rel_D: dict,
    abs_noise: dict, rel_noise: dict,
    args: argparse.Namespace,
    *,
    phase: str = "D",
    quiet: bool = False,
) -> None:
    """Atomic NPZ checkpoint (NaN cells = not finished yet)."""
    payload: dict = {
        "m_grid": np.asarray(m_grid),
        "D_values": np.asarray(args.D_values, dtype=int),
        "noise_values": np.asarray(args.noise_values, dtype=float),
        "noise_D": int(args.noise_D),
        "K": int(args.K),
        "epsilon": float(args.epsilon),
        "signal_std": float(args.signal_std),
        "emission_spread": float(args.emission_spread),
        "seed": int(args.seed),
        "n_trials": int(args.n_trials),
        "m_min": float(args.m_min),
        "m_max": float(args.m_max),
        "n_points": int(args.n_points),
        "phase": np.asarray(phase),
        "score_target": np.asarray(SCORE_TARGET),
    }
    for D, arr in abs_D.items():
        payload[f"abs_D_{int(D)}"] = arr
        payload[f"rel_D_{int(D)}"] = rel_D[D]
    for s, arr in abs_noise.items():
        key = f"{float(s):g}"
        payload[f"abs_noise_{key}"] = arr
        payload[f"rel_noise_{key}"] = rel_noise[s]

    tmp = f"{path}.partial.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)
    if not quiet:
        print(f"  Saved checkpoint {path}  (phase={phase})")


def _load_results(path: str):
    """Load checkpoint / final NPZ (supports incomplete NaN cells)."""
    z = np.load(path, allow_pickle=False)
    m_grid = z["m_grid"]
    D_values = [int(d) for d in z["D_values"]]
    noise_values = [float(s) for s in z["noise_values"]]
    abs_D = {D: np.array(z[f"abs_D_{D}"], dtype=float) for D in D_values}
    rel_D = {D: np.array(z[f"rel_D_{D}"], dtype=float) for D in D_values}
    abs_noise, rel_noise = {}, {}
    for s in noise_values:
        key = f"{s:g}"
        if f"abs_noise_{key}" in z.files:
            abs_noise[s] = np.array(z[f"abs_noise_{key}"], dtype=float)
            rel_noise[s] = np.array(z[f"rel_noise_{key}"], dtype=float)
        else:
            n_trials = int(z["n_trials"]) if "n_trials" in z.files else abs_D[D_values[0]].shape[0]
            abs_noise[s] = np.full((n_trials, len(m_grid)), np.nan)
            rel_noise[s] = np.full((n_trials, len(m_grid)), np.nan)
    meta = {
        "noise_D": int(z["noise_D"]),
        "K": int(z["K"]),
        "epsilon": float(z["epsilon"]),
        "signal_std": float(z["signal_std"]),
        "D_values": D_values,
        "noise_values": noise_values,
        "phase": str(z["phase"]) if "phase" in z.files else "done",
        "n_trials": int(z["n_trials"]) if "n_trials" in z.files else abs_D[D_values[0]].shape[0],
        "seed": int(z["seed"]) if "seed" in z.files else None,
        "emission_spread": float(z["emission_spread"]) if "emission_spread" in z.files else None,
        "m_min": float(z["m_min"]) if "m_min" in z.files else None,
        "m_max": float(z["m_max"]) if "m_max" in z.files else None,
        "n_points": int(z["n_points"]) if "n_points" in z.files else None,
        "score_target": (
            str(z["score_target"]) if "score_target" in z.files else "matched_O"
        ),
    }
    return m_grid, abs_D, rel_D, abs_noise, rel_noise, meta


def main() -> None:
    args = parse_args()
    if args.signal_std is None:
        args.signal_std = default_signal_std(args.K)
    if args.noise_values is None:
        snr_grid = (
            list(args.snr_values) if args.snr_values is not None
            else list(DEFAULT_SNR_VALUES)
        )
        args.noise_values = [0.0] + [
            noise_std_from_snr(args.signal_std, snr) for snr in snr_grid
        ]
    configure_matplotlib()
    data_dir = default_data_dir("analysis") if args.output_dir is None else args.output_dir
    plot_dir = default_plot_dir("analysis") if args.output_dir is None else args.output_dir
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    results_path = args.checkpoint or os.path.join(data_dir, "jpt_vs_samples.npz")
    plot_path = os.path.join(plot_dir, "jpt_vs_samples.png")

    if args.replot_from:
        m_grid, abs_D, rel_D, abs_noise, rel_noise, meta = _load_results(
            args.replot_from,
        )
        args.noise_D = meta["noise_D"]
        args.K = meta["K"]
        args.epsilon = meta["epsilon"]
        args.signal_std = meta["signal_std"]
        args.D_values = meta["D_values"]
        args.noise_values = meta["noise_values"]
        if not args.no_plot:
            plot(m_grid, abs_D, rel_D, abs_noise, rel_noise, args,
                 save_path=plot_path)
        return

    m_grid = build_m_grid(args.m_min, args.m_max, args.n_points)
    abs_D = rel_D = abs_noise = rel_noise = None
    if args.resume and os.path.isfile(results_path):
        print(f"Resuming from {results_path}")
        m_grid_ck, abs_D, rel_D, abs_noise, rel_noise, meta = _load_results(
            results_path,
        )
        if meta.get("score_target") != SCORE_TARGET:
            print(
                f"  checkpoint score_target={meta.get('score_target')!r} "
                f"!= {SCORE_TARGET!r} (old matched-noise protocol). "
                f"Ignoring checkpoint; starting a clean-O run."
            )
            stale = results_path + ".stale_matched_O.npz"
            try:
                os.replace(results_path, stale)
                print(f"  archived old checkpoint → {stale}")
            except OSError:
                pass
            abs_D = rel_D = abs_noise = rel_noise = None
        else:
            meta["_m_grid"] = [int(m) for m in m_grid_ck]
            # Validate against current args (use checkpoint m_grid if OK).
            if not np.array_equal(m_grid_ck, m_grid):
                print("  checkpoint m_grid differs from current CLI; aborting resume.")
                print(f"    checkpoint: {list(m_grid_ck)}")
                print(f"    current:    {list(m_grid)}")
                raise SystemExit(1)
            if meta["K"] != int(args.K) or meta["noise_D"] != int(args.noise_D):
                print("  checkpoint K / noise_D mismatch; aborting resume.")
                raise SystemExit(1)
            if meta["D_values"] != [int(d) for d in args.D_values]:
                print("  checkpoint D_values mismatch; aborting resume.")
                raise SystemExit(1)
            if [float(s) for s in meta["noise_values"]] != [
                float(s) for s in args.noise_values
            ]:
                print("  checkpoint noise_values mismatch; aborting resume.")
                raise SystemExit(1)
            n_done_D = sum(
                1 for D in abs_D
                for j in range(abs_D[D].shape[0])
                if np.all(np.isfinite(abs_D[D][j]))
            )
            n_done_n = sum(
                1 for s in abs_noise
                for j in range(abs_noise[s].shape[0])
                if np.all(np.isfinite(abs_noise[s][j]))
            )
            print(f"  phase={meta.get('phase')}, "
                  f"finished D-combos={n_done_D}, noise-combos={n_done_n}")
    elif args.resume:
        print(f"No checkpoint at {results_path}; starting fresh.")

    m_grid, abs_D, rel_D = run_sweep(
        args,
        checkpoint_path=results_path,
        abs_results=abs_D,
        rel_results=rel_D,
    )
    print_table(m_grid, abs_D, "absolute (D-sweep)", key_header="D \\ m")
    print_table(m_grid, rel_D, "normalised (D-sweep)", key_header="D \\ m")

    abs_noise, rel_noise = run_noise_sweep(
        args, m_grid,
        checkpoint_path=results_path,
        abs_results=abs_noise,
        rel_results=rel_noise,
        abs_D=abs_D,
        rel_D=rel_D,
    )
    print_table(m_grid, abs_noise, "absolute (noise-sweep)",
                key_header="σ_n \\ m")
    print_table(m_grid, rel_noise, "normalised (noise-sweep)",
                key_header="σ_n \\ m")

    _save_checkpoint(
        results_path, m_grid, abs_D, rel_D, abs_noise, rel_noise, args,
        phase="done", quiet=False,
    )

    if not args.no_plot:
        plot(m_grid, abs_D, rel_D, abs_noise, rel_noise, args,
             save_path=plot_path)


if __name__ == "__main__":
    main()
