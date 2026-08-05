"""
tests.analysis.hmm_data_overview
--------------------------------
Schematic multichannel HMM figure: emission PDFs + observation traces,
transition matrix, and hidden-state path.

Transition matrix matches ``HMM.random``::

    T = col_normalize(I + ε · |Z|),   Z_ij ~ N(0,1)

(half-normal noise — more heterogeneous self-loops than ``U[0,1]``).
Default ``ε=0.2``.  Window length default ``m=1000``.

Usage::

    python -m tests.analysis.hmm_data_overview
    python -m tests.analysis.hmm_data_overview --epsilon 0.1 --m 1000
"""

from __future__ import annotations

import argparse
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np

from hmm_lib import HMM
from hmm_lib.utils.emissions.continuous import (
    bin_edges,
    continuous_means,
    default_signal_std,
    emission_matrix_from_gaussians,
    sample_continuous,
    state_signal_stds,
)
from hmm_lib.utils.plot.figures import plot_hmm_data_overview

from tests.analysis.jpt_vs_samples import sample_states
from tests.common.sweep_common import configure_matplotlib, default_plot_dir, default_output_dir


def window_with_n_transitions(
    states_long: np.ndarray,
    m: int,
    n_target: int,
) -> np.ndarray:
    """
    Pick a length-``m`` contiguous window whose switch count is closest to
    ``n_target`` (ties → earliest).
    """
    long = np.asarray(states_long, dtype=int)
    if long.size < m:
        raise ValueError("long path shorter than window")
    switches = (long[1:] != long[:-1]).astype(np.int32)
    csum = np.concatenate([[0], np.cumsum(switches)])
    counts = csum[m - 1:] - csum[: long.size - m + 1]
    best = int(np.argmin(np.abs(counts - n_target)))
    return long[best: best + m].copy()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--N", type=int, default=3, help="Number of observation channels.")
    p.add_argument("--D", type=int, default=40,
                   help="Bins used only to display emission PDFs.")
    p.add_argument("--m", type=int, default=1000, help="Time window length.")
    p.add_argument("--n-transitions", type=int, default=10,
                   help="Preferred number of state switches in the plotted "
                        "window (best-effort crop from a long path).")
    p.add_argument("--epsilon", type=float, default=0.2,
                   help="Noise scale on I before column-normalising T "
                        "(HMM.random half-normal; default 0.2).")
    p.add_argument("--signal-std", type=float, default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def build_overview(args: argparse.Namespace):
    K, N, D, m = int(args.K), int(args.N), int(args.D), int(args.m)
    n_sw = max(int(args.n_transitions), 1)
    base_std = float(args.signal_std) if args.signal_std is not None \
        else default_signal_std(K)
    rng = np.random.default_rng(args.seed)

    # Same generative rule as HMM.random: T ∝ I + ε |N(0,1)|.
    base = HMM.random(
        K=K, D=max(D, 2), N=1,
        epsilon=float(args.epsilon),
        rng=rng,
    )
    T = base.T
    pi = base.pi

    states_long = sample_states(T, pi, max(20 * m, 50_000), rng)
    states = window_with_n_transitions(states_long, m, n_sw)

    emissions: list[np.ndarray] = []
    series: list[np.ndarray] = []
    for n in range(N):
        mus = continuous_means(K)
        sigmas = state_signal_stds(K, base_std, max_rel=0.20, rng=rng)
        perm = rng.permutation(K)
        mus = mus[perm]
        sigmas = sigmas[perm]
        edges = bin_edges(mus, sigmas, D=D)
        O = emission_matrix_from_gaussians(mus, sigmas, edges)
        y = sample_continuous(states, mus, sigmas, rng)
        emissions.append(O)
        series.append(y)

    return emissions, series, T, states


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    out_dir = args.output_dir or default_plot_dir("analysis")
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "hmm_data_overview.png")

    emissions, series, T, states = build_overview(args)
    n_trans = int(np.sum(states[1:] != states[:-1]))
    diag = np.diag(T)
    print(
        f"K={args.K} N={args.N} m={args.m}  ε={args.epsilon:g}  "
        f"diag(T)={np.array2string(diag, precision=3)}  "
        f"target switches≈{args.n_transitions}  "
        f"observed switches={n_trans}"
    )
    print(f"Saving → {save_path}")

    plot_hmm_data_overview(
        emissions=emissions,
        series=series,
        T=T,
        states=states,
        title="Multichannel HMM data (synthetic)",
        epsilon=float(args.epsilon),
        show=not args.no_plot,
        save_path=save_path,
    )


if __name__ == "__main__":
    main()
