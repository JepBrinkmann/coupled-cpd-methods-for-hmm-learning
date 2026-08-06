#!/usr/bin/env python3
"""
STDecode smoke: same-time CPD + consensus MAP decode → T.

Uses the first-class :class:`~hmm_lib.solvers.st_decode.STDecode` solver
(returns a standard ``FitResult``).

Default: ``D=30, N=4, K=4, m=1e7``.

Example::

    python tests/smoke/smoke_decode_count_T.py
    python tests/smoke/smoke_decode_count_T.py --stream-M --m 10000000
"""

from __future__ import annotations

import argparse
import os
import runpy
import time
from pathlib import Path

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np

from hmm_lib import HMM, STDecode
from hmm_lib.core.jpt import (
    same_time_budget,
    stream_same_time_joint_stationary,
)
from hmm_lib.utils.decode import state_path_accuracy
from hmm_lib.utils.decode.sample_path import sample_hmm_path
from hmm_lib.utils.matching.permutation import (
    apply_perm_to_params,
    find_best_permutation_joint_emission_brute,
)
from hmm_lib.utils.metrics import FitResult, hmm_error
from hmm_lib.utils.plot.figures import plot_hmm_comparison

OUT_DIR = (
    Path(__file__).resolve().parents[1] / "output" / "plots" / "analysis"
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--D", type=int, default=30)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--m", type=int, default=10_000_000)
    p.add_argument("--epsilon", type=float, default=0.15)
    p.add_argument("--emission-spread", type=float, default=2.5)
    p.add_argument("--max-entries", type=int, default=2_000_000)
    p.add_argument("--max-iter", type=int, default=100)
    p.add_argument("--n-inits", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--no-return-states",
        action="store_true",
        help="Do not keep x̂ path (saves RAM; skips path accuracy)",
    )
    p.add_argument(
        "--stream-M",
        action="store_true",
        help="Build M via i.i.d. stationary stream (else histogram the Markov path)",
    )
    p.add_argument(
        "--out-dir", type=Path, default=OUT_DIR,
    )
    args = p.parse_args()
    return_states = not args.no_return_states

    budget = same_time_budget(
        args.D, args.N, args.K, max_entries=args.max_entries,
    )
    print(budget)
    if not budget.ok:
        print("CANCELLED — D^N too large for dense M.")
        return 2

    print(
        f"STDecode: CP-ALS on M + consensus decode→T  "
        f"(product scores — even N is fine; ties≈0)."
    )
    print(
        f"Config: K={args.K} D={args.D} N={args.N} m={args.m:,}  "
        f"return_states={return_states}"
    )

    rng = np.random.default_rng(args.seed)
    hmm = HMM.random(
        K=args.K, D=args.D, N=args.N,
        epsilon=args.epsilon,
        emission_spread=args.emission_spread,
        rng=rng,
    )

    t0 = time.perf_counter()
    obs, states_true = sample_hmm_path(
        hmm, args.m, rng=rng, return_states=True,
    )
    t_samp = time.perf_counter() - t0
    bytes_obs = sum(o.nbytes for o in obs) + states_true.nbytes
    print(
        f"sampled Markov path: m={args.m:,}  "
        f"RAM≈{bytes_obs/1e6:.1f} MB  time={t_samp:.2f}s"
    )

    M = None
    if args.stream_M:
        emp = stream_same_time_joint_stationary(
            hmm.O, hmm.pi, args.m,
            rng=np.random.default_rng(args.seed + 1),
            max_entries=args.max_entries,
        )
        M = emp.M
        print("  (M from i.i.d. stationary stream, independent of path)")

    solver = STDecode(
        K=args.K,
        max_iter=args.max_iter,
        n_inits=args.n_inits,
        max_entries=args.max_entries,
        return_states=return_states,
        rng=rng,
    )
    res = solver.fit(obs, D=args.D, M=M)
    print(
        f"STDecode: rec={solver.rec_error_:.4e}  "
        f"iters={res.n_iter}  ties={solver.n_tied_}  "
        f"time={res.elapsed_s:.2f}s"
    )

    perm = find_best_permutation_joint_emission_brute(hmm.O, res.O)
    T_al, O_al, pi_al = apply_perm_to_params(perm, res.T, res.O, res.pi)
    aligned = FitResult(T=T_al, O=O_al, pi=pi_al)
    err = hmm_error(hmm, aligned, include_pi=True)
    print(
        f"aligned errors: C_T={err['T']:.4e}  C_O={err['O']:.4e}  "
        f"C_pi={err.get('pi', float('nan')):.4e}  total={err['total']:.4e}"
    )

    if return_states and solver.states_hat_ is not None:
        path = state_path_accuracy(
            states_true, solver.states_hat_, perm=perm,
        )
        print(
            f"state path: accuracy={path['accuracy']:.4%}  "
            f"mismatches={path['n_mismatch']:,}/{path['m']:,}"
        )

    tag = f"D{args.D}_N{args.N}_K{args.K}_m{args.m}_s{args.seed}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"same_time_decode_T_{tag}.png"
    plot_hmm_comparison(
        hmm, aligned,
        method_name="STDecode",
        show_diff=True,
        show=False,
        save_path=str(save_path),
    )
    print(f"wrote {save_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
