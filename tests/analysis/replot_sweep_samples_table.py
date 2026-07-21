"""
Replot sweep_samples results from a printed mean +/- std table (no re-fit).

Usage::

    python tests/analysis/replot_sweep_samples_table.py
"""

from __future__ import annotations

import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

import numpy as np

from tests.common.sweep_common import (
    CP_METHODS,
    build_summary_from_mean_std,
    configure_matplotlib,
    default_output_dir,
    plot_sweep,
)

# From terminal sweep_samples run (20 trials per m, log-spaced m in [1e4, 1e7]).
M_VALUES = [
    10000, 14384, 20691, 29764, 42813, 61585, 88587, 127427, 183298,
    263665, 379269, 545559, 784760, 1128838, 1623777, 2335721, 3359818,
    4832930, 6951928, 10000000,
]

MEAN_STD = {
    "Uncoupled": (
        [0.7399, 0.6328, 0.4946, 0.4007, 0.4267, 0.3268, 0.3919, 0.2759,
         0.3352, 0.3721, 0.2352, 0.2005, 0.2483, 0.3298, 0.2737, 0.2809,
         0.3530, 0.1665, 0.3006, 0.3801],
        [0.3950, 0.4230, 0.4509, 0.3526, 0.4610, 0.3978, 0.4300, 0.3465,
         0.4219, 0.4679, 0.3230, 0.3279, 0.4049, 0.4030, 0.3953, 0.3963,
         0.3869, 0.2991, 0.3504, 0.3587],
    ),
    "Coupled": (
        [0.4940, 0.4656, 0.2444, 0.2979, 0.1982, 0.2411, 0.1305, 0.1784,
         0.1123, 0.0366, 0.0309, 0.0275, 0.2695, 0.3040, 0.2513, 0.1758,
         0.2992, 0.1753, 0.1015, 0.2003],
        [0.4101, 0.3720, 0.3714, 0.4021, 0.3478, 0.3914, 0.1752, 0.2764,
         0.2278, 0.0176, 0.0186, 0.0187, 0.4942, 0.4832, 0.5014, 0.4735,
         0.4808, 0.4773, 0.2551, 0.3691],
    ),
    "PINV_BCD": (
        [0.5461, 0.5561, 0.2910, 0.3104, 0.2497, 0.1536, 0.0551, 0.0685,
         0.0622, 0.0628, 0.2040, 0.0835, 0.0456, 0.1147, 0.0443, 0.0560,
         0.0615, 0.0546, 0.2093, 0.0541],
        [0.4635, 0.5338, 0.4873, 0.4352, 0.4379, 0.1427, 0.0149, 0.0628,
         0.0619, 0.0546, 0.4596, 0.1033, 0.0594, 0.1186, 0.0504, 0.0669,
         0.0877, 0.0653, 0.4957, 0.0681],
    ),
    "Structured_BCD": (
        [0.5334, 0.5430, 0.3231, 0.2226, 0.2605, 0.2087, 0.1418, 0.1512,
         0.0363, 0.0323, 0.0280, 0.0239, 0.0220, 0.0189, 0.0360, 0.0157,
         0.0142, 0.0134, 0.0132, 0.0122],
        [0.3385, 0.4000, 0.4124, 0.2313, 0.3459, 0.2821, 0.2850, 0.1816,
         0.0154, 0.0135, 0.0140, 0.0134, 0.0132, 0.0126, 0.0601, 0.0141,
         0.0143, 0.0143, 0.0144, 0.0142],
    ),
}


def main() -> None:
    configure_matplotlib()
    out_dir = default_output_dir("sweeps")
    means_stds = {
        m: (np.array(MEAN_STD[m][0]), np.array(MEAN_STD[m][1]))
        for m in CP_METHODS
        if m in MEAN_STD
    }
    summary = build_summary_from_mean_std(M_VALUES, means_stds)
    plot_sweep(
        M_VALUES,
        summary,
        xlabel="Number of HMM samples  m",
        title="HMM reconstruction error vs m  (from sweep table, 20 runs)",
        save_path=os.path.join(out_dir, "sweep_samples_errorbar_table.png"),
        log_x=True,
        log_y=True,
        style="errorbar",
    )


if __name__ == "__main__":
    main()
