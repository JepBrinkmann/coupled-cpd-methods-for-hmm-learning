"""Linear algebra helpers: projections, Khatri–Rao, mirror descent."""

from hmm_lib.utils.math.projections import (
    proj_col_stochastic,
    proj_simplex,
    proj_col_simplex,
    khatri_rao,
)
from hmm_lib.utils.math.mirror_descent import mirror_descent_simplex_columns

__all__ = [
    "proj_col_stochastic",
    "proj_simplex",
    "proj_col_simplex",
    "khatri_rao",
    "mirror_descent_simplex_columns",
]
