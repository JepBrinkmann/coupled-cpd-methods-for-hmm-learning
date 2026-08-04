"""Composable coupled JPT solvers (fit block × coupling block)."""

from hmm_lib.solvers.coupled.driver import JPTSolver
from hmm_lib.solvers.coupled.naming import (
    canonicalize_method,
    combo_id,
    combo_legend,
    method_legend,
)
from hmm_lib.solvers.coupled.registry import (
    COUPLING_BLOCKS,
    FIT_BLOCKS,
    NAMED_COMBOS,
    make_named_solver,
    make_solver,
)
from hmm_lib.solvers.coupled.state import SolverContext, SolverParams, SolverState

__all__ = [
    "JPTSolver",
    "SolverContext",
    "SolverParams",
    "SolverState",
    "FIT_BLOCKS",
    "COUPLING_BLOCKS",
    "NAMED_COMBOS",
    "make_solver",
    "make_named_solver",
    "combo_id",
    "combo_legend",
    "method_legend",
    "canonicalize_method",
]
