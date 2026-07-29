"""Public CPD / coupled solver API (thin wrappers over composable driver)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from hmm_lib.solvers.coupled.registry import make_named_solver, make_solver
from hmm_lib.solvers.legacy.uncoupled import UncoupledCPD
from hmm_lib.utils.cpd.ops import DEFAULT_COUPLED_ALPHA
from hmm_lib.utils.metrics import FitResult


class CoupledCPD:
    """Fit 1 + coupling a (soft probe). Paper soft method."""

    def __init__(
        self,
        K: int,
        alpha: float = DEFAULT_COUPLED_ALPHA,
        rho: float = 0.85,
        max_iter: int = 2500,
        tol: float = 1e-15,
        perm_method: str = "brute",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        store_jpt_recon_history: bool = True,
    ):
        self._solver = make_named_solver(
            "coupled",
            K=K, alpha=alpha, rho=rho, max_iter=max_iter, tol=tol,
            perm_method=perm_method, rng=rng, verbose=verbose,
            store_jpt_recon_history=store_jpt_recon_history,
        )

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        return self._solver.fit(jpts)


class Coupled_ALS_NNLS_CPD:
    """Fit 1 + coupling b (stacked NNLS)."""

    def __init__(
        self,
        K: int,
        alpha: float = DEFAULT_COUPLED_ALPHA,
        rho: float = 0.0,
        max_iter: int = 500,
        tol: float = 1e-15,
        perm_method: str = "brute",
        lambda_T: float = 0.0,
        simplex_proj: str = "abs",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        warm_start=None,
        store_jpt_recon_history: bool = True,
    ):
        self._solver = make_named_solver(
            "coupled_als_nnls",
            K=K, alpha=alpha, rho=rho, max_iter=max_iter, tol=tol,
            perm_method=perm_method, lambda_T=lambda_T,
            simplex_proj=simplex_proj, rng=rng, verbose=verbose,
            warm_start=warm_start,
            store_jpt_recon_history=store_jpt_recon_history,
        )

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        return self._solver.fit(jpts)


class PINV_BCD_CPD:
    """Fit 3 + coupling c (stacked pinv)."""

    def __init__(
        self,
        K: int,
        max_iter: int = 500,
        tol: float = 1e-15,
        simplex_proj: str = "abs",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        warm_start=None,
        init: str = "random",
        init_epsilon: float = 0.1,
        lambda_T: float = 0.0,
        min_col_sum: float = 1e-8,
        momentum_beta: float = 0.0,
        o_passes: int = 2,
        perm_method: str = "brute",
        store_jpt_recon_history: bool = True,
        **_kwargs,
    ):
        self._solver = make_named_solver(
            "pinv_bcd",
            K=K, max_iter=max_iter, tol=tol, simplex_proj=simplex_proj,
            rng=rng, verbose=verbose, warm_start=warm_start, init=init,
            init_epsilon=init_epsilon, lambda_T=lambda_T,
            min_col_sum=min_col_sum, momentum_beta=momentum_beta,
            o_passes=o_passes, perm_method=perm_method,
            store_jpt_recon_history=store_jpt_recon_history,
        )

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        return self._solver.fit(jpts)


class NNLS_BCD_CPD:
    """Fit 3 + coupling b (stacked NNLS)."""

    def __init__(
        self,
        K: int,
        max_iter: int = 500,
        tol: float = 1e-15,
        simplex_proj: str = "abs",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        warm_start=None,
        init: str = "random",
        init_epsilon: float = 0.1,
        lambda_T: float = 0.0,
        min_col_sum: float = 1e-8,
        momentum_beta: float = 0.0,
        o_passes: int = 2,
        align_freq: int = 5,
        store_jpt_recon_history: bool = True,
        **_kwargs,
    ):
        self._solver = make_named_solver(
            "nnls_bcd",
            K=K, max_iter=max_iter, tol=tol, simplex_proj=simplex_proj,
            rng=rng, verbose=verbose, warm_start=warm_start, init=init,
            init_epsilon=init_epsilon, lambda_T=lambda_T,
            min_col_sum=min_col_sum, momentum_beta=momentum_beta,
            o_passes=o_passes, align_freq=align_freq,
            store_jpt_recon_history=store_jpt_recon_history,
        )

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        return self._solver.fit(jpts)


class Mirror_BCD_CPD:
    """Fit 3 + coupling d (stacked mirror)."""

    def __init__(
        self,
        K: int,
        max_iter: int = 500,
        tol: float = 1e-15,
        simplex_proj: str = "abs",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        warm_start=None,
        init: str = "identity_perturbed",
        init_epsilon: float = 0.1,
        lambda_T: float = 0.0,
        min_col_sum: float = 1e-8,
        momentum_beta: float = 0.0,
        o_passes: int = 2,
        align_freq: int = 5,
        md_step_O: float = 0.3,
        md_step_T: float = 0.3,
        md_inner: int = 3,
        ls_weight: float = 0.6,
        store_jpt_recon_history: bool = True,
        **_kwargs,
    ):
        self._solver = make_named_solver(
            "mirror_bcd",
            K=K, max_iter=max_iter, tol=tol, simplex_proj=simplex_proj,
            rng=rng, verbose=verbose, warm_start=warm_start, init=init,
            init_epsilon=init_epsilon, lambda_T=lambda_T,
            min_col_sum=min_col_sum, momentum_beta=momentum_beta,
            o_passes=o_passes, align_freq=align_freq,
            md_step_O=md_step_O, md_step_T=md_step_T, md_inner=md_inner,
            ls_weight=ls_weight,
            store_jpt_recon_history=store_jpt_recon_history,
        )

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        return self._solver.fit(jpts)


class Structured_BCD_CPD:
    """Fit 4 + coupling b (stacked NNLS)."""

    def __init__(
        self,
        K: int,
        max_iter: int = 500,
        tol: float = 1e-15,
        simplex_proj: str = "abs",
        rng: Optional[np.random.Generator] = None,
        verbose: bool = False,
        warm_start=None,
        init: str = "random",
        init_epsilon: float = 0.1,
        lambda_T: float = 0.0,
        min_col_sum: float = 1e-8,
        momentum_beta: float = 0.0,
        alpha: float = DEFAULT_COUPLED_ALPHA,
        use_nnls_O: bool = False,
        perm_method: str = "brute",
        store_jpt_recon_history: bool = True,
        **_kwargs,
    ):
        self._solver = make_named_solver(
            "structured",
            K=K, max_iter=max_iter, tol=tol, simplex_proj=simplex_proj,
            rng=rng, verbose=verbose, warm_start=warm_start, init=init,
            init_epsilon=init_epsilon, lambda_T=lambda_T,
            min_col_sum=min_col_sum, momentum_beta=momentum_beta,
            alpha=alpha, use_nnls_O=use_nnls_O, perm_method=perm_method,
            store_jpt_recon_history=store_jpt_recon_history,
        )

    def fit(self, jpts: List[np.ndarray]) -> FitResult:
        return self._solver.fit(jpts)


__all__ = [
    "UncoupledCPD",
    "CoupledCPD",
    "Coupled_ALS_NNLS_CPD",
    "PINV_BCD_CPD",
    "NNLS_BCD_CPD",
    "Mirror_BCD_CPD",
    "Structured_BCD_CPD",
    "make_solver",
]
