# API reference

**Public surfaces of `hmm_lib`.** For the math and algorithms behind
these calls, see the [theory wiki](../README.md) and
[solvers overview](../solvers/overview.md).

## Top-level (`hmm_lib`)

```python
from hmm_lib import (
    HMM, sample_hmm,
    JPT, JPTKind, JPTSet, JPTBuilder,
    UncoupledCPD, CoupledCPD, PINV_BCD_CPD, BaumWelch,
)
```

Other solvers: `from hmm_lib.solvers import …`.

---

## Core — `hmm_lib.core`

### `HMM`

| Member | Description |
|--------|-------------|
| `T`, `O`, `pi` | Parameters (column-stochastic $T$, list of $O^{(n)}$, $\pi$) |
| `K`, `D`, `N` | Dimensions |
| `HMM.random(K, D, N, epsilon=…, emission_spread=…)` | Synthetic model |
| `HMM.from_matrices(T, O, pi=None)` | Wrap / project matrices; `pi=None` → stationary |
| `true_jpt(n)` | Analytical Form-2 JPT for channel `n` |

Theory: [HMM](../theory/hmm.md), [emission geometry](../theory/emission_difficulty.md).

### `sample_hmm(hmm, m)`

Draw length-`m` sequences: list of $N$ integer arrays.

### `JPT` / `JPTSet` / `JPTBuilder`

| API | Role |
|-----|------|
| `JPT(P, kind=…, m=…)` | One $(D,D,D)$ tensor |
| `JPT.unfold(mode)` | Mode-$n$ matricization |
| `JPTSet.arrays()` | `List[np.ndarray]` for solvers |
| `JPTBuilder.empirical_set(data, D=…)` | Count triples → normalized JPTs |
| `JPTBuilder.analytical_set_from_hmm(hmm)` | Ground-truth JPTs |
| `JPTBuilder.from_OTpi` / `from_factors` / `from_hmm` | Single-channel analytical |

Theory: [JPT](../theory/jpt.md).

---

## Solvers — `hmm_lib.solvers`

All CPD solvers:

```python
result = SolverClass(K=…, **kwargs).fit(jpts)  # jpts: List[(D,D,D)]
```

| Class | Notes |
|-------|-------|
| `UncoupledCPD` | Independent ALS + reconcile |
| `CoupledCPD` | Soft $\alpha$, $\rho$-averaged $T$ |
| `Coupled_ALS_NNLS_CPD` | Soft A/B/C, stacked NNLS $T$ |
| `PINV_BCD_CPD` | Hard BCD, stacked pinv $T$ |
| `NNLS_BCD_CPD` | Hard BCD, stacked NNLS $T$ |
| `Mirror_BCD_CPD` | Hard BCD, mirror + LS |
| `Structured_BCD_CPD` | $A=BG$, $C=BH$, NNLS $T$ |
| `BaumWelch` | `.fit(data, D=…)` — sequences, not JPTs |

Per-method parameters: [solvers docs](../solvers/overview.md).

### `FitResult`

| Field | Meaning |
|-------|---------|
| `T`, `O`, `pi` | Estimates |
| `loss_history` | Optional reconstruction loss curve |
| `jpt_recon_history` | Optional per-iter reconstructed JPTs |
| `T_delta_history` | $`\|T-T_{\mathrm{prev}}\|_F`$ |
| `n_iter`, `converged`, `elapsed_s` | Run metadata |
| `to_hmm()` | Wrap as `HMM` |

---

## Utils — `hmm_lib.utils`

### Metrics

| Function | Role |
|----------|------|
| `frob_rel(A, B)` | $`\|A-B\|_F/\|A\|_F`$ |
| `hmm_error(true_hmm, result)` | Paper $C(T)$, $C(O)$, total |
| `jpt_error(…)` | Relative JPT reconstruction error |
| `overlap_norm_metric(O)` | Frobenius column-overlap $\phi(O)$ |
| `emission_overlap_score(O)` | Mean off-diagonal cosine |

Theory: [norms](../math/norms.md), [emission geometry](../theory/emission_difficulty.md).

### HMM ↔ CPD / JPT

| Function | Role |
|----------|------|
| `hmm_to_cpd_factors(O, T, pi)` | Form-2 $(A,B,C)$ |
| `cpd_factors_to_hmm(lam, B, C)` | Recover $(T,O,\pi)$ |
| `reconstruct_jpt_from_OTpi(O, T, pi)` | Analytical JPT |
| `total_jpt_mismatch` / `normalized_jpt_mismatch` | Frobenius sums |

Theory: [CPD](../theory/cpd.md).

### Math / CPD ops

| Function | Role |
|----------|------|
| `proj_col_stochastic` / `proj_simplex` / `proj_col_simplex` | Projections |
| `khatri_rao` | Columnwise Kronecker |
| `als_update` | One ALS factor step |
| `cpd_reconstruct_lambda` | Weighted CP reconstruct |
| `DEFAULT_COUPLED_ALPHA` | `0.95` |

Theory: [projections](../math/projections.md), [tensor ops](../math/tensor_ops.md).

### Permutation

| Function | Role |
|----------|------|
| `align_channels_by_transition` | Cross-channel $T$ sync |
| `align_fit_result` | Align estimate to GT for metrics |
| `reconcile_uncoupled_channels` | Post-hoc Uncoupled merge |
| `TRANSITION_PERM_METHODS` | `brute`, `hungarian`, `qap`, `spectral` |

See [permutation matching](../permutation_matching.md).

### Bounds & plotting

- `compute_bound`, `compare_to_bound`, … in `utils.bounds` / metrics
- Plot helpers: `from hmm_lib.utils.plot.figures import plot_hmm, plot_hmm_comparison, plot_emission_spread_gallery, …`
  (not always re-exported from `utils.__init__`)

### Other modules

| Module | Role |
|--------|------|
| `utils.mirror_descent` | Exponentiated-gradient simplex steps |
| `utils.jpt_smoothing` | Optional Dirichlet smoothing of empirical JPTs |
| `utils.emissions.continuous` | Continuous means / $\sigma$ / binning |
