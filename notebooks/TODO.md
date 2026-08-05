# Experiment notebook TODO

Each overnight sweep (and a few analysis scripts) should become a **story**
under `experiments/`: issue → experiment → metric → how to continue.
Add **explanatory plots** with existing helpers (`plot_hmm`,
`sample_hmm_fast(..., return_states=True)`, `plot_hmm_data_overview`,
`plot_emission_spread_gallery`, …) — not only the sweep JSON curve.

## Have a notebook (keep in sync with data)

| Notebook | CLI / figures |
|----------|----------------|
| `jpt_sampling_and_noise.ipynb` | `jpt_vs_samples`, `jpt_noise_tensors`, `jpt_noise_recovery` |
| `jpt_manifold_denoising.ipynb` | manifold / sampling-floor theory (live fit vs \(m\)) |
| `noise_bias_floor.ipynb` | `sweep_noise` |
| `sample_size.ipynb` | `sweep_samples` |
| `emission_spread.ipynb` | `sweep_emission_spread` |
| `transition_stickiness.ipynb` | `sweep_epsilon` |
| `number_of_states.ipynb` | `sweep_states` |
| `pre_post_processing.ipynb` | `jpt_noise_recovery` |

## Still to write (CLI already exists)

| Proposed notebook | Issue (one line) | CLI | Suggested extra plots |
|-------------------|------------------|-----|------------------------|
| `alphabet_size.ipynb` | Effect of $D$ (bin resolution) | `sweep_emissions` | two $O$ heatmaps at small vs large $D$; one JPT slice each |
| `number_of_channels.ipynb` | Value of extra views $N$ | `sweep_channels` | `plot_hmm` with $N=2$ vs $N=5$; coupling gap callout |
| `hard_bcd_variants.ipynb` | Cold-start **3\*** / **4\*** vs **1a** when hard | `sweep_hard_variants` | link gallery fit-vs-truth for one hard seed |
| `lambda_T_regularisation.ipynb` | Identity shrink on $T$ | `sweep_lambda_T`, `sweep_spread_lambda*` | $T$ before/after shrink cartoon |
| `structured_alpha_lambda.ipynb` | Struct fit $(\\alpha,\\lambda_T)$ (**4b**/couplings) | `sweep_alpha_lambda_structured` | heatmap from JSON |
| `combo_hard_screen.ipynb` | Promote winners beyond `1a/1b/2c/3c` | `sweep_combo_hard` | mild heatmap + hard table |
| `permutation_matchers.ipynb` | Alignment can dominate $C(T)$ | `sweep_permutation` | two $T$s related by a known perm + matcher table |

## Other stories (partially in pipeline / demos)

| Proposed | Issue |
|----------|-------|
| `cpd_vs_baumwelch_fairness.ipynb` | Redo multi-seed with **all** current methods + multistream BW |
| `overlap_phi_calibration.ipynb` | Error / time vs target $\\phi^\\star$ (calibrate spread) |
| `init_and_local_minima.ipynb` | Multi-init protocol for CPD / EM |
| `runtime_vs_accuracy.ipynb` | Pareto plot wall-clock vs $C_{\\mathrm{total}}$ |

## Story checklist

- [ ] Title is a question  
- [ ] Issue / Experiment / Metric / How to continue  
- [ ] Exact CLI + JSON / PNG paths  
- [ ] At least one **explanatory** figure beyond the sweep curve  
- [ ] No duplicate ownership of the same PNG (link instead)  
- [ ] Link `docs/theory/*` or `docs/solvers/*`  
