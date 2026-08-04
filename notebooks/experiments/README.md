# Experiment notebooks

Leftover questions after the main pipeline (`00`–`03`). Each notebook is a
story:

1. **Issue** — why we care  
2. **Experiment** — CLI / cached JSON / PNG / a few local plots  
3. **Metric / behaviour** — what we measure  
4. **How to continue** — defaults and next steps  

Do **not** duplicate the same PNG across many notebooks. Point at a single
owner story (or `results_browser` for a raw dump).

| Notebook | Question |
|----------|----------|
| [`jpt_sampling_and_noise.ipynb`](jpt_sampling_and_noise.ipynb) | Sampling floor vs noise bias floor; tensor gallery; $m$/$D$/$\tau$/$\varepsilon$ saturation sliders |
| [`jpt_manifold_denoising.ipynb`](jpt_manifold_denoising.ipynb) | Why $\widehat{\underline{\mathbf{P}}}$ is closer to $^{\infty}\underline{\mathbf{P}}$ than to $^{(m)}\underline{\mathbf{P}}$ |
| [`noise_bias_floor.ipynb`](noise_bias_floor.ipynb) | Solver error vs $\\sigma_n$ under clean-$O$ |
| [`sample_size.ipynb`](sample_size.ipynb) | Solver error vs $m$ (links JPT saturation explorer) |
| [`emission_spread.ipynb`](emission_spread.ipynb) | Coupling gap vs spread / $\\phi$ |
| [`transition_stickiness.ipynb`](transition_stickiness.ipynb) | Effect of $\\varepsilon$ on $T$ and paths |
| [`number_of_states.ipynb`](number_of_states.ipynb) | Effect of $K$ (matrices, paths, sweep) |
| [`pre_post_processing.ipynb`](pre_post_processing.ipynb) | Does denoise / sharpen help? |
| [`sensitivity_overview.ipynb`](sensitivity_overview.ipynb) | Index of sweep JSONs (not a claim notebook) |
| [`results_browser.ipynb`](results_browser.ipynb) | Dump of `tests/output/` |

Still missing (overnight jobs without a story yet): [`../TODO.md`](../TODO.md).

Sweep CLIs: `python -m tests.sweeps.sweep_*`.  
Analysis figure scripts: `python -m tests.analysis.*`.
