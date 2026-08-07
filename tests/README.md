# Tests layout

```
tests/
  common/          Shared sweep / cache / checkpoint helpers
  sweeps/          Parameter sweeps
  demos/           End-to-end demo (test_pipeline.py, demo_pipeline.ipynb)
  smoke/           Fast combo / method smoke scripts
  unit/            Small regression checks
  analysis/        Studies, panel plots, notebooks helpers
  overnight/       Batch runners + overnight.md
  output/
    data/
      sweeps/      JSON checkpoints + *_fits/ NPZs
      analysis/    analysis JSON / NPZ / logs
      overnight/   overnight run logs
      jpt_cache/   regenerable problem cache
      demo_runs/   demo fit checkpoints
    plots/
      sweeps/      sweep_*.pdf (+ *_box.pdf)
      analysis/    analysis figures
      demos/       pipeline PNGs
```

Tutorial curriculum (HMM → CPD): [`../notebooks/`](../notebooks/README.md).

## Jupyter notebooks

Explanations with LaTeX math and **inline** plots. See
[notebooks/README.md](../notebooks/README.md).

```bash
jupyter lab notebooks/00_math_foundations.ipynb
jupyter lab notebooks/03_solvers.ipynb
jupyter lab tests/demos/demo_pipeline.ipynb
jupyter lab notebooks/experiments/results_browser.ipynb
```

Experiment notebooks prefer `tests/output/data/sweeps/sweep_*.json`
and **plot from that data** (not from saved PNGs). Mini sweep notebooks only
refit when the JSON is missing (`FORCE_RERUN = True` to force). Demos/analysis
still use PNG fallback until they grow JSON logs.

## Standard CP sweeps

**Competitive overnight panel** (stability screen + sync mild):

```bash
export THESIS_CP_METHODS=Uncoupled,1a,1b,1h,2b,2d,3b,3h,4b,4h
```

| Fit | Combos on panel |
|-----|-----------------|
| **1** als | `1a`, `1b`, `1h` |
| **2** struct | `2b`, `2d` |
| **3** extrap | `3b`, `3h` |
| **4** sync | `4b`, `4h` (+ `cross_pairs` from sequences) |

Plus `Uncoupled`. `1a` is always kept as the coupled baseline.
Override with `THESIS_CP_METHODS=…`. Status of every block:
[`docs/solvers/combo_taxonomy.md`](../docs/solvers/combo_taxonomy.md).

**Isolated vs scaled** companion sweeps (`--companion-scaling scaled`):
states and emissions run both modes overnight — see
`tests/common/sweep_scaling.py` and
[`docs/solvers/promising_sweep_plan.md`](../docs/solvers/promising_sweep_plan.md).

Cross-channel $T$-alignment uses the support-size **ladder** (identity →
swaps → …; exact through $K\le 8$, then QAP). See
[`permutation_matching.md`](../docs/solvers/permutation_matching.md).

Run from the **repository root** (`~/Desktop/Thesis`). Use **dots** in the module
path, not slashes:

```bash
# correct
python -m tests.sweeps.sweep_samples --m-min 10000 --m-max 10000000 --num-points 20 --runs 20

# also works (direct script)
python tests/sweeps/sweep_samples.py --m-min 10000 --m-max 10000000 --num-points 20 --runs 20
```

```bash
python -m tests.sweeps.sweep_states
python -m tests.sweeps.sweep_emissions
python -m tests.sweeps.sweep_channels
python -m tests.sweeps.sweep_samples
python -m tests.sweeps.sweep_epsilon
python -m tests.sweeps.sweep_emission_spread
python -m tests.sweeps.sweep_noise
python -m tests.sweeps.sweep_lambda_T
python -m tests.sweeps.sweep_spread_lambda
```

Continuous→bin additive noise (variance ratio \(\sigma_n^2/\sigma_{\mathrm{sig}}^2\)
from 0 to 5, 20 points)::

```bash
python -m tests.sweeps.sweep_noise --num-points 20 --runs 20
# crash-safe resume / replot:
python -m tests.sweeps.sweep_noise --resume
python -m tests.analysis.replot_sweep tests/output/data/sweeps/sweep_noise.json
```

Sweeps write per-trial JSON next to the PDF (e.g. `sweep_noise.json`) and
accept `--resume` / `--replot-from`.

Final figures (via `plot_sweep`): 2×1 **error / runtime** mean±std
(`tests/output/plots/sweeps/sweep_*.pdf`) and companion **boxplots**
(`…/sweep_*_box.pdf`, stacked 2×1 error above runtime; Tukey whiskers;
markers = outliers only).
Std / whiskers need `runs>1`. Per-trial GT-aligned fit artifacts go under
`tests/output/data/sweeps/<name>_fits/`.

Method colours / markers are shared across sweeps, demos, and analysis
via `hmm_lib.utils.plot.style` (MATLAB ColorOrder + fixed markers per
solver, so legends stay readable without relying on colour alone).

### Permutation matching (aligners only)

Cross-channel \(T\) alignment backends (`brute` / `hungarian` / `qap` /
`spectral`), benchmarks, and the recommended **ε × observation-noise**
protocol (high fixed \(m\ge 10^6\); not the same as ε×m) are documented in
[`docs/solvers/permutation_matching.md`](../docs/solvers/permutation_matching.md).
Default in code: brute for \(K\le 6\), qap for \(K\ge 7\).

```bash
# ε×noise heatmaps (K=4,6,8) + accuracy/time vs K
python -m tests.sweeps.sweep_permutation
python -m tests.sweeps.sweep_permutation --only heatmap --runs 5
python -m tests.sweeps.sweep_permutation --only k-curve --runs 5
# outputs: tests/output/data/sweeps/permutation/ (JSON)
#          tests/output/plots/sweeps/permutation/ (figures)
```


All sweeps accept either an explicit value list (`--K-values 2 3 4`) or a range
(`--K-min 2 --K-max 10 --num-points 20`), plus `--runs N` for trials per point.

Optional classical baseline (multistream Baum–Welch, off by default)::

```bash
python -m tests.sweeps.sweep_emission_spread --include-bw --runs 5 --m 50000
python -m tests.sweeps.sweep_samples --include-bw --bw-max-samples 100000 --runs 5
```

`--bw-max-iter` (default 100) and `--bw-max-samples` (default: full `m`) control BW cost.
Not wired into `sweep_alpha_lambda_structured` (Structured-only α×λ grid).

## Spread × λ_T comparison (Uncoupled, Coupled, PINV_BCD)

```bash
python -m tests.sweeps.sweep_spread_lambda \
  --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs 10 --m 100000
```

Default PINV_BCD λ_T grid: `1e-4 1e-3 1e-2 1e-1 1e0 1e1 1e2`.

## PINV_BCD variant comparison (no warm-start)

```bash
python -m tests.sweeps.sweep_hard_variants \
  --spread-min 0.8 --spread-max 1.6 --num-points 12 --runs 15 --m 100000
```

Compares: Coupled (baseline), PINV_BCD, PINV_BCD_Lambda, NNLS_BCD, Mirror_BCD, Structured_BCD.

## Demo pipeline

```bash
python tests/demos/test_pipeline.py --save
python tests/demos/test_pipeline.py --emission-spread 1.0 --hard-lambda-T 0.1
```

## Analysis

**HMM data overview** — multichannel emissions, traces, $T$, state path
(`tests/analysis/hmm_data_overview.py`; $T\propto I+\varepsilon|Z|$, default $\varepsilon=0.2$, $m=1000$):

```bash
python -m tests.analysis.hmm_data_overview
```

Writes `tests/output/plots/analysis/hmm_data_overview.png`.

**JPT vs samples** — normalised empirical vs **clean** true JPT error vs `m`
(`tests/analysis/jpt_vs_samples.py` — 1×2: vary \(D\) at \(\sigma_n=0\);
vary \(\sigma_n\) at fixed \(D\).  Data use \(\sigma_{\mathrm{eff}}\); never
score against noisy \(O\)):

```bash
python -m tests.analysis.jpt_vs_samples
python -m tests.analysis.jpt_vs_samples --D-values 10 30 50 --m-max 1000000 --n-points 15
```

Writes `tests/output/plots/analysis/jpt_vs_samples.png`.  Same clean-\(O\)
protocol as `tests/sweeps/sweep_noise.py` (regression:
`tests/unit/test_clean_O_protocol.py`).

Walkthrough notebook (HMM data + samples + gallery + recovery)::

```bash
jupyter notebook notebooks/experiments/jpt_sampling_and_noise.ipynb
```

**JPT noise tensors** — true vs empirical JPTs under additive noise
(`tests/analysis/jpt_noise_tensors.py`):

```bash
python -m tests.analysis.jpt_noise_tensors
```

Writes `tests/output/plots/analysis/jpt_noise_tensors.png`.

**Noise recovery** — sharpen empirical JPTs / denoise continuous \(y\)
before binning, score vs clean $^{\infty}\underline{\mathbf{P}}$
(`tests/analysis/jpt_noise_recovery.py`):

```bash
python -m tests.analysis.jpt_noise_recovery
python -m tests.analysis.jpt_noise_recovery --m 2000000 --n-trials 5
```

Writes `tests/output/plots/analysis/jpt_noise_recovery.png`.

**Multi-seed benchmark:**

```bash
python -m tests.analysis.benchmark_many_seeds --n-trials 1000
```

PINV_BCD defaults to **cold start** in all sweeps (no Coupled warm-start).

Run scripts from the repository root (`pip install -e .` recommended).
Direct paths and `python -m ...` both work via `tests/_bootstrap.py`.

## Overnight batch (~12–18 hours full at m=1e6 / 10 runs; ~half per phase)

**Runbook (start / stop / resume / memory cap):**
[`tests/overnight/overnight.md`](overnight/overnight.md) — prefer systemd with `MemoryMax≈7G`
(half of ~14 GiB) so the desktop stays usable.

```bash
bash tests/overnight/run_overnight.sh --list
bash tests/overnight/run_overnight.sh --phase 1          # today
bash tests/overnight/run_overnight.sh --phase 2          # tomorrow
# or detached (no RAM cap — see overnight.md for systemd):
nohup bash tests/overnight/run_overnight.sh --phase 1 >> tests/output/data/overnight/nohup.log 2>&1 &
```

Runs large-run sweep recipes (see `tests/overnight/run_overnight.sh`):

- **phase 1:** states, emissions, epsilon, emission_spread, noise, lambda_T
- **phase 2:** samples, channels, hard_variants, spread_lambda,
  spread_lambda_structured, alpha_lambda_structured

Defaults: `RUNS=20`, `M=1000000`, `INCLUDE_BW=1` (20 grid points). Pick jobs with
`--only noise,states`. Later bump runs via `RUNS=30 bash …` (JSON `--resume`
appends trials). Optional skips: `SKIP_CHANNELS=1`, …

Browse saved sweeps + fit histories::

```bash
.venv/bin/streamlit run tests/analysis/sweep_explorer.py
```

Analysis scripts (`jpt_vs_samples`, `benchmark_many_seeds`) are **not** included;
run those separately if needed.
