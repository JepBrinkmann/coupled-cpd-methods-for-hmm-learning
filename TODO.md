# TODO — hmm_lib / thesis repo

Living checklist for methods, experiments, engineering, and docs.
Check items off as they land; keep bullets short and actionable.

---

## Methods — robustness to overlapping emissions / noise

Overlapping emissions (low `emission_spread`, additive observation noise) are
a main failure wall: near-collinear \(O\) columns → ill-conditioned / near
rank-deficient CPD; exact duplicate emissions are non-identifiable (states
can be merged). More \(N\) (with *different* overlaps) and more \(m\) help
but do not fix exact collisions. Ideas to pursue:

- [ ] **Channel weights \(w_n\)** — down-weight high-overlap / high-residual
      channels in stacked \(T\) updates and Coupled \(T\) averaging
      (separability: column TV/Hellinger, \(\sigma_{\min}(O^{(n)})\), or
      per-channel JPT residual). Natural fit for PINV/NNLS BCD + Coupled.
- [ ] **Adaptive / swept Coupled \(\alpha\) (and \(\rho\))** — default
      \(\alpha=0.95\) is too ALS-heavy in hard regimes; lower \(\alpha\) or
      schedule from an overlap diagnostic. Main sweeps freeze these today.
- [ ] **Stronger \(T\) priors** — beyond \(\lambda_T I\): diagonal dominance,
      Dirichlet on columns, entropy; stabilize underdetermined \(T\) when
      \(O\) barely identifies states.
- [ ] **CPD → short multistream BW refine** (or BW warm-start → BCD) —
      hybrid uses product-emission likelihood without full FB on all \(m\).
- [ ] **Identifiability diagnostics** — flag near-collinear emission
      columns; optional state merge / \(\hat K\) reduction instead of
      silent failure.
- [ ] **Cross-channel moments** — synchronized multi-channel short windows
      or pairwise joints (same reason multistream BW beats univariate).
- [ ] **Noise handling (honest)** — do *not* expect to recover clean \(O\)
      from noisy data without a noise model. Useful experiments:
      JPT **sharpening** / thresholding / CP-projection (noise already
      flattens tensors — opposite of Dirichlet smoothing); continuous
      pre-denoisers (TV / median / Wiener / k-means snap) before binning
      (`jpt_noise_recovery`); optional parametric noise + fit effective
      emissions; SNR-based \(w_n\). Treat model-free denoise→CPD as an
      ablation, not a free lunch.
- [ ] Stress tests: **heterogeneous channel quality** (some clean, some
      junk), not only \(N\) equally hard channels.

---

## Experiments / analysis gaps

- [ ] **Noise sweep protocol** — score vs **clean noiseless** HMM; data
      corrupted with \(\sigma_{\mathrm{eff}}=\sqrt{\sigma_{\mathrm{sig}}^2+\sigma_n^2}\)
      (`score_target: clean_O` in `sweep_noise`). Re-run full grids after
      the protocol fix; do not mix with old “noisy-\(O\) as GT” JSON.
- [ ] **Accuracy–time Pareto** — CPD vs multistream BW (error vs wall time
      and vs \(m\)); BW with/without `--bw-max-samples`.
- [ ] **Fair BW baseline** — multistream only for multivariate claims;
      keep independent BW as Uncoupled-style ablation.
- [ ] Sweep **Coupled \(\alpha,\rho\)** on spread / noise axes (not only
      Structured \(\alpha\times\lambda\)).
- [ ] **Misspecified \(\hat K\neq K\)**; optional held-out log-likelihood
      / Viterbi accuracy beside \(C(T)+C(O)\).
- [ ] Interaction sweeps: \(\varepsilon\times m\), spread \(\times N\).
- [ ] Hard BCD **warm-start vs cold-start** comparison when ranking methods.
- [ ] Wire `--include-bw` into overnight recipes where runtime allows.

---

## Library / engineering

- [ ] Implement channel-weighted losses / \(T\) aggregation (API + tests).
- [ ] Expose / document JPT Dirichlet smoothing in sweep CLI if useful.
- [ ] Init / `n_init` story for BW and CPD (multi-start in hard regimes).
- [ ] Keep permutation backends documented; QAP defaults for \(K\ge 7\).
- [ ] Sweep explorer / JSON checkpoints: schema note for `score_target`
      and other protocol flags so `--resume` cannot mix semantics.

---

## Documentation

### Narrative / content

- [ ] Document clean-\(O\) noise protocol and why multistream BW ≫
      independent BW under product emissions.
- [ ] Framing: CPD as moment methods vs BW MLE — regimes and Pareto, not
      “beats BW everywhere.”
- [ ] Captions on figures: enough hyperparameters to reproduce from JSON.

### Visuals (curate into `docs/assets/` when sweeps exist)

Prefer reusing `tests/output/…`; PNG ~150 DPI; 1–2 panels per page; link
full galleries to notebooks / Streamlit.

```
docs/assets/
  theory/   solvers/   sweeps/   analysis/
```

| Priority figures | Source / home |
|------------------|---------------|
| Method comparison bar/box | demo / `benchmark_many_seeds` → solvers/overview |
| Error vs emission spread (+ BW) | `sweep_emission_spread` |
| Error vs noise (clean GT) | `sweep_noise` |
| Floor vs \(m\); noise tensor gallery | `jpt_vs_samples` / `jpt_noise_tensors` → theory/jpt |
| Hard BCD variants | `sweep_hard_variants` |
| BW vs CPD time/accuracy | `sweep_samples --include-bw` |
| Taxonomy / Form-2 / product-emission sketches | hand or TikZ if no sweep fig |

Per-page detail (theory/solvers/usage figure checklist) can stay as
sub-bullets when editing those docs; do not block method work on filling
every didactic cartoon.

- [ ] `docs/assets/` curated set + docs index points at gallery
- [ ] Consistent plotting style (`hmm_lib.utils.plot.figures` / sweeps)

### Sweep → docs mapping (paste when ready)

| Artifact | Docs home |
|----------|-----------|
| `sweep_emission_spread` | overview, hard_bcd, coupled |
| `sweep_samples` | jpt, baum_welch, overview |
| `sweep_noise` | experiments, overview (robustness) |
| `sweep_epsilon` / states / emissions / channels | overview / gallery |
| `sweep_lambda_T` / hard_variants / spread_lambda* | hard_bcd, structured |
| `jpt_vs_samples` / `jpt_noise_tensors` | theory/jpt |
| demo `01`–`06_*` | hmm, jpt, quickstart |

---

## Done-when (near-term)

- [ ] Robustness items: at least channel weights **or** CPD↔BW hybrid
      prototyped and swept on spread/noise.
- [ ] Clean-\(O\) noise + spread sweeps with BW on Pareto plots in docs.
- [ ] Docs explain failure modes (overlap, rank deficiency) and mitigations.
