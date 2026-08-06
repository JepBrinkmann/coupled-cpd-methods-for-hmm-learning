# TODO — hmm_lib / thesis repo

Living checklist for methods, experiments, engineering, and docs.
Check items off as they land; keep bullets short and actionable.

**Current default panel:** `Uncoupled`, **`1a`**, **`1b`**, **`2c`**, **`3c`**,
**`4b`** (+ optional `BW_multistream`). Legacy Coupled = **`1a`**.
Taxonomy: [`docs/solvers/combo_taxonomy.md`](docs/solvers/combo_taxonomy.md).

---

## Recently landed (do not re-open casually)

- [x] Fit × coupling registry (`make_named_solver` / `1a`–`3h`)
- [x] Coupling **g** (`probe_consensus`); fit **3** (extrap) (`cpd_als_extrap`)
- [x] Default `align_reference="prev_T"` (match probes to previous shared $T$)
- [x] Promising panel wired in sweeps / demo (`1a` always injected)
- [x] Demo pipeline → Uncoupled, 1a, 1b, 2c, 3c, **4b** (+ BW)
- [x] Fit **4** `sync_cpd` promoted (pairwise same-time sync on $O$)
- [x] Plot styles: per-method colour / marker / **linestyle**; taxonomy legends
- [x] JPT notation: $^{(m)}\underline{\mathbf{P}}$, $^{\infty}\underline{\mathbf{P}}$,
      $\widehat{\underline{\mathbf{P}}}$ + manifold denoising theory/notebook
- [x] Root README + solver docs rewritten around fit × coupling

---

## Methods — next robustness / design

Overlapping emissions (low `emission_spread`, additive observation noise)
remain the main failure wall. Ideas still open:

- [ ] **Channel weights \(w_n\)** — implemented; mild panel mixed / fragile
      (especially extrap). Keep default **off**. Only revisit under
      heterogeneous channel quality / noise. Docs:
      [`channel_weights.md`](docs/solvers/channel_weights.md).
- [ ] **Cross-channel lag-1 joints** — empirical
      \(P(Y_t^{(n)}, Y_{t+1}^{(n')})\) (mixes \(O^{(n)}, T, O^{(n')}\)).
      Closest moment-side analog of BW soft transition counts across
      channels. Fit-block or coupling target for hard \(T\) / low gap.
      Higher priority than same-time triplets.
- [ ] **Same-time cross-channel triplets** *(lower priority)* —
      \(P(Y_t^{(n)}, Y_t^{(n')}, Y_t^{(n'')})
      =\sum_k\pi_k O^{(n)}_{ak}O^{(n')}_{bk}O^{(n'')}_{ck}\).
      Stronger product-\(O\) ID than pairwise sync; \(D^3\) per channel
      triple. Extend sync-style blend after lags are sketched.
- [ ] **Same-time \(D^N\) / TT / two-part estimator** *(theory + small dense probe)* —
      joint $M$ for aligned $\{O^{(n)}\}$ (no dense $D^N$ at scale) + long-horizon
      $T$. Briefing Ch. 5–10:
      [`docs/theory/briefing_cpd_cross_channel.md`](docs/theory/briefing_cpd_cross_channel.md).
      Small dense probe: `tests/smoke/smoke_same_time_cpd.py` (+ `same_time_budget`
      cancel when $D^N$ too large).
- [ ] **`STDecode` under hard regimes** — same-time CPD on $M$ + consensus
      MAP decode→$T$ (:class:`~hmm_lib.solvers.st_decode.STDecode`, standard
      ``FitResult``). Likely wins when emissions overlap / noise hurts
      temporal JPTs, but slower and needs more samples (dense $D^N$ + long
      path). Demo has it on mild $m{=}10^8$; sweep low `emission_spread` /
      noise vs Uncoupled/`4b`/BW before promoting. Smokes:
      `smoke_same_time_cpd`, `smoke_decode_count_T`.
- [ ] **Adaptive / swept \(\alpha\) (and \(\rho\))** on fit **1** / **4** —
      default \(\alpha=0.95\) is too ALS-heavy in hard regimes; schedule from
      an overlap diagnostic. Main sweeps freeze these today.
- [ ] **Stronger \(T\) priors** — beyond \(\lambda_T I\): diagonal dominance,
      Dirichlet on columns, entropy.
- [ ] **CPD → short multistream BW refine** (or BW warm-start → BCD) —
      hybrid uses product-emission likelihood without full FB on all \(m\).
- [ ] **Identifiability diagnostics** — flag near-collinear emission columns;
      optional state merge / \(\hat K\) reduction.
- [x] **Cross-channel pairs + sync** — pairwise same-time joints + fit **4**.
- [ ] **Noise handling (honest)** — no free lunch recovering clean \(O\)
      without a noise model. Keep sharpening / denoise as ablations
      (`jpt_noise_recovery`, `pre_post_processing`); prefer modelling noise
      or BW when sensor noise is real.
- [ ] Stress tests: **heterogeneous channel quality** (some clean, some junk).
- [ ] Screen remaining mild-strong cells not yet on the axis panel
      (**1c–1f**, **4\***, **g** couplings) via
      `sweep_combo_hard` → promote winners ([promising plan](docs/solvers/promising_sweep_plan.md)).

---

## Experiments / analysis gaps

### Promising-panel coverage

Legacy axes often store `{Uncoupled, 1a, 1b, 2b}`. Target panel is
`{Uncoupled, 1a, 1b, 2c, 3c}` — re-run or extend where missing.

- [ ] Finish / re-plot **spread** with **2c/3c** under promising panel
      (old `best_combos_spread` retired → `tests/output/obsolete/`)
- [ ] Re-run defining axes under promising panel: spread, noise, samples,
      states, $\varepsilon$, $D$, $N$ ([promising_sweep_plan](docs/solvers/promising_sweep_plan.md));
      live JSONs had mislabeled `3c`(=bcd/pinv) stripped — resume fills real extrap `3c`
- [ ] `sweep_combo_hard` with extrap **6a–6f** (+ consensus **g** where useful);
      promote winners onto overnight axes
- [ ] Wire `--include-bw` into overnight recipes where runtime allows

### Other experiment gaps

- [ ] **Noise sweep protocol** — score vs **clean** \(^{\infty}\underline{\mathbf{P}}\) /
      clean \(O\); data with \(\sigma_{\mathrm{eff}}\). Re-run full grids after
      protocol fixes; do not mix old “noisy-\(O\) as GT” JSON.
- [ ] **Accuracy–time Pareto** — **1a/1b/2c/3c** vs `BW_multistream`
      (error vs wall time and vs \(m\)).
- [ ] Sweep **\(\alpha,\rho\)** on fit **1** (and struct \(\alpha\)) on
      spread / noise axes.
- [ ] **Misspecified \(\hat K\neq K\)**; optional held-out log-likelihood /
      Viterbi beside \(C(T)+C(O)\).
- [ ] Interaction sweeps: \(\varepsilon\times m\), spread \(\times N\).
- [ ] Warm-start vs cold-start for **1b/2c/3c** (from **1a**) when ranking.

Notebook stories still missing: [`notebooks/TODO.md`](notebooks/TODO.md)
(add `jpt_manifold_denoising` is done; still need alphabet / channels /
hard variants / \(\lambda_T\) / permutation / Pareto notebooks).

---

## Library / engineering

- [x] Implement channel-weighted losses / \(T\) aggregation (API + tests).
      Bool `use_channel_weights`; soft + stacked couplings.
- [ ] Expose / document JPT Dirichlet smoothing in sweep CLI if useful.
- [ ] Init / `n_init` story for BW and CPD (multi-start in hard regimes).
- [ ] Keep permutation backends documented; QAP defaults for \(K\ge 7\).
- [ ] Sweep explorer / JSON: schema note for `score_target` and method IDs
      so `--resume` cannot mix legacy vs taxonomy semantics.
- [ ] Migrate remaining sweep JSON keys / plot scripts that still assume
      `Coupled` / `PINV_BCD` names (`tests/analysis/migrate_method_names.py`).

---

## Documentation

### Narrative / content

- [ ] Document clean-\(O\) noise protocol and why multistream BW ≫
      independent BW under product emissions.
- [ ] Framing: moment methods (fit × coupling) vs BW MLE — regimes and
      Pareto, not “beats BW everywhere.”
- [ ] Captions on figures: enough hyperparameters + combo IDs to reproduce
      from JSON.
- [ ] Keep legacy solver pages (`coupled.md`, `hard_bcd.md`, …) thin shims
      that point at taxonomy IDs (mostly done; prune duplicate math if it drifts).

### Visuals (curate into `docs/assets/` when sweeps exist)

Prefer reusing `tests/output/…`; PNG ~150 DPI; 1–2 panels per page; link
full galleries to notebooks / Streamlit.

```
docs/assets/
  theory/   solvers/   sweeps/   analysis/
```

| Priority figures | Source / home |
|------------------|---------------|
| Method comparison (1a/1b/2c/3c) | demo / `benchmark_many_seeds` → solvers/overview |
| Error vs emission spread | `sweep_emission_spread` / `best_combos_spread` |
| Error vs noise (clean GT) | `sweep_noise` |
| Floor vs \(m\); manifold denoising | `jpt_vs_samples` / `jpt_manifold_denoising` → theory/jpt |
| Combo mild heatmaps | `coupled_combo_mild_heatmaps` → combo_taxonomy |
| BW vs CPD time/accuracy | `sweep_samples --include-bw` |

- [ ] `docs/assets/` curated set + docs index points at gallery
- [ ] Consistent plotting style (colours / markers / **linestyles** —
      largely done in `hmm_lib.utils.plot.style`)

### Sweep → docs mapping

| Artifact | Docs home |
|----------|-----------|
| `sweep_emission_spread` / best_combos | overview, promising plan |
| `sweep_samples` | jpt, baum_welch, overview |
| `sweep_noise` | experiments, overview (robustness) |
| `sweep_epsilon` / states / emissions / channels | overview / gallery |
| `sweep_combo_hard` / mild heatmaps | combo_taxonomy, fit/coupling blocks |
| `jpt_vs_samples` / manifold notebook | theory/jpt |
| demo `01`–`06_*` | hmm, jpt, quickstart |

---

## Done-when (near-term)

- [ ] Defining axes re-swept (or clearly resumed) under
      `Uncoupled, 1a, 1b, 2c, 3c` (+ BW where claimed).
- [ ] Hard combo screen → promote ≥1 new winner beyond 2c/3c if any.
- [ ] Robustness: channel weights **or** CPD↔BW hybrid prototyped on
      spread/noise.
- [ ] Clean-\(O\) noise + spread Pareto plots with taxonomy legends in docs.
- [ ] Docs explain failure modes (overlap, rank deficiency) and mitigations.
