# Promising-method sweep coverage

Status of axis sweeps for the **promising** fit×coupling panel
(taxonomy **v2**). See [`combo_taxonomy.md`](combo_taxonomy.md).

| Layer | Example |
|-------|---------|
| Data key | `1a`, `1b`, `2c`, `3c` |
| Legend | `1a — als/soft` |

Competitive fits: **1** `als` / **2** `struct` / **3** `extrap`.
Couplings **a**–**h**: `soft`, `nnls`, `pinv`, `mirror`, `manifold`,
`form2`, `consensus`, `perm_joint`.
Fit **1** and coupling **a** are frozen.

Standalones: `Uncoupled`, `BW_multistream`.

---

## Promising set

Chosen from `tests/output/data/analysis/coupled_combo_mild.json` /
`…_heatmaps.png` ($K{=}4$, $D{=}30$, $N{=}5$, $m{=}10^6$, 5 runs), with
liberty for regimes the mild panel does not stress.

### Core (run these)

Mild $C_{\mathrm{total}}$ = median over 5 runs.

| ID | Legend | Mild $C_{\mathrm{total}}$ | Notes |
|----|--------|---------------------------|-------|
| **1a** | als/soft | $0.105$ | Paper baseline; **worst** cell in the fit-1 row |
| **1b** | als/nnls | $0.027$ | Best stacked pairing under fit 1; hard-spread champ historically |
| **1c–1f** | als/{pinv,mirror,manifold,form2} | $0.030$–$0.035$ | Tight cluster |
| **1g** | als/consensus | $0.070$ | Soft-ish; screen on noise / heterogeneous $N$ |
| **1h** | als/perm_joint | $0.0145$ | Best median in the row; fat tail (mean $0.032$) |
| **2a** | struct/soft | $0.039$ | **Fifth** in the fit-2 row — not a strong cell |
| **2b** | struct/nnls | $0.102$ | Legacy Structured; NNLS fights this fit |
| **2c** | struct/pinv | $0.031$ | **On axis panel**; best stacked pairing under fit 2 |
| **2d/2g** | struct/{mirror,consensus} | $0.036$ | Mid-row |
| **2f** | struct/form2 | $0.042$ | Behind **2a** |
| **2e** | struct/manifold | $0.260$ | Worst competitive cell measured |
| **2h** | struct/perm_joint | $0.0155$ | Best cell in the row, by a clear margin |
| **3a** | extrap/soft | $0.103$ | Soft is the outlier again |
| **3b** | extrap/nnls | $0.0176$ | ≈ **3c**; may win off-mild |
| **3c–3g** | extrap/{pinv,mirror,manifold,form2,consensus} | $0.0172$–$0.0189$ | **3c** on axis panel; **3g** has the best mean |
| **3h** | extrap/perm_joint | $0.0144$ | Best median overall |

The pattern to carry into harder regimes: **h** wins every row, soft
(**a**) loses every row except fit 2, and fit **3** flattens the coupling
choice almost entirely.

**Multi-regime stability screen.** Before locking overnight spares, run

```bash
python tests/smoke/smoke_combo_stability.py --runs 3 --max-iter 500
```

→ `tests/output/data/analysis/combo_stability_{tables.txt,json}`. Ranks
competitive **1–3 × a–h** across mild / hard-spread / high-ε / low-\(m\) /
more-states; recommends top couplings per fit by mean-then-worst error.

### Experimental (registry only — not axis defaults)

Two independent lists — **fits** `delayed`, `bcd`, `joint`, `moment_em`,
`cyclic`, `form2_mm`; **couplings** `soft_perm`, `struct_T`, `em_bridge`.
Any fit pairs with any coupling, so the interesting experimental cells
are usually mixed (e.g. `bcd+stacked_nnls`, `cpd_als+em_bridge`), not
experimental × experimental.

To include them in a smoke run:

- `--include-experimental` adds the experimental **fits** only.
- Experimental **couplings** must be named:
  `--couplings soft_perm struct_T em_bridge` (they are not in
  `COUPLING_BLOCK_ORDER`, so nothing adds them for you).

See [combo taxonomy — experimental](combo_taxonomy.md#experimental-kept-out-of-sweeps--demos).

---

## Axis panel going forward

Default overnight panel (combo stability screen, 2026-08-05):

```bash
export THESIS_CP_METHODS=Uncoupled,1a,1b,1h,2b,2h,3b,3h
```

(`1a` is still auto-injected if omitted.) Optional BW: `INCLUDE_BW=1`
`BW_RUNS=5` (first five trials per grid point; resume can backfill later).

### Isolated vs scaled companion sweeps

Some axes confound when other parameters stay fixed:

| Sweep | Isolated issue | Scaled companion (`--companion-scaling scaled`) |
|-------|----------------|--------------------------------------------------|
| **states** `K` | `D=30` → overlap at `K=9` (`D/K` too small) | `D ≥ max(30, 5K)`, `m ∝ K` |
| **emissions** `D` | fixed `m` → sparse JPT at large `D` | `m ∝ D³` (sampling-floor scaling) |
| **samples** `m` | — | none (m is the axis) |
| **channels** `N` | wall time ∝ `N` | none (per-channel `m` kept fair) |
| **epsilon**, **spread** | axis is the stress | none |
| **noise** | fixed `m` at high noise | `m ∝ (1 + σ_n²/σ_sig²)` |

Overnight runs both where marked: e.g. `sweep_states.json` + `sweep_states_scaled.json`.
See `tests/common/sweep_scaling.py`.

Baselines when present: **Uncoupled**, **BW_multistream** (`BW_RUNS` caps trial count;
`BW_MAX_TRIAL_SEC` skips BW for larger `m` once a trial exceeds the budget; resume
to add more BW trials or lower-variance CP runs later).

**Archived overnight collision (resolved 2026-08-04).** Pre-fix axis
artifacts keyed as `3c` were actually `PINV_BCD` (`bcd+stacked_pinv`).
They were renamed and moved to
`tests/output/obsolete/mislabeled_3c_was_bcd_pinv/`; live sweep JSONs had
that series stripped. `fit_cp_methods` now builds **`3c` = extrap/pinv**.
Experimental BCD uses registry keys `bcd+stacked_*` (see
`HARD_VARIANT_IDS`), never taxonomy `3*`.

**Big runs vs demos.** Overnight / axis sweeps use the promising panel
only (`Uncoupled, 1a, 1b, 2c, 3c`). Experimental fits/couplings stay in
code and in the mild combo heatmap / targeted demos for comparison — not
in long extreme-regime sweeps.

`best_combos_spread` is retired (parked under `tests/output/obsolete/`).

---

## See also

- [Combo taxonomy](combo_taxonomy.md)
- Obsolete artifacts: `tests/output/obsolete/README.md`
