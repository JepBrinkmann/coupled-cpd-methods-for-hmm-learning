# Promising-method sweep coverage

Status of axis sweeps for the **competitive** fit×coupling panel
(taxonomy **v2**). Status legend and full block lists:
[`combo_taxonomy.md`](combo_taxonomy.md).

| Layer | Example |
|-------|---------|
| Data key | `1a`, `1b`, `1h`, `2b`, `2d`, `3b`, `3h`, `4b`, `4h` |
| Legend | `4b — sync/nnls` |

**Competitive:** fits **1**–**4** (`als`, `struct`, `extrap`, `sync`);
couplings **a**, **b**, **d**, **h** (`soft`, `nnls`, `mirror`,
`perm_joint`). Fit **1** and coupling **a** are frozen.

Standalones: `Uncoupled`, `BW_multistream`, `STDecode`.

---

## Competitive overnight / sweep panel

```bash
export THESIS_CP_METHODS=Uncoupled,1a,1b,1h,2b,2d,3b,3h,4b,4h
```

| Fit | Panel couplings | Why |
|-----|-----------------|-----|
| **1** als | `1a`, `1b`, `1h` | paper baseline + best stacked / perm_joint |
| **2** struct | `2b`, `2d` | multi-regime stability top 2 (not mild-best `2c`/`2h`) |
| **3** extrap | `3b`, `3h` | stability top 2 |
| **4** sync | `4b`, `4h` | pairwise same-time sync on $O$ |

(`1a` is still auto-injected if omitted.) Optional BW: `INCLUDE_BW=1`
`BW_RUNS=5`.

---

## Mild screen (historical)

Chosen from `tests/output/data/analysis/coupled_combo_mild.json` /
`…_heatmaps.png` ($K{=}4$, $D{=}30$, $N{=}5$, $m{=}10^6$, 5 runs). Mild
medians informed early picks; the overnight panel above prefers
**stability across regimes** over mild-only winners (`2c`, `2h`, `3c`).

| ID | Legend | Mild $C_{\mathrm{total}}$ | Notes |
|----|--------|---------------------------|-------|
| **1a** | als/soft | $0.105$ | Paper baseline; **worst** cell in the fit-1 row |
| **1b** | als/nnls | $0.027$ | Best stacked pairing under fit 1 |
| **1h** | als/perm_joint | $0.0145$ | Best median in the row; fat tail (mean $0.032$) |
| **2b** | struct/nnls | $0.102$ | Overnight pick (stability) |
| **2c** | struct/pinv | $0.031$ | Best mild stacked under fit 2; **experimental** coupler |
| **2d** | struct/mirror | $0.036$ | Overnight pick |
| **2e** | struct/manifold | $0.260$ | **Written off** coupler |
| **2h** | struct/perm_joint | $0.0155$ | Best mild under fit 2; not on overnight |
| **3b** | extrap/nnls | $0.0176$ | Overnight |
| **3c** | extrap/pinv | $\approx 0.018$ | Experimental coupler; was on an older axis panel |
| **3h** | extrap/perm_joint | $0.0144$ | Overnight; best mild median overall |
| **4b** / **4h** | sync/{nnls,perm_joint} | — | On overnight; needs sequences for `cross_pairs` |

**Multi-regime stability screen.**

```bash
python tests/smoke/smoke_combo_stability.py --runs 3 --max-iter 500
```

→ `tests/output/data/analysis/combo_stability_{tables.txt,json}`.

---

## Experimental vs written off

**Experimental** (may return; not on overnight panel):

| Axis | Keys |
|------|------|
| Fits | `delayed`, `bcd`, `moment_em` |
| Couplings | **c** `pinv`, **f** `form2`, **g** `consensus` |

**Written off** (screened; not returning as primary):

| Axis | Keys |
|------|------|
| Fits | `joint`, `cyclic`, `form2_mm` |
| Couplings | **e** `manifold`, `soft_perm`, `struct_T`, `em_bridge` |

Smoke:

- `--include-experimental` adds experimental **fits** only.
- Extra couplings (experimental or written-off): name them explicitly
  (`--couplings stacked_pinv soft_perm …`).

See [combo taxonomy](combo_taxonomy.md).

---

## Isolated vs scaled companion sweeps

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
that series stripped. Taxonomy **`3c`** = extrap/pinv (experimental
coupler). Experimental BCD uses registry keys `bcd+stacked_*`, never
taxonomy `3*`.

**Big runs vs demos.** Overnight / axis sweeps use the competitive panel
only. Experimental / written-off blocks stay in code and targeted smokes —
not in long extreme-regime sweeps.

`best_combos_spread` is retired (parked under `tests/output/obsolete/`).

---

## See also

- [Combo taxonomy](combo_taxonomy.md)
- [Fit blocks](fit_blocks.md) · [Coupling blocks](coupling_blocks.md)
- Obsolete artifacts: `tests/output/obsolete/README.md`
