# Promising-method sweep coverage

Status of axis sweeps for the **promising** fit×coupling panel, using the
taxonomy display names from
[`combo_taxonomy.md`](combo_taxonomy.md) / `hmm_lib/solvers/coupled/naming.py`.

| Layer | Example |
|-------|---------|
| Data key | `1a`, `1b`, `4b` |
| Legend | `1a — als/soft` |

Fit shorts: `als` / `delayed` / `bcd` / **`struct`** (fit 4; not “hybrid”) /
`joint` / **`extrap`** (fit 6). Coupling shorts: `soft` / `nnls` / `pinv` /
`mirror` / `manifold` / `form2` / `consensus`.

Standalones: `Uncoupled`, `BW_multistream` (kept as baselines; not combo IDs).

---

## Promising set

Chosen from `tests/output/analysis/coupled_combo_mild_heatmaps.png`
($K{=}4$, $D{=}30$, $N{=}5$, $m{=}10^6$, mild spread/ε), with a bit of
liberty for regimes the mild panel does not stress.

### Core (run these)

| ID | Legend | Mild $C_{\mathrm{total}}$ | Notes |
|----|--------|---------------------------|-------|
| **1a** | als/soft | ~0.03 (`prev_T`) | Soft coupling; best on noise historically |
| **1b** | als/nnls | ~0.027 | Best overall on mild historically; hard-spread champ |
| **1c** | als/pinv | ~0.03 | Strong under fit 1 |
| **1d** | als/mirror | ~0.03 | Same ballpark as 1c |
| **1e** | als/manifold | ~0.03 | Worth keeping through hard screen |
| **1f** | als/form2 | ~0.04 | Highest Phase-A upside per taxonomy |
| **4a** | struct/soft | ~0.04 | Strong mild struct cell |
| **4b** | struct/nnls | ~0.10 | Legacy Structured; already on axes |
| **4c** | struct/pinv | ~0.03 | Strong |
| **4d** | struct/mirror | ~0.04 | Strong |
| **4f** | struct/form2 | ~0.04 | Strong |
| **6a** | extrap/soft | ~0.10 | Mild Bro ALS extrap; soft can be noisier |
| **6b** | extrap/nnls | ~0.018 | ≈ ALS on mild; **on axis panel**; may win off-mild |
| **6c–6f** | extrap/{pinv,mirror,manifold,form2} | ~0.018 | Hard screen with 6a/6b |

### Secondary (include in hard screen; full axes only if they win)

| ID | Legend | Mild $C$ | Why keep |
|----|--------|----------|----------|
| **2b** | delayed/nnls | 0.140 | Delay may help hard $O$; taxonomy Phase B |
| **3b** | bcd/nnls | 0.153 | Only competitive BCD combo on mild |

### Explicitly not promising (skip full sweeps)

| Block / combo | Reason |
|---------------|--------|
| **5** joint (all couplings) | Mild $C\gtrsim 1$ even after proximal rewrite |
| **cyclic**, **form2_mm** | Mild failures / slow |
| **4e** struct/manifold | Mild weaker than other 4\* |
| **3c** bcd/pinv | Weak on spread historically (kept only where already stored) |
| **3d**, **3e**, **3a**, **3f** | Poor or redundant vs 3b |
| **2a**, **2c–2f** | Mild weak except 2b |

Baselines still plotted when present: **Uncoupled**, **BW_multistream**.

Axis panel (`THESIS_CP_METHODS=promising`):
`Uncoupled, 1a, 1b, 4c, 6c`.
Legacy Coupled CPD (`1a`) is **always** injected by `active_cp_methods()`
even if omitted from `THESIS_CP_METHODS`.

---

## Axis sweeps already run

Coverage for the **legacy promising panel**
`{Uncoupled, 1a, 1b, 4b}` (+ BW / 3c where noted). Target for finished
axes is typically **20×20** (20 grid points × 20 trials) at $m{=}10^6$.

| Sweep | Axis | Status | Methods stored | Notes |
|-------|------|--------|----------------|-------|
| `sweep_channels` | $N$ | **Done** (380 = 19×20) | Uncoupled, 1a, 1b, 4b | Overnight finished |
| `sweep_emissions` | $D$ | **Done** (400) | + BW | |
| `sweep_epsilon` | $\varepsilon$ | **Done** (400) | + BW | |
| `sweep_states` | $K$ | **Done** (160 = 8×20) | + BW | Coarser $K$ grid |
| `sweep_noise` | noise ratio | **Done** (200) | + 3c + BW | Older full panel |
| `sweep_lambda_T` | $\lambda_T$ | **Done** (200) | + 3c | |
| `sweep_emission_spread` | spread | **Partial** (205/400) | Uncoupled, 1a, 1b, 4b | Resume to 20×20 |
| `sweep_samples` | $m$ | **Thin** (10 = 5×2) | + 3c | Needs 20×20 redo |
| `sweep_combo_hard` | spread/noise/$K$ | **Not started** | — | Screen for new IDs |
| `sweep_hard_variants` | hard panel | optional / old | 1a, 3\*, 4b | Not required for promising plan |
| `sweep_spread_lambda*` | spread×λ | optional / old | λ-curves on 3c | Not required |

**Already fully swept (legacy panel):** **1a**, **1b**, **4b** (+ Uncoupled ± BW).

**On axis panel going forward:** also **6a**, **6b** (extrap soft/nnls).

**Not yet on any full axis:** **1c–1f**, **4a**, **4c**, **4d**, **4f**, **2b**, **3b**, **6c–6f**.

---

## Still to run (recommended order)

### 1. Finish incomplete baseline axes (~8–12 h)

| Job | Est. wall | Why |
|-----|-----------|-----|
| Resume `sweep_emission_spread` → 20×20 | **~4–6 h** | Defining axis; 205/400 done |
| Redo `sweep_samples` 20×20 promising | **~3–5 h** | Only 5×2 toy so far |

### 2. Hard combo screen (~6–10 h)

`tests/sweeps/sweep_combo_hard.py` — ~19 combos (incl. extrap **6a–6f**)
× {spread 5, noise 5, $K$ 3} × 5 seeds.

| Est. | Comment |
|------|---------|
| **~8–12 h** | ~3–6 s/fit on mild; harder cells slower. Picks which of 1c–1f / 4\* / 2b / 3b / 6\* deserve full axes. |

### 3. Full axes for winners only (~12–24 h)

After the hard screen, promote the top **~4–6** new combos (beyond 1a/1b/4b) onto the defining axes:

| Axis | Est. per new method (20×20, no BW) |
|------|-------------------------------------|
| emission_spread | **~3–4 h** |
| noise | **~3–4 h** |
| states ($K$ grid ~8–20) | **~2–5 h** |
| epsilon / emissions / channels / samples | **~3–5 h each** (channels slow at large $N$) |

**Budget if 5 new methods × 3 defining axes:** ~**15–20 h**.  
**Budget if 5 methods × all 7 axes:** ~**40–60 h** — only if thesis needs full panels.

### Rough total remaining

| Scope | Est. CPU / wall (single machine) |
|-------|----------------------------------|
| Finish baselines (spread + samples) | **~8–12 h** |
| Hard screen (13 combos) | **~6–10 h** |
| Full axes for ~5 winners × 3 axes | **~15–20 h** |
| **Recommended package** | **~30–40 h** (~2 nights) |
| Kitchen-sink (all promising × all axes) | **~80–120 h** — not recommended |

Times are guesses from overnight channel/epsilon runs and mild-panel wall
clocks; no smoke timing was run for this estimate.

---

## Overnight script alignment

`tests/run_overnight_promising.sh` should:

1. Resume emission_spread + samples (baselines).
2. Run `sweep_combo_hard` (taxonomy IDs in JSON).
3. *Then* (manual follow-up) schedule full axes for screen winners only.

`THESIS_CP_METHODS=promising` → `Uncoupled, 1a, 1b, 4c, 6c`
(with `1a` always forced in by `active_cp_methods`).

---

## Legacy → taxonomy cheat sheet

| Legacy | ID | Legend |
|--------|-----|--------|
| Coupled | **1a** | als/soft |
| Coupled_ALS_NNLS | **1b** | als/nnls |
| NNLS_BCD | **3b** | bcd/nnls |
| PINV_BCD | **3c** | bcd/pinv |
| Mirror_BCD | **3d** | bcd/mirror |
| Structured_BCD | **4b** | struct/nnls |

Migrate existing artifacts with:

```bash
python -m tests.analysis.migrate_method_names
python -m tests.analysis.replot_sweep tests/output/sweeps/sweep_noise.json --style both
```
