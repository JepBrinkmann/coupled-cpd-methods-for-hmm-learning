# Channel weights \(w_n\)

Optional per-channel confidence scores used when aggregating channels into
a **shared** \(T\).  Controlled by `SolverParams.use_channel_weights`
(default `False`).

Parent: [coupling blocks](coupling_blocks.md). Code:
`channel_weights_from_emissions` / `resolve_channel_weights` /
`stack_OC(..., weights=…)` in
`hmm_lib/solvers/coupled/coupling/protocol.py`.

---

## What they do

Fit blocks still update each channel independently.  Channel weights act
**only in the coupling step**:

| Coupling | How weights enter |
|----------|-------------------|
| **a** `soft_probe` | Weighted mean of \(T\)-probes |
| **b**–**f**, **h** stacked / `perm_joint` | \(\sqrt{w_n}\)-scaled row blocks so stacked LS matches \(\sum_n w_n\|C^{(n)}-O^{(n)}T\|_F^2\) |
| `soft_perm`, `struct_T`, `em_bridge` *(written off)* | Same stacked / soft aggregation hooks |
| **g** `probe_consensus` | **Unused** — hard inlier trim, not a soft/stacked average |

So enabling weights on **g** is a no-op (sanity check in the panel).

---

## Default formula (what is implemented)

```math
w_n
\propto
\max\bigl(\varepsilon,\, 1-\phi(O^{(n)})\bigr),
\qquad
\frac{1}{N}\sum_n w_n = 1,
```

with \(\varepsilon=10^{-3}\) and \(\phi\) =
`emission_overlap_metric` (mean off-diagonal column cosine of \(O^{(n)}\)).
High-overlap channels get small weight and pull shared \(T\) less.

This is the **only** formula wired to the bool today.  Alternatives
discussed in design (not A/B’d yet):

| Formula | Idea | Why not yet |
|---------|------|-------------|
| \(1-\phi_{\mathrm{RMS}}\) (`overlap_norm_metric`) | Penalise a few very bad pairs more | Correlated with mean cosine; need heterogeneous channels to see a gap |
| \(\sigma_{\min}(O^{(n)})\) / condition | Favour well-conditioned emissions | Scale differs across regimes; needs careful normalisation |
| Per-channel JPT residual \(\|P^{(n)}-\widehat{P}^{(n)}\|_F\) | Down-weight channels the fit cannot explain | Coupled to iterate quality; can reinforce early mistakes |
| Per-state / per-column scores | Your original “bad state on one channel” idea | Different object: would weight **columns** inside stacked LS, not whole channels |

**Recommendation.** Keep the mean-cosine formula until the on/off panel
shows a clear win somewhere.  Only then compare formulas on a
**heterogeneous** regime (mix good and bad channels), not on the usual
i.i.d. mild draw where all channels have similar \(\phi\).

---

## When to expect a gain

Weights help when channels are **unequal** in emission quality.  The
default mild generator draws channels i.i.d. at the same
`emission_spread`, so \(\phi(O^{(n)})\) values are often close and
weights collapse toward uniform.  Stronger signals:

- Additive observation noise (some channels noisier) — see noise panel
- Low `emission_spread` with channel-to-channel variation
- Intentionally heterogeneous synthetic draws (not the default yet)

On homogeneous mild data, expect **small or null** \(\Delta\) for most
cells; large moves are red flags (instability), not wins.

---

## Mild panel snapshot (2026-08-06)

Script `tests/smoke/smoke_channel_weights.py`, results
`tests/output/data/analysis/channel_weights_panel.json`.

On **homogeneous mild** data (spread=2.0, i.i.d. channels), channel
weights are **not** a free lunch:

- **Mean \(\Delta\) by fit:** `hybrid` slight win (\(-0.006\)); `cpd_als`
  ~null; `sync_cpd` slight loss; `cpd_als_extrap` **hurt** (\(+0.027\)).
- **Best coupling for weights:** `manifold_pg` (mean \(\Delta\approx-0.01\)),
  then experimental `struct_T`. Soft / stacked **nnls** / **perm_joint** /
  **form2** average **worse** with weights on (driven by extrap blow-ups).
- **Largest wins:** `hybrid+manifold_pg` (\(-41\%\)),
  `cpd_als_extrap+manifold_pg` (\(-68\%\)), `cpd_als_extrap+struct_T`
  (\(-53\%\)).
- **Largest losses:** `cpd_als_extrap+soft_probe` (\(+880\%\) relative),
  also extrap with nnls / form2 / perm_joint — do **not** enable weights
  blindly with extrap on mild data.
- **`probe_consensus`:** \(\Delta=0\) as expected (weights unused).

Interpretation matches the design note: without heterogeneous channel
quality, \(w_n\) is near-uniform and can only perturb the path. Prefer
weights as an **optional** flag; re-test under noise / mixed-quality
channels before promoting.

---

## Panel protocol

Script: `tests/smoke/smoke_channel_weights.py`.

- **Fits:** `cpd_als`, `hybrid`, `cpd_als_extrap`, `sync_cpd` (1–3 + sync)
- **Couplings:** competitive **a**–**h** + experimental
  `soft_perm` / `struct_T` / `em_bridge`
- **Toggle:** `use_channel_weights` ∈ `{False, True}`
- **Regime:** mild (K=4, D=30, N=5, m=1e6, ε=0.1, spread=2.0), 5 seeds
- **Metric:** \(C_{\mathrm{total}}\) and \(\Delta=\) on − off

Output: `tests/output/data/analysis/channel_weights_panel.json`.
Plot: `tests/output/plots/analysis/channel_weights_delta.png`
(via `tests/analysis/plot_weights_and_noise_panels.py`).

```bash
.venv/bin/python tests/smoke/smoke_channel_weights.py --runs 5
.venv/bin/python tests/analysis/plot_weights_and_noise_panels.py
```

---

## See also

- [Coupling blocks](coupling_blocks.md) — per-block update math
- [Emission difficulty](../theory/emission_difficulty.md) — \(\phi(O)\)
- [Fit blocks](fit_blocks.md) — `sync_cpd` (uses pairs; still needs coupling for labels)
