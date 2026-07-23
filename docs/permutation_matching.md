# Transition-matrix permutation matching

> Part of the [docs index](README.md). Related: [CPD](theory/cpd.md),
> [API — permutation](usage/api.md#permutation),
> [references](references.md).

Cross-channel CPD state labels are defined only up to permutation
([Brinkmann et al., 2025](references.md#ref-brinkmann2025), § on
permutation ambiguity).  For **internal** alignment we always match on
transition matrices $T$, never on $\pi$ alone.  Emissions follow the
chosen labelling afterward.

Code: [`hmm_lib/utils/permutation.py`](../hmm_lib/utils/permutation.py).  
Backends: `TRANSITION_PERM_METHODS = ("brute", "hungarian", "qap", "spectral")`.

---

## 1. Joint row/column permutation

A single length-$K$ integer vector `perm` (0-based) relabels states.  Example
for $K=5$, 1-based $[3,5,2,4,1]$ → 0-based `[2, 4, 1, 3, 0]`:

$$
T_{\mathrm{aligned}}[i,j] = T[\mathrm{perm}[i],\,\mathrm{perm}[j]]
\quad\Longleftrightarrow\quad
T_{\mathrm{aligned}} = P\,T\,P^{\mathsf T}.
$$

The **same** `perm` hits rows and columns at once.  Cost vs a reference:

$$
C(\mathrm{perm}) = \bigl\|T_{\mathrm{ref}} - T_{\mathrm{cand}}[\mathrm{perm},\mathrm{perm}]\bigr\|_F.
$$

`O` columns and $\pi$ entries are only permuted on the state axis to follow
that labelling; they are **not** the matching signal for cross-channel sync.

---

## 2. Algorithms

| Method | Idea | Complexity (one align) | Exact for $C(\mathrm{perm})$? |
|--------|------|------------------------|--------------------------------|
| **brute** | Enumerate all $K!$ joint perms | $O(K!\,K^2)$ | Yes |
| **hungarian** | LAP on separate row+col distances (heuristic) | $O(K^3)$ | No |
| **qap** | SciPy FAQ (`quadratic_assignment`, maximize) on full $T$ | poly in $K$ (~ms) | Approximate |
| **spectral** | Eigendecompose both $T$s, Umeyama-style $\lvert V\rvert$ row match + Hungarian | $O(K^3)$ | Approximate |

### brute
Gold standard for $K\le 6$.  Skip for $K>6$ in sweeps (already ~40 ms/call at
$K=7$, ~0.3 s at $K=8$; projected fit cost with $N=5$, 1000 iters →
thousands of aligns becomes hours+).

### hungarian
Fast but a **separable LAP proxy** for a QAP.  On thesis HMMs
($T \propto I + \varepsilon|Z|$, $Z\sim\mathcal{N}$, then column-normalize) it often fails even at
zero noise for $K\ge 4$.  Do not use as default.

### qap (FAQ)
Vogelstein et al. Fast Approximate QAP on the full transition matrix — the
right problem class for “align two matrices under one joint perm.”  Exact
recovery is **100%** when $T_{\mathrm{cand}}$ is a pure relabelling of
$T_{\mathrm{ref}}$.

On CPD-probe $\hat T^{(n)}$ (even at zero *observation* noise), channel
transitions are only *approximately* permutations of each other.
Single-start FAQ then often lands in a local minimum (~50% exact match to
brute at $K=4$, $\varepsilon=0.1$), but the Frobenius gap is tiny (~5%).
Multi-start (`n_init=16` default; `n_init=30` reached 100% match to brute in
a probe diagnostic) fixes this at still ~ms cost.  Optional SciPy `2opt`
refine after FAQ also helps.

### spectral
Uses global eigenstructure; same speed ballpark as QAP.  Perfect on exact
relabellings; under probe/estimation noise competitive with single-start
QAP, but multi-start FAQ is the more reliable approximate default.

### Defaults in this repo
When `perm_method is None`: **`brute` for $K\le 6$**, **`qap` for $K\ge 7$**
(with multi-start FAQ).  `align_signal` must be `'T'`.

### Reading the ε×noise heatmaps
Top panels are **exact match to brute** — a harsh 0/1 metric.  Bottom panels
are post-align residual $\|T_0-T_n[\pi]\|_F$.  QAP/spectral residuals track
brute closely even when exact-match rate is middling; hungarian residuals
are clearly worse.  Zero observation noise ≠ identical $\hat T^{(n)}$:
independent CP-ALS probes still disagree by $\sim 10^{-2}$–$10^{-1}$ in
Frobenius after optimal alignment.

---

## 3. Performance summary (empirical)

Thesis generative $T$: `T_raw = I + ε·|N(0,1)|`, then column-stochastic.
Overnight-like $\varepsilon=0.1$ → typical $\mathrm{diag}(T)\approx 0.79$–$0.89$.
$\varepsilon=2$ is **not** “mild”: random mass dominates; mean diag $\sim 0.34$.

### Exact relabelling (σ = 0)
For $K=2\ldots 6$, all of **brute / qap / spectral** recover the true perm
**100%**.  **hungarian** collapses with $K$ (often $\lesssim 5\%$ for $K\ge 4$).

### Mild mismatch (proxy for disagreeing channel $\hat T^{(n)}$)
Additive Gaussian noise on $T_{\mathrm{cand}}$, then re-normalize; match to
clean $T_{\mathrm{ref}}$.  Report **exact%** (true generating perm) and
**opt%** (matches brute’s Frobenius minimizer).

Noise sweep ($K=5$, $\varepsilon=0.1$, 100 trials) — exact% / opt%:

| σ | brute | qap | spectral | hungarian |
|---|------:|----:|---------:|----------:|
| 0 | 100/100 | 100/100 | 100/100 | ~0/~0 |
| 0.02 | 77/100 | 8/9 | 19/19 | ~0/~0 |
| 0.05 | 21/100 | 4/4 | 2/10 | ~0/~0 |

So: **brute alone stays Frobenius-optimal** under noise; “exact%” drops because
noise makes another labelling slightly better than the generating perm.  QAP /
spectral are reliable on *exact* copies, fragile on noisy sticky $T$.

Raising $\varepsilon$ (less sticky $T$) helps approximate methods under the
same σ; small $\varepsilon$ + noise is the hard regime.

### Timing (median ms / align call)

| K | brute | hungarian | qap | spectral |
|---|------:|----------:|----:|---------:|
| 6 | ~6 | ~0.2 | ~0.25 | ~0.2 |
| 8 | ~320 | ~0.3 | ~0.25 | ~0.3 |
| 12 | (extrapolate ~hours) | ~0.7 | ~0.3 | ~0.5 |

Projected alignment-only cost for one fit with $N=5$, 1000 iters
(→ 4000 aligns): **qap/spectral ~1 s even at $K=12$**; brute already
~24 s at $K=6$, ~21 min at $K=8$.

---

## 4. What to sweep (permutation-only)

Goal: choose the default aligner **without** a full Uncoupled / Coupled / BCD
spaghetti plot.  Produce realistic $\hat T^{(n)}$ from a **single fixed probe**
(e.g. short per-channel CP-ALS → $\hat T \approx \mathrm{pinv}(B)C$), or from
empirical Markov counts — not from every HMM learner.

### ε × observation-noise heatmaps (preferred)
- Axes: $\varepsilon$ × **observation / emission noise** (the existing noise
  sweep axis: continuous emissions → additive noise → bin to $D$).
- Keep **$m$ high and fixed** (default $\ge 10^6$).
- Repeat at a few fixed $K$ (e.g. 4, 6, 8).  At $K>6$ omit brute; compare
  hungarian / qap / spectral only.
- Metrics: recovery vs known relative labelling, and/or
  $\|T_{\mathrm{ref}}-T_{\mathrm{aligned}}\|_F$ after matching.

**ε × noise is not the same as ε × m.**  
Noise corrupts the observation model (and thus JPTs / $\hat T$) in a
structured way.  Sample size $m$ only reduces Monte Carlo error.  Holding $m$
large isolates the noise axis; do **not** substitute an $m$-sweep for noise.

Implemented by::

    python -m tests.sweeps.sweep_permutation
    # → tests/output/sweeps/permutation/sweep_permutation_heatmap_K*.png
    #    tests/output/sweeps/permutation/sweep_permutation_vs_K*.png
    #    JSON checkpoints alongside

### Accuracy + time vs K
- Fixed high $m$, fixed overnight-like $\varepsilon$ (and optionally one noise
  level).
- All backends; **no brute for $K>6$**.
- Dual panel: recovery (or cost gap) and wall time per align / projected per fit.

Optional later: one end-to-end sanity check that `brute≤6` / `qap≥7` does not
regress Coupled / BCD error — not required to pick the aligner.

---

## 5. Role inside solvers

| Solver | How $T$ is shared | Where matching runs |
|--------|---------------------|---------------------|
| Uncoupled | Independent fit, then reconcile | End: align + average $T$ |
| Coupled (soft) | Per-channel $\hat T^{(n)}$, average → shared $T$ | Every outer iter |
| Coupled_ALS_NNLS | Soft factors; joint NNLS for one $T$ | Align $\hat T^{(n)}$ before NNLS |
| PINV_BCD / Structured_BCD | **Hard** single $T$ | Align O via per-channel $\hat T^{(n)}$ probes |

Ground-truth **error reporting** still uses emission-based
`align_fit_result` (shared perm vs GT $O$); that is separate from internal
$T$-matching.

---

## 6. Practical recommendation

1. **$K\le 6$:** `brute` (accuracy); cost is acceptable at $m\sim 10^6$ if
   aligns are not pathologically frequent.
2. **$K\ge 7$:** `qap` default; `spectral` as a fast alternative if profiles
   look good on ε×noise heatmaps.
3. Avoid **hungarian** as a production default on this HMM family.
4. Keep sweep **$m\ge 10^6$** when studying noise so sample error does not
   confound observation noise.
