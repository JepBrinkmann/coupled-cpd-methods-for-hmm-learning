# Transition-matrix permutation matching

**State labels are arbitrary.** Any two equivalent HMM parameterisations
differ by a joint permutation of rows and columns of $T$ (and matching
column permutations of each $O^{(n)}$). Cross-channel CPD therefore
aligns channels by matching transition matrices before averaging or
stacking $T$. Evaluation against ground truth uses a separate alignment
step for error metrics.

Code: [`hmm_lib/utils/matching/permutation.py`](../hmm_lib/utils/matching/permutation.py).
Backends: `TRANSITION_PERM_METHODS = ("brute", "hungarian", "qap", "spectral")`.
Those four apply to **transition** matching; evaluation alignment has its
own, smaller set (see [below](#evaluation-alignment-backends)).

Related: [CPD](theory/cpd.md), [API — permutation](usage/api.md#permutation),
[references](references.md).

---

## The alignment problem

A length-$K$ integer vector `perm` (0-based) relabels states. The same
permutation hits rows and columns of $T$ at once:

```math
T_{\mathrm{aligned}}[i,j] = T[\mathrm{perm}[i],\,\mathrm{perm}[j]]
\quad\Longleftrightarrow\quad
T_{\mathrm{aligned}} = P\,T\,P^{\mathsf T}.
```

Cost versus a reference:

```math
C(\mathrm{perm})
=
\bigl\|T_{\mathrm{ref}} - T_{\mathrm{cand}}[\mathrm{perm},\mathrm{perm}]\bigr\|_F.
```

**Internal** cross-channel sync always matches on $T$, never on $\pi$
alone. Emissions follow the chosen labelling afterward; they are not the
matching signal for channel sync.

**Evaluation** alignment (`align_fit_result`) uses emissions against
ground truth; that is a separate code path from internal $T$-matching.

### Evaluation alignment backends

`align_fit_result(result, reference, method=...)` has only **two**
behaviours, despite accepting any string:

| `method` | What actually runs |
|----------|--------------------|
| `"brute"` (default) | Enumerate all $K!$ perms minimising $`\sum_n\|O^{(n)}_{\mathrm{ref}}-\hat O^{(n)}[:,\mathrm{perm}]\|_F`$ |
| anything else (incl. `"qap"`, `"spectral"`, `"hungarian"`) | Hungarian LAP on the per-column emission cost |

Passing `method="qap"` does **not** run FAQ / QAP here — the QAP backends
exist only for transition matching. The Hungarian fallback is exact for
this problem, because the emission objective is separable across states
(a plain linear assignment), unlike the quadratic $T$-matching cost. So
the fallback is safe; the name is just misleading.

---

## Algorithms

| Method | Idea | Complexity (one align) | Exact for $C(\mathrm{perm})$? |
|--------|------|------------------------|--------------------------------|
| **brute** | Enumerate all $K!$ joint perms | $O(K!\,K^2)$ | Yes |
| **hungarian** | LAP on separate row+col distances (heuristic) | $O(K^3)$ | No |
| **qap** | SciPy FAQ (`quadratic_assignment`) on full $T$ ([Vogelstein et al., 2015](references.md#ref-vogelstein2015)) | poly in $K$ | Approximate |
| **spectral** | Umeyama-style eigenmatch + Hungarian ([Umeyama, 1988](references.md#ref-umeyama1988)) | $O(K^3)$ | Approximate |

### brute

Gold standard for $K\le 6$. Cost grows factorially: on the order of
tens of milliseconds at $K=7$, tenths of a second at $K=8$. With many
alignments per fit (coupled / BCD outer loops), brute becomes
impractical for $K>6$.

**Fast path (default):** evaluate identity, then all single state-pair
flips ($K(K-1)/2$), then the remaining $K!$ only if needed.  Early-exit
when the best cheap cost is below an adaptive tolerance
$\texttt{rel\_tol}\cdot\tfrac12(\|T_{\mathrm{ref}}\|_F+\|T_{\mathrm{cand}}\|_F)$
(default `rel_tol=1e-3`).  Late ALS/BCD iterations usually stop at
identity or one flip; if not, enumeration still returns the exact
Frobenius minimiser.

### hungarian

Fast separable LAP proxy for a quadratic assignment problem. On the
library generative family $T\propto I+\varepsilon|Z|$ (then
column-normalise), it often fails even at zero noise — already at
$K=3$, not just $K\ge 4$. Not recommended as a production default.

### qap (FAQ)

Fast Approximate QAP ([Vogelstein et al., 2015](references.md#ref-vogelstein2015))
on the full transition matrix — the right problem class for aligning two
matrices under one joint permutation. Exact recovery is reliable when $`T_{\mathrm{cand}}`$ is a
pure relabelling of $`T_{\mathrm{ref}}`$.

When channel estimates $\hat T^{(n)}$ only approximately agree (typical
after independent CP-ALS probes), single-start FAQ can land in local
minima. Multi-start (`n_init=16` default) improves agreement with brute
at still millisecond cost. The shared support-size ladder runs first; if
it does not early-accept, FAQ is **warm-started** from the ladder's best
perm (extra SciPy `P0`) in addition to barycenter + randomized restarts.
Optional SciPy `2opt` refine after FAQ also helps.

### spectral

Uses global eigenstructure; similar speed to QAP. Perfect on exact
relabellings; under estimation noise, multi-start FAQ is generally the
more reliable approximate default.

### Defaults

Every library solver defaults to `perm_method="brute"` — there is no
`None` sentinel and no size-based auto-switch in `hmm_lib`. The
**`brute` for $K\le$ `DEFAULT_PERM_BRUTE_MAX_K` (8), `qap` beyond** rule
lives in the sweep harnesses (`tests.common.sweep_common.default_perm_method`).
Pass an explicit method when calling solvers directly at large $K$;
otherwise you get $K!$ enumeration.

---

## Empirical behaviour

Library generative $T$: `T_raw = I + ε·|N(0,1)|`, then column-stochastic.
Note this is the **library / thesis** family with half-normal
off-diagonals, not the paper's $I+\varepsilon\,U[0,1]$: $|N(0,1)|$ has
heavier tails, so self-loop strengths vary more across states after
normalisation. Benchmarks below are for the half-normal family and do
not transfer verbatim to the uniform one.

Typical overnight-style $\varepsilon=0.1$ gives a mean diagonal around
$0.82$, but the spread across seeds and states is wide — individual
diagonal entries range well beyond any narrow band, so treat $0.82$ as a
central tendency rather than a guarantee. Large $\varepsilon$ (e.g. $2$)
is much less sticky (mean diagonal near $0.34$).

### Exact relabelling

For $K=2\ldots 6$, **brute / qap / spectral** recover the true
permutation at $100\%$ when $`T_{\mathrm{cand}}`$ is an exact relabelling.
**hungarian** already degrades at $K=3$ and is near zero success by
$K\ge 4$.

### Mild mismatch

Additive noise on $`T_{\mathrm{cand}}`$ (then re-normalise) models
disagreeing channel probes. Under noise, **brute** remains
Frobenius-optimal among enumerated perms; “exact match to the generating
perm” drops because another labelling can become slightly cheaper.
Approximate methods that match brute’s minimiser are the relevant
criterion—not only recovery of the generating label.

Sticky $T$ (small $\varepsilon$) plus probe noise is the hard regime for
approximate aligners. Raising $\varepsilon$ (less sticky $T$) generally
helps QAP / spectral under the same noise level.

### Timing (order of magnitude, median ms / align)

| $K$ | brute | hungarian | qap | spectral |
|-----|------:|----------:|----:|---------:|
| 6 | $\sim 6$ | $\sim 0.2$ | $\sim 0.25$ | $\sim 0.2$ |
| 8 | $\sim 320$ | $\sim 0.3$ | $\sim 0.25$ | $\sim 0.3$ |
| 12 | (hours-scale if used naively) | $\sim 0.7$ | $\sim 0.3$ | $\sim 0.5$ |

Projected alignment-only cost for one fit with $N=5$ and many outer
iterations: qap/spectral stay on the order of seconds even at larger
$K$; brute dominates wall time once $K\ge 8$.

Heatmaps of recovery vs $\varepsilon$ and observation noise (at large
fixed $m$):

```bash
python -m tests.sweeps.sweep_permutation
```

Outputs under `tests/output/data/sweeps/permutation/` (JSON) and
`tests/output/plots/sweeps/permutation/` (figures). Holding $m$ large
isolates observation noise from Monte Carlo error; an $m$-sweep is not
a substitute for a noise sweep.

---

## Role inside solvers

| Method | How $T$ is shared | Where matching runs |
|--------|---------------------|---------------------|
| `Uncoupled` | Independent fit, then reconcile | End: align + average $T$ |
| **1a** (als/soft) | Per-channel probes, $\rho$-average → shared $T$ | Every outer iteration (default: to prev shared $T$) |
| **1b** (als/nnls) | Soft ALS factors; stacked NNLS for one $T$ | Align probes before NNLS |
| **2\*** (struct/\*) | Hybrid fit; hard stacked coupling | Align via per-channel $T$-probes |
| **3\*** (extrap/\*) | Extrapolated ALS; hard stacked coupling | Same probe alignment |
| `bcd+*` (experimental) | Form-2 BCD; hard shared $T$ | Same |

Ground-truth **error reporting** still uses `align_fit_result` (shared
perm vs GT); that is separate from internal $T$-matching.

---

## Practical recommendation

1. **$K\le 6$:** `brute` (exact Frobenius minimiser); cost is acceptable
   when alignments are not pathologically frequent.
2. **$K\ge 7$:** `qap` default; `spectral` as a fast alternative if
   profiles look good on $\varepsilon\times$noise heatmaps.
3. Avoid **hungarian** as a production default on this HMM family.
4. When studying observation noise in permutation sweeps, keep
   $m$ large (e.g. $\ge 10^6$) so sample error does not confound the
   noise axis.
