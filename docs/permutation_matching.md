# Transition-matrix permutation matching

**State labels are arbitrary.** Any two equivalent HMM parameterisations
differ by a joint permutation of rows and columns of $T$ (and matching
column permutations of each $O^{(n)}$). Cross-channel CPD therefore
aligns channels by matching transition matrices before averaging or
stacking $T$. Evaluation against ground truth uses a separate alignment
step for error metrics.

Code: [`hmm_lib/utils/permutation.py`](../hmm_lib/utils/permutation.py).
Backends: `TRANSITION_PERM_METHODS = ("brute", "hungarian", "qap", "spectral")`.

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

**Evaluation** alignment (`align_fit_result`) may use emissions against
ground truth; that is a separate code path from internal $T$-matching.

---

## Algorithms

| Method | Idea | Complexity (one align) | Exact for $C(\mathrm{perm})$? |
|--------|------|------------------------|--------------------------------|
| **brute** | Enumerate all $K!$ joint perms | $O(K!\,K^2)$ | Yes |
| **hungarian** | LAP on separate row+col distances (heuristic) | $O(K^3)$ | No |
| **qap** | SciPy FAQ (`quadratic_assignment`) on full $T$ | poly in $K$ | Approximate |
| **spectral** | Umeyama-style eigenmatch + Hungarian | $O(K^3)$ | Approximate |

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
thesis generative family $T\propto I+\varepsilon|Z|$ (then column-normalise),
it often fails even at zero noise for $K\ge 4$. Not recommended as a
production default.

### qap (FAQ)

Vogelstein et al. Fast Approximate QAP on the full transition matrix—
the right problem class for aligning two matrices under one joint
permutation. Exact recovery is reliable when $`T_{\mathrm{cand}}`$ is a
pure relabelling of $`T_{\mathrm{ref}}`$.

When channel estimates $\hat T^{(n)}$ only approximately agree (typical
after independent CP-ALS probes), single-start FAQ can land in local
minima. Multi-start (`n_init=16` default) improves agreement with brute
at still millisecond cost. Optional SciPy `2opt` refine after FAQ also
helps.

### spectral

Uses global eigenstructure; similar speed to QAP. Perfect on exact
relabellings; under estimation noise, multi-start FAQ is generally the
more reliable approximate default.

### Defaults

When `perm_method is None`: **`brute` for $K\le 6$**, **`qap` for
$K\ge 7`** (multi-start FAQ). `align_signal` must be `'T'`.

---

## Empirical behaviour

Thesis generative $T$: `T_raw = I + ε·|N(0,1)|`, then column-stochastic.
Typical overnight-style $\varepsilon=0.1$ yields diagonal entries roughly
$0.79$–$0.89$. Large $\varepsilon$ (e.g. $2$) is much less sticky
(mean diagonal near $0.34$).

### Exact relabelling

For $K=2\ldots 6$, **brute / qap / spectral** recover the true
permutation at $100\%$ when $`T_{\mathrm{cand}}`$ is an exact relabelling.
**hungarian** collapses with $K$ (often near zero success for $K\ge 4$).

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

Outputs under `tests/output/sweeps/permutation/`. Holding $m$ large
isolates observation noise from Monte Carlo error; an $m$-sweep is not
a substitute for a noise sweep.

---

## Role inside solvers

| Solver | How $T$ is shared | Where matching runs |
|--------|---------------------|---------------------|
| Uncoupled | Independent fit, then reconcile | End: align + average $T$ |
| Coupled (soft) | Per-channel $\hat T^{(n)}$, average → shared $T$ | Every outer iteration |
| Coupled_ALS_NNLS | Soft factors; joint NNLS for one $T$ | Align $\hat T^{(n)}$ before NNLS |
| PINV_BCD / Structured_BCD | **Hard** single $T$ | Align $O$ via per-channel $\hat T^{(n)}$ probes |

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
