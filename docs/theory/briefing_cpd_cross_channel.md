# Briefing: CPD–HMM learning and cross-channel tensor structure

**Purpose.** Standalone handoff for discussing the CPD–HMM pipeline, the
same-time cross-channel tensor $M$, inter-channel permutation, long-horizon
$T$, a two-part estimator, and related prior art — without requiring the
repo.

**Codebase context.** `hmm_lib` learns multichannel discrete HMMs from
data. Primary path: joint probability tensors (JPTs) + CPD. Classical
baseline: multistream Baum–Welch. Taxonomy: fit block × coupling block
(`1a`–`4h`). Fit **4** = `sync_cpd` (pairwise same-time sync on emissions).

**Notation (minimal).**

| Symbol | Meaning |
|--------|---------|
| $K$ | number of hidden states |
| $D$ | emission alphabet size |
| $N$ | number of observation channels |
| $m$ | sequence length |
| $T\in\mathbb{R}^{K\times K}$ | column-stochastic transition matrix |
| $\pi\in\mathbb{R}^{K}$ | stationary distribution of $T$ |
| $O^{(n)}\in\mathbb{R}^{D\times K}$ | emission matrix, channel $n$ |
| $`X_t`$ | shared hidden state |
| $`Y_t^{(n)}`$ | observation on channel $n$ at time $t$ |

**Generative assumptions.**

1. Shared Markov chain: $P(X_{t+1}\mid X_t)=T$.
2. Product emissions: given $X_t=k$, channels are independent,
   $`P(Y_t^{(n)}\mid X_t=k)=O^{(n)}_{Y_t^{(n)},k}`$.
3. Stationarity: $X_t\sim\pi$ with $T\pi=\pi$.

---

# Chapter 1 — The CPD–HMM story (temporal moments)

## 1.1 What we want

Recover $`(T,\{O^{(n)}\}_{n=1}^{N},\pi)`$ from multichannel sequences
$`Y_{1:m}^{(1:N)}`$.

Two philosophies:

| Path | Input | Objective |
|------|--------|-----------|
| **Moment / CPD** | empirical tensors built by counting | match HMM-structured tensor factors |
| **Likelihood / BW** | raw sequences | maximize $`P(Y_{1:m}^{(1:N)})`$ via EM |

They are **not** the same estimator. On easy (“mild”) regimes they often
agree numerically; on hard regimes (overlapping emissions, slow mixing,
noise) the gap is the research surface.

## 1.2 Within-channel JPT (order-3 in time)

For one channel $n$, the **joint probability tensor** (JPT) is

```math
^{\infty}\underline{\mathbf{P}}^{(n)}[a,b,c]
=
P\bigl(Y_{t-1}^{(n)}=a,\, Y_t^{(n)}=b,\, Y_{t+1}^{(n)}=c\bigr).
```

Empirically, count overlapping triples along the length-$m$ sequence →
$^{(m)}\underline{\mathbf{P}}^{(n)}$. Under the HMM this tensor admits an
**exact weighted rank-$K$ CPD** (Form 2):

```math
\underline{\mathbf{P}}
=
[\![\pi;\, A,\, O,\, C]\!],
\qquad
A = O\,\mathrm{diag}(\pi)\,T^{\top}\mathrm{diag}(T \pi)^{-1},
\quad
C = O\,T
```

(up to the usual column-stochastic / scaling conventions used in the
code). Entrywise:

```math
\underline{\mathbf{P}}_{a,b,c}
=
\sum_{k=1}^{K}
\pi_k\, A[a,k]\, O[b,k]\, C[c,k].
```

**What this identifies.** Under standard conditions (sufficiently
separated emission columns, etc.), the CPD of a **single-channel**
temporal triple identifies that channel’s $O^{(n)}$ and the shared $T$
(up to state permutation). With $N$ channels one can:

- fit each channel independently then align (Uncoupled), or
- alternate **fit** (update per-channel factors from JPTs) and
  **coupling** (impose one shared $T$, align labels) — the coupled
  taxonomy `1*`–`4*`.

**What this does *not* use.** Same-time dependence **across** channels.
Each JPT only sees $`(Y_{t-1}^{(n)}, Y_t^{(n)}, Y_{t+1}^{(n)})`$. The fact
that $`Y_t^{(1)}`$ and $`Y_t^{(2)}`$ are coupled through the **same** $X_t$
never enters the tensor.

## 1.3 Solver architecture (fit × coupling)

Coupled solvers are a product of two blocks:

1. **Fit block** — given current $(T,\pi)$ and JPTs, update
   $`(A^{(n)}, O^{(n)}, C^{(n)})`$ (ALS, structured hybrids, extrapolation,
   sync, …).
2. **Coupling block** — from $`\{(O^{(n)}, C^{(n)})\}`$, form a shared $T$
   (soft probe average, stacked NNLS/pinv, consensus, …) and permute
   channels onto a common labelling.

Taxonomy IDs: fit digit × coupling letter, e.g. `1b` = als + stacked NNLS,
`4b` = sync + stacked NNLS.

## 1.4 Sync CPD (fit 4) — first cross-channel moment

**Same-time pairwise joints** (label-free counts):

```math
M^{(n,n')}[a,b]
=
P\bigl(Y_t^{(n)}=a,\, Y_t^{(n')}=b\bigr)
=
\sum_{k=1}^{K}
\pi_k\, O^{(n)}_{a k}\, O^{(n')}_{b k}
=
\bigl(O^{(n)}\,\mathrm{diag}(\pi)\,(O^{(n')})^{\top}\bigr)[a,b].
```

**Sync fit.** Keep the usual ALS + Form-2 blend on $A$, $C$; on $O$, blend
mode-2 ALS with a least-squares proposal from partner channels via
$`M^{(n,n')}\approx O\,\mathrm{diag}(\pi)\,(O')^{\top}`$. Default
`sync_alpha≈0.95` (mostly ALS). Sync is **gated**: only applied when the
previous coupling step permuted **zero** channels (otherwise partner
columns are mislabelled and the LS corrupts $O$).

**What sync exploits.** Product-emission structure at a **fixed** $t$ —
the smallest marginal of the full same-time $N$-way joint (Chapter 2).

**What sync still does not give.** Any information about $T$. The matrix
$M^{(n,n')}$ is invariant to the transition law except through $\pi$.
You cannot learn $T$ from sync alone.

## 1.5 Baum–Welch multistream — full path likelihood

**Model (same generative assumptions).** Shared $`X_{1:m}`$, product
emissions.

**Objective.** Maximize

```math
P\bigl(Y_{1:m}^{(1)},\ldots,Y_{1:m}^{(N)}\bigr)
```

via EM:

- **E-step:** forward–backward → soft states
  $`\gamma_t(k)=P(X_t=k\mid Y_{1:m}^{(1:N)})`$ and soft transitions
  $`\xi_t(i,j)`$.
- **M-step:** update $T$ and each $O^{(n)}$ from expected counts.

**Probabilistic exploits BW uses that plain JPT–CPD does not:**

1. **Full same-time product emission** at every $t$:

```math
\ell_t(k)=\prod_{n=1}^{N} O^{(n)}(Y_t^{(n)}\mid k).
```

   Every channel’s symbol at time $t$ enters the likelihood together
   (stronger than pairwise $M^{(n,n')}$).

2. **Global temporal soft counts.** $\xi_t$ aggregates transition
   evidence from the **entire** path, not only length-3 windows.

3. **Correct generative objective.** MLE under the assumed HMM (when the
   model is well specified) vs Frobenius match of local moments.

BW never builds a $D\times D\times D$ JPT and never runs ALS. It never
materializes a $D^N$ joint either: it evaluates the CP emission structure
**pointwise** on observed multi-indices.

On mild synthetic data BW often slightly beats coupled CPD; it is much
slower (full FB each iteration).

---

# Chapter 2 — Cross-channel relationships (the $D^N$ / TT story)

**Focus of this chapter.** The coupled structure that lives **across
channels at the same time**, not along time within one channel.

## 2.1 The object: same-time $N$-way joint

Define the order-$N$ tensor $`M\in\mathbb{R}^{D\times\cdots\times D}`$:

```math
M[a_1,\ldots,a_N]
=
P\bigl(Y_t^{(1)}=a_1,\ldots,Y_t^{(N)}=a_N\bigr).
```

Under product emissions and stationary $\pi$:

```math
M[a_1,\ldots,a_N]
=
\sum_{k=1}^{K}
\pi_k
\prod_{n=1}^{N}
O^{(n)}_{a_n k}
```

or, as a CP decomposition,

```math
M
=
\sum_{k=1}^{K}
\pi_k\,
O^{(1)}_{:k}
\otimes
O^{(2)}_{:k}
\otimes
\cdots
\otimes
O^{(N)}_{:k}.
```

**Interpretation.** Each hidden state $k$ contributes a **rank-1**
tensor that is the outer product of the $k$-th emission columns across
channels. Decomposing $M$ **separates** the joint into per-state
product structure — exactly the stacked emission matrices
$`\{O^{(n)}\}`$ (plus weights $\pi$).

This is the “see all channels in one go” relationship. Pairwise sync and
same-time triplets are **marginals** of this same $M$.

## 2.2 Why naive $D^N$ is intractable

Storing or histogramming $M$ costs $D^N$ bins.

| $D$ | $N$ | $D^N$ |
|-----|-----|-------|
| 30 | 5 | $`\sim 2.4\cdot 10^{7}`$ |
| 30 | 8 | $`\sim 6.6\cdot 10^{11}`$ |
| 50 | 6 | $`\sim 1.6\cdot 10^{10}`$ |

With $`m\sim 10^{6}`$ samples almost all bins are empty; empirical dense
$M$ is useless. **The scientific question is not “compress a built
array” but “fit the low-rank factors without building the array.”**

## 2.3 What tensor formats buy you (representation vs estimation)

### CPD (already the exact model)

$M$ has **CP rank at most $K$**. Parameter count $\Theta(NDK)$, linear
in $N$. This is the generative emission law rewritten as a tensor.

### Tensor train / MPS

```math
M[a_1,\ldots,a_N]
=
G_1(a_1)\,G_2(a_2)\cdots G_N(a_N),
```

cores $`G_n(a)\in\mathbb{R}^{r_{n-1}\times r_n}`$. If bond ranks
$r_n\le r$, storage is $\mathcal{O}(NDr^{2})$ — **linear in $N$**.

Because $M$ is CP rank $K$, it embeds in a TT with ranks
$\operatorname{TT-rank}(M)\le K$. So in exact arithmetic the
exponential is an artifact of the **dense** layout, not of the
**information**.

**Critical caveat.** TT-SVD / naive cross methods need unfoldings or
fibers that are still exponential unless you use **structure-aware /
streaming / implicit** algorithms that never form $M$. Tensors make the
**parameterization** tractable; they do not make a dense contingency
table tractable.

### The tractable estimation paradigm

Fit $`\{O^{(n)}\},\pi`$ by optimizing a loss that only touches **observed
multi-indices** $`(Y_t^{(1)},\ldots,Y_t^{(N)})`$, e.g. sparse CP-ALS,
SGD on reconstruction or multinomial likelihood, or TT-cross with
estimated fibers. Cost scales like $\mathrm{poly}(N,D,K,m)$, not $D^N$.

Multistream BW already does the likelihood version of this for emissions
(pointwise CP evaluation + FB). An explicit CP/TT fit of $M$ would be the
**moment / factorization** twin of that emission story.

## 2.4 Hierarchy of same-time cross-channel moments

| Order | Object | Identifies | Status / priority |
|-------|--------|------------|-------------------|
| 2 | $`M^{(n,n')}=P(Y_t^{(n)},Y_t^{(n')})`$ | pairwise product $O$ | **done** (sync / fit 4) |
| 3 | triplets $`P(Y_t^{(n)},Y_t^{(n')},Y_t^{(n'')})`$ | stronger product $O$ | TODO, **lower** priority |
| $N$ | full $M$ | all stacked $`O^{(n)},\pi`$ | theory: implicit CP/TT; never dense $D^N$ |

All of these are **same-time**. None of them involve $T$ except through
$\pi=\pi(T)$.

## 2.5 The hard limit: no $T$ from same-time structure alone

Even a **perfect** recovery of $M$ (exact $`\{O^{(n)}\}`$ and $\pi$) does
**not** determine $T$.

Reason: $M$ depends on the law of $X_t$ only through the **marginal**
$\pi$. Any transition matrix with the same stationary distribution
produces the **same** same-time joint. Formally, if $T\pi=\pi=T'\pi$,
then

```math
M(T,\{O^{(n)}\})
=
M(T',\{O^{(n)}\}).
```

So:

- Same-time CP/TT / sync / triplets → **emission geometry** (and $\pi$).
- **Transitions** require **time**: within-channel JPTs, cross-channel
  lags, or path likelihood (BW’s $\xi$).

**Cross-channel lag-1** (higher-priority TODO):

```math
P\bigl(Y_t^{(n)}=a,\, Y_{t+1}^{(n')}=b\bigr)
=
\sum_{i,j}
\pi_i\, T_{j i}\, O^{(n)}_{a i}\, O^{(n')}_{b j}.
```

This **does** mix $T$ with two channels’ emissions. It is the natural
moment bridge between “all channels at once” (Chapter 2) and “shared
dynamics” (Chapter 1 / BW).

**Space–time dream object** (not required for a first design): a tensor
with both channel modes and time modes. That can in principle carry both
product-$O$ and $T$; cost and identifiability explode unless heavily
structured (CP/TT with known HMM factors).

## 2.6 How Chapter 1 and Chapter 2 must compose

A complete moment method needs **both**:

```text
                    ┌─────────────────────────────┐
   same-time M      │  CP / TT / sync / triplets   │ → {O^{(n)}}, π
   (channels)       └──────────────┬──────────────┘
                                   │
                                   │  still need T
                                   ▼
   temporal         ┌─────────────────────────────┐
   (lags / JPT /    │  within-ch JPT CPD, lag-1,   │ → T
    FB)             │  coupling, or BW ξ           │
                    └─────────────────────────────┘
```

Today’s coupled CPD pipeline is strong on the **bottom** box
(per-channel temporal JPTs + coupling on $T$) and weak on the **top**
box (only pairwise sync so far). BW is strong on **both** implicitly
(product emission every $t$ + full-path $\xi$), which is why it still
wins on mild accuracy at higher compute cost.

Solving the top box (even with TT) **without** the bottom box leaves $T$
unidentified. Solving only the bottom box leaves unused the strongest
cross-channel emission relationship.

---

# Chapter 3 — Catalogue of probabilistic exploits via tensor decompositions

Use this as a menu of moment / factorization ideas. “Exploit” = a
conditional independence or Markov structure that becomes a low-rank
tensor identity.

## 3.1 Already used (or partially)

| # | Exploit | Tensor / moment | Recovers |
|---|---------|-----------------|----------|
| A | Markov + emission CI **within** channel | order-3 JPT $\underline{\mathbf{P}}^{(n)}$ | $O^{(n)}, T$ (Form 2 CPD) |
| B | Product emissions **across** channels at fixed $t$ (pairwise) | $M^{(n,n')}$ | refine $O$ (sync) |
| C | Shared $T$ across channels | coupling / stacked $C\approx OT$ | one $T$ |
| D | Full path + product emissions | (no dense tensor; FB) | MLE $(T,O)$ — BW |

## 3.2 Same-time cross-channel (Chapter 2 family)

| # | Exploit | Object | Notes |
|---|---------|--------|-------|
| E | Product emissions, order 3 | same-time triplets | stronger $O$ than pairs; $D^3$ per triple |
| F | Product emissions, order $N$ | full $M$ | exact CP rank $K$; **implicit** fit only |
| G | TT / hierarchical format of $M$ | TT cores rank $\le K$ | representation; need streaming/cross estimation |
| H | Conditional fibers of $M$ | $`P(Y^{(n)}\mid Y^{(S)})`$ for subset $S$ | TT-cross style queries |

## 3.3 Temporal / transition-oriented

| # | Exploit | Object | Notes |
|---|---------|--------|-------|
| I | Cross-channel lag-1 | $`P(Y_t^{(n)}, Y_{t+1}^{(n')})`$ | mixes $`O^{(n)},T,O^{(n')}`$; priority for hard $T$ |
| J | Cross-channel lag-$\ell$ | $`P(Y_t^{(n)}, Y_{t+\ell}^{(n')})`$ | involves $T^{\ell}$; weak if mixing is fast |
| K | Two-channel space–time triple | e.g. $`(Y_t^{(n)}, Y_t^{(n')}, Y_{t+1}^{(n)})`$ | richer; larger alphabet |
| L | Longer within-channel windows | order-4+ temporal | diminishing returns vs $D^{4}$; FB aggregates better |

## 3.4 Hybrid / likelihood-flavoured (still tensor-adjacent)

| # | Exploit | Idea |
|---|---------|------|
| M | Pointwise CP likelihood on multi-indices | SGD/EM on $`\prod_n O^{(n)}(Y_t^{(n)}\mid k)`$ without FB (emission-only) |
| N | Short FB refine after CPD | CPD warm-start → few multistream BW iterations |
| O | Soft-count tensors from $\gamma,\xi$ | treat BW posteriors as weights for moment matching |
| P | Emission noise models | misspecification: observed law ≠ clean $O$; needs explicit noise or BW-on-noisy |

## 3.5 What each family cannot do alone

- **Same-time only (E–H):** no $T$ (only $\pi$).
- **Single-channel temporal only (A):** weak use of cross-channel product structure.
- **Pairwise only (B):** misses higher-order product constraints BW uses every step.
- **Full $D^N$ dense (F naive):** intractable; must stay implicit.

---

# Chapter 4 — Design conclusions (short)

1. Same-time $M$ is exact CP rank-$K$ structure across channels; sync is its pairwise shadow.
2. Never materialize dense $D^N$; fit factors from samples.
3. $M$ alone cannot learn $T$; temporal structure is mandatory.
4. Inter-channel label alignment is a first-class job for joint $M$ (Chapter 5), not only for coupling heuristics.
5. Hard-$T$ regimes need long-horizon information (Chapter 6); short lags alone will not close the gap to BW.
6. The ambitious programme is a **joint** estimator whose blocks are
   cross-channel $O$ structure and long-horizon $T$ (Chapter 7) — not
   necessarily a one-shot A-then-B pipeline.

---

# Chapter 5 — Inter-channel permutation and the joint $M$ factorization

## 5.1 Two different permutation problems

| Ambiguity | Meaning | Who resolves it |
|-----------|---------|-----------------|
| **Global / ground-truth** | Recovered state labels vs true labels | Impossible from unlabeled data alone (evaluation uses matching) |
| **Inter-channel** | Channel $n$’s columns of $O^{(n)}$ vs channel $n'$’s | A joint model can force a **shared** label set |

Today’s coupled CPD mostly fights the second problem with a **coupling block** after each channel has done its own temporal CPD (each channel free to permute independently). That is reactive alignment.

## 5.2 Why joint same-time $M$ fixes inter-channel labels

The CP

```math
M
=
\sum_{k=1}^{K}
\pi_k\,
O^{(1)}_{:k}
\otimes
\cdots
\otimes
O^{(N)}_{:k}
```

has a **single** latent index $k$ shared by every factor. Any column permutation must be applied to **all** $O^{(n)}$ together (and to $\pi$). There is no room for channel-wise relative permutations inside an exact CP of $M$.

So a successful fit of $M$ does not just refine emissions — it **synchronizes** channels onto one labelling. That is exactly the multi-view / product-of-emissions mixture story: channels are noisy views of one discrete latent $X_t$ ([Anandkumar, Hsu, Kakade, 2012](../references.md#ref-anandkumar2012)). Sync (pairwise) is a weak, iterative version of the same idea; full (implicit) CP of $M$ is the strong version.

Global ground-truth labelling remains free: one overall permutation of $\{1,\ldots,K\}$.

## 5.3 Fitting $M$ from samples without ever touching $D^N$

Empirical $M$ is a histogram over multi-indices
$(Y_t^{(1)},\ldots,Y_t^{(N)})\in\{1,\ldots,D\}^N$.
With $m$ samples there are at most $m$ nonzero bins — a **sparse** order-$N$ tensor. Never allocate $D^N$ storage.

Practical estimators (all $O(m\cdot\mathrm{poly}(N,D,K))$):

1. **Streaming / sparse CP-ALS.** Maintain factors $\{O^{(n)}\},\pi$; cycle modes; each ALS normal equation only sums over observed multi-indices (or mini-batches of times $t$).
2. **Same-time multinomial MLE (mixture).** Maximize
   ```math
   \sum_{t=1}^{m}
   \log
   \Bigl(
   \sum_{k=1}^{K}
   \pi_k
   \prod_{n=1}^{N}
   O^{(n)}(Y_t^{(n)}\mid k)
   \Bigr)
   ```
   by EM or SGD. This is **exactly** BW’s product-emission exploit with **no** forward–backward — a pure emission / alignment stage. Cost linear in $m,N,K,D$.
3. **TT / MPS format of $M$.** Because CP-rank$(M)\le K$, TT-ranks $\le K$ suffice. Sparse TT-ALS or TT-cross on fibers estimated from data ([Kuznetsov & Oseledets, 2019](../references.md#ref-kuznetsov2019) do the **temporal** analogue). Representation is linear in $N$; estimation must stay sample-driven.

**Recommended default for Part A:** (2) same-time mixture MLE or streaming CP — same probabilistic object, no dense tensor, automatic inter-channel sync.

---

# Chapter 6 — Why short temporal moments struggle on hard $T$, and what “long horizon” could mean

## 6.1 Diagnosis

Within-channel order-3 JPTs (and lag-1 matrices) only see length-$2$ or length-$3$ windows. When $T$ is hard (near-identity, tiny spectral gap, sticky states), short windows carry **weak** transition signal: consecutive observations are almost exchangeable under a sticky chain, and $T$ is poorly conditioned in Form-2 maps $C\approx OT$.

BW is strong here because forward–backward aggregates soft transition counts $\xi_t$ over the **entire** length-$m$ path, using every observation under the product emission $\prod_n O^{(n)}(Y_t^{(n)}\mid\cdot)$. Pairwise lags and single JPT triples do **not** invent that aggregation; stacking more short local moments helps only mildly.

## 6.2 Long-horizon / whole-sequence structure without full dense tensors

Candidates that try to capture “long stretch” information while staying algebraic / tensorial:

| Approach | Object | Horizon | Notes |
|----------|--------|---------|-------|
| **Past–future spectral (Hsu et al.)** | SVD / CCA of block correlations between past and future observation features | effective memory via block length $L$ | Classical spectral HMM; fast; needs good features |
| **Temporal TT of windows** | joint $P(Y_t,\ldots,Y_{t+d-1})$ in TT ([Kuznetsov & Oseledets, 2019](../references.md#ref-kuznetsov2019)) | window order $d$ | Sparse ALS; $d$ is a knob; single-channel alphabet $D$ |
| **Observable operators / PSR** | operators $A_y$ acting on belief space | arbitrary length by products | Closely related to spectral HMM |
| **Multichannel feature map + spectral** | replace scalar $Y_t$ by product-emission scores or one-hots from all channels | same as Hsu, richer features | Natural once Part A gives aligned $O^{(n)}$ |
| **Fixed-$O$ path objective in $T$** | maximize $P(Y_{1:m}^{(1:N)}\mid T,\{O\})$ in $T$ only (or few FB sweeps) | full $m$ | Hybrid; often the pragmatic way to inherit BW’s horizon |

**Honesty check.** Asymptotically, under a well-specified model, **MLE (BW)** is efficient. A pure moment method should not be expected to **beat** a well-initialized, fully converged multistream BW in infinite-data accuracy. Realistic wins:

- match BW accuracy at far lower cost;
- beat BW when BW is trapped in bad local optima;
- stay accurate when short-window CPD collapses on hard $T$, by using longer algebraic horizon or a short FB refine.

---

# Chapter 7 — Joint programme: cross-channel $O$ and long-horizon $T$

“Two parts” names **two structural ingredients**, not a requirement to
estimate them in isolation once and stop. The natural object is a **joint**
optimization over $(T,\{O^{(n)}\},\pi)$ that uses both same-time product
structure and temporal / path structure — the same spirit as multistream
BW, but with the same-time side written explicitly as a CP / mixture
constraint (or loss term).

## 7.1 Joint objective (preferred framing)

One clean likelihood is already joint:

```math
\max_{T,\{O^{(n)}\},\pi}
\;
\log P\bigl(Y_{1:m}^{(1:N)}\mid T,\{O^{(n)}\},\pi\bigr)
```

with $\pi=T\pi$ and column-stochastic constraints. Multistream BW is EM on
this. A tensor-flavoured variant keeps the **same** likelihood (or a
moment surrogate) but parameterizes / regularizes the emission side by the
CP identity for $M$:

```math
M[a_1,\ldots,a_N]
=
\sum_{k}
\pi_k
\prod_{n}
O^{(n)}_{a_n k}.
```

Block-coordinate schemes then look like “Part A / Part B” only as
**alternating updates**:

```text
  jointly optimize (T, {O^{(n)}}, π)
           │
           ▼
   ┌─────────────────── loop ───────────────────┐
   │  update {O^{(n)}, π} from same-time CP /   │
   │  mixture terms (and/or FB γ’s)             │
   │           ▼                                │
   │  update T from path / lag / FB ξ /         │
   │  decode-and-count (see §7.4)               │
   └────────────────────────────────────────────┘
```

That is closer to what you want than a freeze-$O$-then-estimate-$T$ recipe.
Coupled CPD in `hmm_lib` is already an alternating joint method (fit ↔
coupling); the missing piece is a stronger same-time CP block and a
stronger long-horizon $T$ block inside the same loop.

## 7.2 What the blocks contribute

| Block | Uses | Supplies |
|-------|------|----------|
| Same-time CP / product mixture | multi-indices at each $t$ | aligned $\{O^{(n)}\}$, $\pi$; inter-channel label lock |
| Temporal / path | windows, lags, or full FB/Viterbi | $T$ (and refined soft states) |

$\pi$ alone never determines $T$: any $T$ with the same stationary law
gives the same $M$. Transitions need consecutive times.

## 7.3 Concrete update options for $T$ (inside the joint loop)

1. Current Form-2 / coupling on within-channel JPTs (short horizon).
2. Cross-channel lag-1 linear systems with current $O$.
3. Spectral past–future on multichannel features.
4. Soft or hard decode-and-count along the length-$m$ path (§7.4).
5. Full forward–backward $\xi$ update (BW’s $T$-step) — the statistically
   clean version of (4).

## 7.4 Decode-and-count: do we still need a “Part B”?

Suppose same-time CP / mixture has produced $\{O^{(n)}\}$ and $\pi$.
A tempting shortcut:

1. For each $t$, pick a state
   ```math
   \hat x_t
   =
   \arg\max_k
   \;
   \pi_k
   \prod_{n=1}^{N}
   O^{(n)}(Y_t^{(n)}\mid k)
   ```
   (local MAP under the **stationary mixture**, no Markov prior).
2. Count transitions
   ```math
   \hat T_{ji}
   \propto
   \#\{t: \hat x_t=i,\,\hat x_{t+1}=j\}
   ```
   and column-normalize.

**What this gets right.** It uses the whole length-$m$ sequence; it builds
an explicit $T$ from $\{O^{(n)}\}$; it resembles the M-step of Viterbi
training (segmental $k$-means) **if** the decoded path were the HMM MAP
path.

**What it gets wrong if you stop there.**

- Local MAP uses only $\pi$, not $T$. Consecutive $\hat x_t$ are decoded
  **independently**. That is not “the most likely state sequence of the
  HMM.” The HMM MAP path is Viterbi:
  ```math
  \hat x_{1:m}
  =
  \arg\max_{x_{1:m}}
  \;
  P(x_1)\prod_t T_{x_{t+1}x_t}
  \prod_{t,n}
  O^{(n)}(Y_t^{(n)}\mid x_t),
  ```
  which **already depends on $T$**. So you cannot get the true most-likely
  path from $O$ alone; you need a transition matrix (or a prior over paths).
- Independent local decoding is noisy when emissions overlap → transition
  counts are biased (spurious flips, distorted self-transition rates).
- Soft analogue without $T$: mixture responsibilities
  $\gamma_t(k)\propto\pi_k\prod_n O^{(n)}(Y_t^{(n)}\mid k)$, then
  $\xi_t(i,j)\approx\gamma_t(i)\gamma_{t+1}(j)$. That assumes consecutive
  latents are independent given the stationary law — **false** under an
  HMM — and yields a poor $T$.

**When decode-and-count becomes BW (or Viterbi training).**
Iterate:

1. E-like: soft FB $\gamma,\xi$ **or** hard Viterbi path, using current
   $(T,\{O^{(n)}\})$.
2. M-like: re-estimate $T$ from $\xi$ / path counts; re-estimate each
   $O^{(n)}$ from $\gamma$ (and optionally keep a same-time CP / product
   constraint).

That **is** multistream Baum–Welch (soft) or Viterbi training (hard) —
MLE / classification-EM on the joint path likelihood, not a different
estimator that avoids Part B. The CP view makes the emission / alignment
structure more explicit; the transition update is still a path-level count
under the current Markov model.

So: decode-and-count does **not** remove the need for a temporal block; it
**is** one implementation of that block. Done once with mixture-local MAP,
it is a crude initializer. Done with Viterbi/FB inside a joint loop, it is
(essentially) BW.

## 7.5 Relation to “beat BW”

A joint CP-aware method can still differ from vanilla BW:

- better **initialization / constraints** on $\{O^{(n)}\}$ (same-time CP,
  inter-channel sync);
- optional **moment** terms alongside likelihood;
- early stopping after few FB sweeps if CP warm-start is strong.

It should not be sold as “counts instead of MLE.” Soft FB counts **are**
the M-step of MLE. Hard path counts are a related classification-EM
surrogate.

## 7.6 Will this beat BW?

**Optimistic case.** Strong same-time CP constraints + path-level $T$
updates find better basins / need fewer FB iterations than cold-start BW.

**Pessimistic case.** Overlapping emissions make same-time mixtures hard;
joint nonconvexity remains; converged BW MLE still wins on accuracy.

**Engineering target.** Match or beat multistream BW on hard spread /
sticky-$T$ panels at lower cost; ablate CP block vs FB/Viterbi $T$ block.

---

# Chapter 8 — The star tensor-network sketch (core $K^N$, leaves $O^{(n)}$)

Hand sketch (same-time $M$ as a hub, then a Tucker-like star):

![Same-time M vs star network with core C and emission factors](figures/m_star_tensor_network.png)

Left: dense order-$N$ tensor $M$ (cost $D^N$). Right: Tucker / star factorization

```math
M
=
C
\times_1 O^{(1)}
\times_2 O^{(2)}
\cdots
\times_N O^{(N)},
```

with core $C\in\mathbb{R}^{K\times\cdots\times K}$ ($K^N$ entries) and factors $O^{(n)}\in\mathbb{R}^{D\times K}$.

## 8.1 What the true HMM puts in that core

Under **shared** $X_t$ and product emissions, $M$ is **CP rank $K$**, which is the **superdiagonal Tucker** special case (sometimes called the
“diagonal” or “superdiagonal” core in $N$ modes):

```math
C[k_1,\ldots,k_N]
=
\begin{cases}
\pi_k & \text{if }k_1=\cdots=k_N=k,\\
0 & \text{otherwise.}
\end{cases}
```

Only the $K$ entries where **all** latent indices agree can be nonzero;
those entries are exactly the stationary weights $\pi_k$. Off-superdiagonal
mass would mean different channels being explained by **different** latent
labels at the same $t$, which the shared-state HMM forbids.

So the “cross-channel relationship” is not a dense entanglement among
different state indices — it is the hard constraint that **all channels
share the same state**. A free dense $C$ **overparameterizes** the
generative model.

## 8.2 Superdiagonal core $\Rightarrow$ ordinary CPD

Constraining $C$ to be superdiagonal collapses Tucker to CP. Substituting
the core above into the star network gives

```math
M[a_1,\ldots,a_N]
=
\sum_{k=1}^{K}
\pi_k
\prod_{n=1}^{N}
O^{(n)}_{a_n k}
=
[\![\pi;\, O^{(1)},O^{(2)},\ldots,O^{(N)}]\!].
```

Yes: **it is just another CPD problem**, of order $N$, whose factor
matrices are precisely the emission matrices $O^{(1)},\ldots,O^{(N)}$ and
whose weights are $\pi$. No separate “core tensor learning” step remains
once the superdiagonal constraint is hard-wired.

Implications:

- Algorithms: CP-ALS, hierarchical ALS, or same-time mixture EM/SGD on
  samples — all estimate the same factors.
- Identifiability: one shared column permutation across all $O^{(n)}$
  (inter-channel sync, Chapter 5).
- Parameters: $\Theta(NDK + K)$, linear in $N$ — never $K^N$ or $D^N$.
- Still **no $T$** inside this CPD: only $\pi$. Recovering transitions
  needs consecutive times (Chapter 7).

## 8.3 Free $K^N$ core vs superdiagonal (practical)

| Hope | Verdict |
|------|---------|
| Soft inter-channel permutation as off-superdiagonal mass in $C$ | Possible as a **relaxation**; true HMM should drive that mass to $0$. Extra gauge freedom between $C$ and the $O^{(n)}$. |
| Read $T$ off $C$ | **No.** Same-time $C$ only knows the law of latents **at one $t$**. |
| Avoid $D^N$ while fitting Tucker | Sample-based Tucker updates are possible; cost tracks $K^N$. Prefer superdiagonal / CP unless $K^N$ is tiny. |
| Diagnostic | After a free-Tucker fit, fraction of mass on the superdiagonal measures how well shared-state product emissions explain $M$. |

## 8.4 Recommendation on the sketch

Read the star as Tucker intuition, then **impose the superdiagonal
constraint** and solve the order-$N$ CPD with factors $\{O^{(n)}\}$ and
weights $\pi$. Fold that CPD (or its likelihood form) into the **joint**
loop of Chapter 7 together with a path-level $T$ update — not as a
standalone replacement for dynamics.

**Temporal** tensor networks remain the right picture for dynamics: a
windowed or length-$m$ MPS/TT with bond dimension $K$ is essentially an
HMM ([Glasser et al., NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/b86e8d03fe992d1b0e19656875ee557c-Abstract.html)).
That is a different network from the same-time star over channels.

---

# Chapter 9 — Prior art: what already exists (and what does not)

Parts of this programme are known; the specific **joint** use of
multichannel same-time CP structure with long-horizon / path-level $T$
updates (vs length-3 JPT alone) is less standardized as a package.

| Piece | Existing work | Gap vs our setting |
|-------|---------------|--------------------|
| Multi-view moments / product emissions | [Anandkumar et al., 2012](../references.md#ref-anandkumar2012); Song et al. nonparametric multi-view | Usually 3 views or generic mixtures; not wired as a CP block inside multichannel HMM joint training |
| Spectral HMM (past–future) | [Hsu, Kakade, Zhang, 2012](../references.md#ref-anandkumar2014) (and Hsu et al. JCSS) | Typically single stream; we can feed multichannel features |
| Tensor-decomp HMM moments | [Anandkumar et al., JMLR 2014](../references.md#ref-anandkumar2014) | Order-3 temporal; our within-channel JPT lineage |
| TT spectral HMM (temporal windows) | [Kuznetsov & Oseledets, 2019](../references.md#ref-kuznetsov2019) — **already in repo refs** | Single-channel joints of order $d$ in TT; not cross-channel $M$ |
| Pairwise co-occurrence HMM | [Huang, Fu, Sidiropoulos, ICML 2018](../references.md#ref-huang2018) | Pairs, not full $N$-way same-time |
| Multistream BW / joint EM | Baggenstoss; speech multi-stream HMM literature | Likelihood gold standard; soft decode-and-count **is** its $T$-step |
| Viterbi training / segmental $k$-means | classical speech HMM literature | Hard decode-and-count iterated with $T$; classification-EM |
| HMM ≡ non-negative MPS | Glasser et al. 2019; tensor-network probabilistic modelling | Representational equivalence; learning algorithms vary |
| Coupled CPD–HMM (this thesis) | [Brinkmann et al., 2025](../references.md#ref-brinkmann2025); `hmm_lib` | Strong on temporal JPT + coupling; weak on joint same-time CP of $M$ |

**Closest neighbours to the same-time block:** multi-view spectral /
mixture-of-products; sync CPD; same-time multinomial EM.

**Closest neighbours to the temporal block:** Hsu spectral; Kuznetsov–
Oseledets temporal TT; BW / Viterbi training (decode-and-count done right).

**Research bet:** make the same-time CP / product structure an explicit
block inside a **joint** loop with path-level $T$ updates, and test whether
that constraint improves basins and hard-$T$ behaviour vs vanilla
multistream BW and vs length-3 coupled CPD alone.

---

# Chapter 10 — Working hypotheses (for later experiments)

1. Same-time CP / mixture terms **reduce inter-channel permutation error**
   vs coupling-only on hard emission geometry.
2. Folding that CP block into the existing coupled loop **improves $T$**
   even before changing the transition update.
3. One-shot local-MAP decode-and-count from $\pi,O$ alone is a **weak**
   $T$; iterated Viterbi/FB counts match BW-class methods.
4. Lag-1 alone will **not** match BW on sticky $T$.
5. Free Tucker core $C$ of size $K^N$ will collapse toward the superdiagonal
   or overfit; it will not yield $T$. Superdiagonal ⇒ ordinary CPD in
   $\{O^{(n)}\},\pi$.
6. Best speed/accuracy compromise: CP-aware joint updates + few
   multistream FB iterations (or CP warm-start → short BW).

---

# Appendix — Pointers into this repo

| Topic | Doc / code |
|-------|------------|
| HMM assumptions | `docs/theory/hmm.md` |
| JPT / moments | `docs/theory/jpt.md` |
| CPD / Form 2 | `docs/theory/cpd.md` |
| Fit × coupling taxonomy | `docs/solvers/combo_taxonomy.md` |
| Sync CPD | `docs/solvers/fit_blocks.md` (fit 4), `hmm_lib/solvers/coupled/fit/sync_cpd.py` |
| Pair builder | `JPTBuilder.cross_channel_pairs` |
| Baum–Welch | `docs/solvers/baum_welch.md` |
| Living checklist | `TODO.md` (lags, triplets, TT sketch) |
| Star-network sketch | `docs/theory/figures/m_star_tensor_network.png` |

**Default experimental panel:** Uncoupled, `1a`, `1b`, `2c`, `3c`, `4b`,
optional `BW_multistream`.
