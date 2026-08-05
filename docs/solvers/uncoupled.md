# UncoupledCPD

**Standalone** (outside the coupled fit × coupling grid —
[combo taxonomy](combo_taxonomy.md)).

**Independent CP-ALS on each channel’s JPT.** No shared $T$ during
optimization; channels are reconciled only after fitting. This is the
baseline that ignores the multivariate structure until the end.

Code: [`hmm_lib/solvers/legacy/uncoupled.py`](../../hmm_lib/solvers/legacy/uncoupled.py).
There is no `hmm_lib/solvers/cpd/uncoupled.py`; `hmm_lib/solvers/cpd/`
only re-exports the class. The public import is

```python
from hmm_lib.solvers import UncoupledCPD
```

which resolves through `hmm_lib/solvers/cpd/__init__.py` to the legacy
module. Unlike the coupled solvers, this one is a standalone class — it
does not go through `JPTSolver` or the fit/coupling registry.

---

## Idea

For each channel, treat $\widehat{P}^{(n)}$ as an unconstrained weighted
CPD problem. Recover $(O^{(n)},T^{(n)},\pi^{(n)})$ from the fitted
factors via Form-2 inversion, then align the $T^{(n)}$ and average them
into one shared $\hat T$.

Competitive when emissions are well separated and $m$ is large; weaker
when channels need to borrow strength through $T$
([emission geometry](../theory/emission_difficulty.md)).

---

## Minimization problem

For each channel $n=1,\ldots,N$:

```math
\min_{A^{(n)},B^{(n)},C^{(n)},\lambda^{(n)}}
\Bigl\|
\widehat{P}^{(n)}
-
[\![\lambda^{(n)};\, A^{(n)}, B^{(n)}, C^{(n)}]\!]
\Bigr\|_F.
```

Alternating least squares cycles through modes
([tensor ops](../math/tensor_ops.md)):

```math
\begin{aligned}
A &\leftarrow
\arg\min_X
\| \widehat{P}_{(1)} - X(B\odot C)^\top \|_F^2,
\\
B &\leftarrow
\arg\min_X
\| \widehat{P}_{(2)} - X(A\odot C)^\top \|_F^2,
\\
C &\leftarrow
\arg\min_X
\| \widehat{P}_{(3)} - X(A\odot B)^\top \|_F^2,
\end{aligned}
```

then absorb column norms into $\lambda$ and renormalize factors
(standard CP scaling). Residual tracked:
$`\|\widehat{P}-[\![\lambda;A,B,C]\!]\|_F`$.

---

## Recovery and reconcile

After ALS converges per channel,

```math
O^{(n)}\leftarrow\psi(B^{(n)}),\qquad
T^{(n)}\leftarrow\psi\bigl(\mathrm{pinv}(B^{(n)})\,C^{(n)}\bigr),\qquad
\pi^{(n)}\leftarrow\lambda^{(n)}/\mathbf{1}^\top\lambda^{(n)}.
```

`reconcile_uncoupled_channels` then aligns state permutations across
channels (via $T$-matching, reference channel $0$) and averages the
aligned $T^{(n)}$ into one shared $\hat T$
([permutation matching](../permutation_matching.md)).

### $\pi$: the one real difference from the coupled solvers

This is the **only** solver that estimates $\pi$ from CP data rather than
from $T$. `cpd_factors_to_hmm` reads the per-channel initial distribution
straight off the normalized CP weights,
$\pi^{(n)}=\lambda^{(n)}/\mathbf{1}^{\top}\lambda^{(n)}$.

Every coupled combo instead sets $\pi\leftarrow\mathrm{stationary}(T)$
after each coupling step (and at init), never touching $\lambda$. So a
coupled fit assumes the chain is started in equilibrium; `UncoupledCPD`
does not have to.

**Caveat on the returned value.** The $\lambda$-based $\pi^{(n)}$ is
per-channel and is used for the per-channel diagnostics, but the $\pi$ in
the final `FitResult` is $\mathrm{stationary}(\hat T)$, computed by
`reconcile_uncoupled_channels` after averaging. The $\lambda$ estimate
therefore does not survive into the reported parameters — if you want it,
read it before reconciliation.

---

## Coupling

**None** during the fit. Shared-$T$ structure of the multivariate HMM
is used only in post-processing.

---

## API

```python
from hmm_lib.solvers import UncoupledCPD

result = UncoupledCPD(K=4, max_iter=500, tol=1e-8).fit(jpts)
```

| Parameter | Default | Role |
|-----------|---------|------|
| `K` | required | CP rank (= number of states) |
| `max_iter` | — | ALS iterations per channel |
| `tol` | — | relative residual / change stopping |
| `perm_method` | `"brute"` | method for final cross-channel align |
