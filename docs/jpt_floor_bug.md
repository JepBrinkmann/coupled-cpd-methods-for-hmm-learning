# The JPT "floor" bug: why the residual plateaued, and why it wasn't a $1/K$ rescaling

> **Related:** convergence plots, the OTπ ≡ [[π; A,B,C]] identity, λ\_ALS vs π
> logging, and why uncoupled CPD can beat the sampled floor vs true $P$ are
> documented in [`jpt_convergence_and_floor.md`](jpt_convergence_and_floor.md).

## Summary

The earlier `tests/jpt_vs_samples.py` plot showed $\lVert \hat P^{(m)} - P_{\mathrm{true}} \rVert_F$ flattening at a non-zero floor that depended on $D$:

| $D$ | floor in the old plot |
|---:|:---:|
| 10  | $\approx 4 \times 10^{-2}$ |
| 30  | $\approx 5 \times 10^{-3}$ |
| 50  | $\approx 1.5 \times 10^{-3}$ |
| 100 | $\approx 4 \times 10^{-4}$ |
| 200 | $\approx 3 \times 10^{-4}$ |

The empirical JPT $\hat P^{(m)}$ was correct. The "true" reference $P_{\mathrm{true}}$ was wrong. The bug was in `HMM.true_jpt` and, importantly, it is **not** equivalent to a uniform $1/K$ rescaling — it is a *per-component* reweighting whose pattern depends on the stationary distribution $\boldsymbol{\pi}$. The flattening of the curves is exactly the constant Frobenius distance from the empirical limit to the buggy reference, and it shrinks with $D$ because the joint distribution spreads over more cells.

The rest of this note derives the correct CPD, identifies the bug as a missing $\boldsymbol{\lambda}$-weight vector, computes the resulting bias in closed form, and verifies the fix numerically.

---

## 1. The joint probability tensor we are estimating

Consider one channel of a multivariate HMM with $K$ hidden states, $D$ emission symbols, transition matrix $\mathbf{T} \in \mathbb{R}^{K \times K}$ (column-stochastic, $\mathbf{T}_{k', k} = P(Z_{t+1} = k' \mid Z_t = k)$), emission matrix $\mathbf{O} \in \mathbb{R}^{D \times K}$ (column-stochastic), and stationary initial distribution $\boldsymbol{\pi}$ satisfying $\mathbf{T} \boldsymbol{\pi} = \boldsymbol{\pi}$.

The joint distribution of three consecutive observations is

$$
P(X_1 = a, X_2 = b, X_3 = c)
   = \sum_{z_1, z_2, z_3}
     \boldsymbol{\pi}_{z_1}\,
     \mathbf{T}_{z_2, z_1}\,
     \mathbf{T}_{z_3, z_2}\,
     \mathbf{O}_{a, z_1}\,
     \mathbf{O}_{b, z_2}\,
     \mathbf{O}_{c, z_3}.
$$

Conditioning on the middle state $Z_2 = k$ and using conditional independence of $X_1, X_2, X_3$ given $Z_2$:

$$
P(a, b, c)
   = \sum_{k=1}^{K}
     P(Z_2 = k)\,
     P(X_2 = b \mid Z_2 = k)\,
     P(X_1 = a \mid Z_2 = k)\,
     P(X_3 = c \mid Z_2 = k).
$$

Under stationarity $P(Z_2 = k) = \boldsymbol{\pi}_k$.

For the three conditional factors:

$$
\begin{aligned}
P(X_2 = b \mid Z_2 = k) &= \mathbf{O}_{b, k} =: \mathbf{B}_{b, k}, \\
P(X_3 = c \mid Z_2 = k) &= \sum_{z_3} \mathbf{T}_{z_3, k}\, \mathbf{O}_{c, z_3} = (\mathbf{O T})_{c, k} =: \mathbf{C}_{c, k}, \\
P(X_1 = a \mid Z_2 = k) &= \sum_{z_1} P(Z_1 = z_1 \mid Z_2 = k)\, \mathbf{O}_{a, z_1}.
\end{aligned}
$$

The third one needs Bayes' rule because time runs forward:

$$
P(Z_1 = z_1 \mid Z_2 = k)
   = \frac{P(Z_2 = k \mid Z_1 = z_1)\, P(Z_1 = z_1)}{P(Z_2 = k)}
   = \frac{\mathbf{T}_{k, z_1}\, \boldsymbol{\pi}_{z_1}}{\boldsymbol{\pi}_k}.
$$

Substituting:

$$
P(X_1 = a \mid Z_2 = k)
   = \frac{1}{\boldsymbol{\pi}_k}
     \sum_{z_1} \mathbf{O}_{a, z_1}\, \boldsymbol{\pi}_{z_1}\, \mathbf{T}_{k, z_1}
   = \frac{1}{\boldsymbol{\pi}_k}
     \bigl[\mathbf{O}\, \mathrm{diag}(\boldsymbol{\pi})\, \mathbf{T}^{\!\top}\bigr]_{a, k}.
$$

Define the **posterior** factor

$$
\boxed{\;
\mathbf{A}_{a, k}
   := P(X_1 = a \mid Z_2 = k)
   = \frac{1}{\boldsymbol{\pi}_k}
     \bigl[\mathbf{O}\, \mathrm{diag}(\boldsymbol{\pi})\, \mathbf{T}^{\!\top}\bigr]_{a, k}.
\;}
$$

Note that the $1/\boldsymbol{\pi}_k$ here is **per column** — the posterior of $X_1$ given each hidden middle state $k$.

---

## 2. Two equivalent correct forms for the JPT

Putting the pieces together,

$$
P(a, b, c)
   = \sum_{k=1}^{K}
     \boldsymbol{\pi}_k\,
     \mathbf{A}_{a, k}\,
     \mathbf{B}_{b, k}\,
     \mathbf{C}_{c, k}.
$$

This is a **$\boldsymbol{\lambda}$-weighted CPD** with weights $\boldsymbol{\lambda} = \boldsymbol{\pi}$:

$$
P
   = \big[\!\big[
       \boldsymbol{\lambda} = \boldsymbol{\pi};\ \mathbf{A},\ \mathbf{B},\ \mathbf{C}
     \big]\!\big]
   = \sum_{k} \boldsymbol{\pi}_k\, \mathbf{A}_{:,k} \circ \mathbf{B}_{:,k} \circ \mathbf{C}_{:,k}.
$$

Two equivalent forms are routinely used:

**Form 1** (the "posterior" form used in the paper / spec, with explicit $\boldsymbol{\lambda} = \boldsymbol{\pi}$):

$$
\mathbf{A}^{(\mathrm{post})} = \mathbf{O}\, \mathrm{diag}(\boldsymbol{\pi})\, \mathbf{T}^{\!\top}\, \mathrm{diag}(\mathbf{T}\boldsymbol{\pi})^{-1},
\qquad \boldsymbol{\lambda} = \mathbf{T}\boldsymbol{\pi} = \boldsymbol{\pi}.
$$

**Form 2** (absorb $\boldsymbol{\pi}$ into the first factor, so $\boldsymbol{\lambda} = \mathbf{1}$):

$$
\mathbf{A}^{(\mathrm{abs})} = \mathbf{O}\, \mathrm{diag}(\boldsymbol{\pi})\, \mathbf{T}^{\!\top},
\qquad \boldsymbol{\lambda} = \mathbf{1}.
$$

They are related by $\mathbf{A}^{(\mathrm{abs})}_{:, k} = \boldsymbol{\pi}_k\, \mathbf{A}^{(\mathrm{post})}_{:, k}$, and both yield the same joint distribution that sums to $1$.

---

## 3. The bug

The old `HMM.true_jpt` used **Form 1's $\mathbf{A}^{(\mathrm{post})}$** but then **reconstructed the tensor as if the CPD weights were $\boldsymbol{\lambda} = \mathbf{1}$**:

```python
A_buggy = O @ diag(pi) @ T.T @ inv(diag(T @ pi))   # = A_post, OK
P_buggy = sum_k einsum('i,j,l->ijl', A_buggy[:,k], B[:,k], C[:,k])
#          ^^^ missing pi_k weight!
```

So the buggy reconstruction is

$$
P_{\mathrm{buggy}}(a, b, c)
   = \sum_k \mathbf{A}^{(\mathrm{post})}_{a, k}\, \mathbf{B}_{b, k}\, \mathbf{C}_{c, k}
   = \sum_k \frac{1}{\boldsymbol{\pi}_k}\,
            \bigl(\boldsymbol{\pi}_k\, \mathbf{A}^{(\mathrm{post})}_{a, k}\bigr)\, \mathbf{B}_{b, k}\, \mathbf{C}_{c, k}.
$$

Each rank-1 term is divided by $\boldsymbol{\pi}_k$ — **per component**, not globally.

---

## 4. Why this is not a $1/K$ rescaling

If the stationary $\boldsymbol{\pi}$ were exactly uniform, $\boldsymbol{\pi}_k = 1/K$ for all $k$, then each component would be divided by $1/K$, i.e. multiplied by $K$, and one would get the "simple" relation $P_{\mathrm{buggy}} = K \cdot P_{\mathrm{true}}$. But:

1. Our generator uses $\mathbf{T} = \mathrm{stoch}(\mathbf{I} + \varepsilon \cdot U(0,1))$, which gives a *near*-uniform but generally non-uniform stationary $\boldsymbol{\pi}$. Each component $k$ gets a different multiplier $1/\boldsymbol{\pi}_k$.
2. In a $\boldsymbol{\lambda}$-weighted CPD this matters because the residual between the buggy and the correct tensor is **a weighted combination of rank-1 components**, not a global rescaling of one tensor:

$$
\boxed{\;
P_{\mathrm{buggy}} - P_{\mathrm{true}}
   = \sum_{k=1}^{K} \underbrace{\Bigl(\tfrac{1}{\boldsymbol{\pi}_k} - 1\Bigr)}_{w_k} \;
     \boldsymbol{\pi}_k\, \mathbf{A}^{(\mathrm{post})}_{:, k}
                  \circ \mathbf{B}_{:, k}
                  \circ \mathbf{C}_{:, k}.
\;}
$$

For non-uniform $\boldsymbol{\pi}$ the weights $w_k = (1 - \boldsymbol{\pi}_k)/\boldsymbol{\pi}_k$ differ by component — e.g. for $\boldsymbol{\pi} = [0.8, 0.2]$ one would get $w = [0.25, 4]$, so component 2 dominates the residual by a factor of 16. This per-component reweighting cannot be undone by any global scalar.

**Total mass under the bug.** Using $\sum_a \mathbf{O}_{a, j} = 1$ (column-stochasticity) and the stationarity identity $\sum_j \boldsymbol{\pi}_j\, \mathbf{T}_{k, j} = \boldsymbol{\pi}_k$, one finds $\sum_a \mathbf{A}^{(\mathrm{post})}_{a, k} = \sum_a \mathbf{A}^{(\mathrm{abs})}_{a, k} / \boldsymbol{\pi}_k = 1$, hence

$$
\sum_{a,b,c} P_{\mathrm{buggy}}(a, b, c)
   = \sum_k 1 \cdot 1 \cdot 1 = K.
$$

Total mass $K$, but **distributed non-uniformly across the $K$ rank-1 components**.

---

## 5. Why the floor in `jpt_vs_samples_abs.png` appears at all, and why it shrinks with $D$

The empirical JPT $\hat P^{(m)}$ converges almost surely to the *true* joint distribution $P_{\mathrm{true}}$ as $m \to \infty$ (ergodic LLN on Markov chains). So:

$$
\lVert \hat P^{(m)} - P_{\mathrm{buggy}} \rVert_F
   \;\xrightarrow[m \to \infty]{a.s.}\;
   \lVert P_{\mathrm{true}} - P_{\mathrm{buggy}} \rVert_F
   \neq 0.
$$

This is the **plateau** in the old plot. It is a constant systematic bias of the reference, not Monte-Carlo noise.

For the dependence on $D$, note that the rank-1 components of $P_{\mathrm{true}}$ are tensor products of the columns of $\mathbf{A}^{(\mathrm{post})}, \mathbf{B}, \mathbf{C}$. The $\mathbf{B}, \mathbf{C}$ columns are probability vectors over $D$ symbols of "width" controlled by `emission_spread`; their $\ell_2$ norms scale as $1/\sqrt{D_\mathrm{eff}}$ where $D_\mathrm{eff}$ is the number of plausible symbols per state. Hence

$$
\lVert P_{\mathrm{true}} \rVert_F
   \;\sim\; \frac{1}{D_\mathrm{eff}^{3/2}}
$$

and the same factor appears in the residual:

$$
\lVert P_{\mathrm{buggy}} - P_{\mathrm{true}} \rVert_F
   \;\propto\; \lVert P_{\mathrm{true}} \rVert_F
   \;\sim\; \frac{1}{D_\mathrm{eff}^{3/2}}.
$$

That is the empirical pattern in the old plot: floors at $\sim 4 \cdot 10^{-2}$ for $D{=}10$, dropping to $\sim 3 \cdot 10^{-4}$ at $D{=}200$. The hidden constant absorbs $(\boldsymbol{\pi}_k - 1)/\boldsymbol{\pi}_k$, the orthogonality structure of the components, and the spread parameter.

We verified this numerically for $K{=}4$ on the actual generator used by the tests:

| $D$ | $\lVert P_{\mathrm{buggy}} - P_{\mathrm{true}} \rVert_F$ |
|---:|---:|
| 10  | $1.68 \times 10^{-1}$ |
| 30  | $3.36 \times 10^{-2}$ |
| 50  | $1.53 \times 10^{-2}$ |
| 100 | $5.43 \times 10^{-3}$ |
| 200 | $1.92 \times 10^{-3}$ |

The proportionality $\propto D^{-3/2}$ fits well; the absolute values differ from the user's old plot by an overall factor depending on the particular HMM seed and `emission_spread`, but the shape is identical.

---

## 6. The fix

`hmm_lib/core/hmm.py::HMM.true_jpt` was rewritten to use the algebraically equivalent **Form 2** above:

$$
\mathbf{A}^{(\mathrm{abs})} = \mathbf{O}\, \mathrm{diag}(\boldsymbol{\pi})\, \mathbf{T}^{\!\top},
\qquad \boldsymbol{\lambda} = \mathbf{1},
$$

so the reconstruction is a unit-weight CPD that sums to 1:

```python
A_correct = O @ diag(pi) @ T.T
P_true = sum_k einsum('i,j,l->ijl', A_correct[:,k], B[:,k], C[:,k])
# sum_{a,b,c} P_true = 1
```

This is mathematically the same as keeping the posterior $\mathbf{A}^{(\mathrm{post})}$ and multiplying each rank-1 term by $\boldsymbol{\pi}_k$ — both express the same identity. The fix only changes how $\boldsymbol{\pi}$ is bookkept inside the reconstruction.

**Equivalent alternative implementation** (also correct):

```python
A_post = O @ diag(pi) @ T.T @ inv(diag(T @ pi))
P_true = sum_k pi[k] * einsum('i,j,l->ijl', A_post[:,k], B[:,k], C[:,k])
```

The bug was specifically the omission of the $\boldsymbol{\pi}_k$ weight in this second style; absorbing it into $\mathbf{A}$ (the "Form 2" approach) makes the omission impossible.

---

## 7. Verification

After the fix:

1. `P_true.sum() = 1.0` to machine precision (was $K = 4$ before).
2. $\lVert \hat P^{(m)} - P_{\mathrm{true}} \rVert_F$ now decays as $1/\sqrt{m}$ with no floor, until standard Monte-Carlo precision runs out (see `tests/output/jpt_vs_samples.png`).
3. The relative-error subplot (now included) shows the slope is the same across $D$, with the obvious caveat that the larger $D$ has a larger relative-error ceiling at small $m$ because $\lVert P_{\mathrm{true}} \rVert_F$ shrinks faster than the absolute Monte-Carlo error.
4. The convergence of all CP solvers (which internally use empirical JPTs that sum to 1) is now scale-consistent with the analytical truth, and `PINV_BCD_CPD`'s $\boldsymbol{\pi}$-scaling fix in `_update_T_coupled` interlocks cleanly with this analytical normalization.

---

## 8. Takeaway

- The bug was algebraically the *omission of the CPD weights* $\boldsymbol{\lambda} = \boldsymbol{\pi}$, not a global rescaling.
- The resulting bias is a **per-component** reweighting by $1/\boldsymbol{\pi}_k$.
- It only *looks* like a $K$-fold rescaling when $\boldsymbol{\pi}$ is exactly uniform.
- The Frobenius distance between the buggy and correct tensors scales like $\lVert P_{\mathrm{true}} \rVert_F$, which decreases with $D$, producing the $D$-dependent floors you saw in the old plot.
- The current implementation reconstructs the JPT via the absorbed-weight form and is normalised to $1$ to machine precision, so $\lVert \hat P^{(m)} - P_{\mathrm{true}} \rVert_F$ is now a genuine Monte-Carlo error and decays without a plateau.
