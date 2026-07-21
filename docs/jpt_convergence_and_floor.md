# JPT convergence plots and the sampled floor

This note explains the canonical HMM JPT, what `05b_convergence_jpt.png`
shows, and how to read the two panels without reversing them.

For the `HMM.true_jpt` weight bug, see [`jpt_floor_bug.md`](jpt_floor_bug.md).

---

## 1. Canonical JPT

$$
P(a,b,c) = \sum_k \pi_k\, A_{a,k}\, B_{b,k}\, C_{c,k},
\quad \pi_k = P(Z_t=k),\; B=O,\; C=OT.
$$

`reconstruct_jpt_from_OTpi(O,T,π)` implements this π-weighted CPD.

---

## 2. What the figure plots

Per iteration, solvers log the HMM JPT from the current factors
(`reconstruct_jpt_from_OTpi`). The demo plots

$$
\frac{\sum_n \|P_{\mathrm{ref}}^{(n)} - P_{\mathrm{rec}}^{(n)}\|_F}
     {\sum_n \|P_{\mathrm{ref}}^{(n)}\|_F}
$$

in a **2×1 grid**:

| Panel | $P_{\mathrm{ref}}$ in formula | What you should see |
|-------|------------------------------|---------------------|
| **Top** | true $P$ | Curves **below** the sampling floor (~0.01–0.02): structured denoising |
| **Bottom** | empirical $\hat P^{(m)}$ | Curves **at** the dashed floor (~0.086): fit residual ≈ sampling noise |

The dashed line is

$$
\text{floor} = \frac{\|\hat P^{(m)} - P_{\mathrm{true}}\|_F}{\|P_{\mathrm{true}}\|_F}.
$$

### Common confusion (the “opposite” panels)

It is easy to misread the numbers:

- **~0.086** is **not** “far from the empirical JPT”. It is
  $\|\hat P^{(m)} - P_{\mathrm{rec}}\| / \|\hat P^{(m)}\|$ when the fit has
  converged: the residual to $\hat P^{(m)}$ equals the empirical–truth gap
  (sampling noise). That is a **good** fit to the data tensor.

- **~0.014** is **not** “close to the empirical JPT”. It is
  $\|P_{\mathrm{true}} - P_{\mathrm{rec}}\| / \|P_{\mathrm{true}}\|$: the
  rank-$K$ HMM reconstruction can sit **closer to truth than $\hat P^{(m)}$**
  because it denoises sampling noise.

So methods **do** fit the empirical JPT (bottom panel ≈ floor). They **can**
appear closer to $P_{\mathrm{true}}$ than $\hat P^{(m)}$ is (top panel below
floor) without violating “fit the data first”.

---

## 3. ALS bookkeeping vs logged HMM JPT

ALS uses weights $\lambda_{\mathrm{ALS}}$ from column norms. The logged tensor
uses $\pi=\mathrm{stationary}(T)$ and the HMM posterior factor for $A$. That
HMM JPT is what we compare to $P_{\mathrm{true}}$ and $\hat P^{(m)}$ in the
demo table and figure.

---

## 4. Related code

| Item | Location |
|------|----------|
| HMM JPT | `reconstruct_jpt_from_OTpi` in `hmm_lib/utils/hmm_jpt.py` |
| Normalised mismatch | `normalized_jpt_mismatch` |
| Figure | `plot_jpt_convergence_normalized` |
| Demo | `tests/demos/test_pipeline.py` |
