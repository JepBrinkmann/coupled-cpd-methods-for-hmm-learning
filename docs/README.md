# Documentation wiki

Mathematical and algorithmic background for **hmm_lib**: learning
multichannel Hidden Markov Models from joint probability tensors (JPTs)
via Canonical Polyadic Decomposition (CPD), with Baum–Welch as a
likelihood baseline.

**Audience.** Scientists and engineers who want the math story behind the
code, or who need to use the library without reading every source file.

**How to read.** Start with the [story below](#the-story-in-one-page), then
open the theory pages in order. Solver pages assume that background.
Usage pages are practical entry points.

**Citations.** [references.md](references.md).

---

## The story in one page

1. **Model.** A multichannel discrete HMM has one shared hidden Markov
   chain $(T,\pi)$ and per-channel categorical emissions $O^{(n)}$.
   See [HMM](theory/hmm.md).

2. **Moment.** Three consecutive observations on channel $n$ have joint
   law $^{\infty}\underline{\mathbf{P}}^{(n)}\in\mathbb{R}^{D\times D\times D}$
   (a **JPT**). Empirically, count overlapping triples from a length-$m$
   sequence to get $^{(m)}\underline{\mathbf{P}}^{(n)}$. Solvers rebuild
   $\widehat{\underline{\mathbf{P}}}^{(n)}$ from fitted parameters. Bare
   $\underline{\mathbf{P}}$ means empirical. See [JPT](theory/jpt.md) and
   [notation](theory/notation.md#joint-probability-tensors).

3. **Structure.** Under the HMM, $P$ admits an exact **weighted rank-$K$
   CPD** whose factors are functions of $(O,T,\pi)$ (Form 2), with
   weights $\lambda=\pi$. See [CPD](theory/cpd.md).

4. **Learning.** CPD-family solvers fit empirical JPTs (with soft or hard
   sharing of $T$ across channels). Baum–Welch instead maximises sequence
   likelihood. See [solvers overview](solvers/overview.md).

5. **Difficulty.** Emission means and signal variance set geometry
   $\kappa=\sigma/\Delta\mu$; Frobenius column overlap $\phi(O)$ scores
   how confusable the states are. See
   [emission geometry](theory/emission_difficulty.md).

6. **Evaluation.** After aligning state labels, report relative Frobenius
   errors $C(T)$, $C(O)$, $`C_{\mathrm{total}}`$. See
   [norms](math/norms.md) and
   [permutation matching](permutation_matching.md).

---

## Theory

| Page | Contents |
|------|----------|
| [Notation](theory/notation.md) | Symbols and conventions |
| [HMM](theory/hmm.md) | Multivariate discrete HMM |
| [Emission geometry](theory/emission_difficulty.md) | Means, $\sigma$, $\kappa$, noise, $\phi$ |
| [JPT](theory/jpt.md) | Joint tensors, sampling floor, manifold denoising |
| [CPD](theory/cpd.md) | Weighted CPD, Form 2, ALS bookkeeping |

## Math utilities

| Page | Contents |
|------|----------|
| [Norms & errors](math/norms.md) | Frobenius norms, paper metrics, floors |
| [Projections](math/projections.md) | Simplex / column-stochastic maps |
| [Tensor ops](math/tensor_ops.md) | Unfolding, Khatri–Rao, ALS |

## Solvers

| Page | Contents |
|------|----------|
| [Overview](solvers/overview.md) | Taxonomy and when to use which method |
| [Combo taxonomy](solvers/combo_taxonomy.md) | Fit × coupling (1–5 / a–f), layout, staged experiments |
| [UncoupledCPD](solvers/uncoupled.md) | Independent CP-ALS per channel |
| [CoupledCPD](solvers/coupled.md) | Soft $\alpha$-blend (paper method) |
| [Coupled ALS+NNLS](solvers/coupled_als_nnls.md) | Soft factors, joint NNLS $T$ |
| [Hard BCD](solvers/hard_bcd.md) | PINV / NNLS / Mirror |
| [Structured BCD](solvers/structured.md) | $A=BG$, $C=BH$ |
| [Baum–Welch](solvers/baum_welch.md) | Classical EM baseline |

## Usage

| Page | Contents |
|------|----------|
| [Installation](usage/installation.md) | Environment setup |
| [Quick start](usage/quickstart.md) | Minimal end-to-end example |
| [API map](usage/api.md) | Module guide |
| [Experiments](usage/experiments.md) | Demos, sweeps, notebooks |

## Other

| Page | Contents |
|------|----------|
| [Permutation matching](permutation_matching.md) | Aligning state labels via $T$ |
| [References](references.md) | Bibliography |

Paper PDF:
[`A Novel Hidden Markov Model Learning Method Using Coupled Canonical Polyadic Decomposition.pdf`](A%20Novel%20Hidden%20Markov%20Model%20Learning%20Method%20Using%20Coupled%20Canonical%20Polyadic%20Decomposition.pdf).

Interactive tutorials (pipeline `00`–`03` + `experiments/`):
[`notebooks/`](../notebooks/README.md).
