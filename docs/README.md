# Documentation

Mathematical background and library guide for **hmm_lib**: multivariate
Hidden Markov Model (HMM) learning from joint probability tensors (JPTs)
via Canonical Polyadic Decomposition (CPD), plus a Baum–Welch baseline.

Start with [theory](theory/notation.md) for the math, or
[usage](usage/quickstart.md) to run code.

**Math rendering.** Equations use GitHub-flavored `$…$` / `$$…$$` LaTeX
([docs](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions)).
They render on GitHub; Cursor’s Markdown preview may show raw TeX.

**Citations.** Full bibliography: [references.md](references.md)
(paper list from
[Brinkmann et al., 2025](references.md#ref-brinkmann2025)).

---

## Theory

| Page | Contents |
|------|----------|
| [Notation](theory/notation.md) | Symbols, shapes, conventions |
| [HMM](theory/hmm.md) | Multivariate discrete HMM |
| [JPT](theory/jpt.md) | Joint tensors, $\lambda=\pi$, sampling floor |
| [CPD](theory/cpd.md) | Rank-$K$ CPD, Form-2 $A$ via Bayes |

## Math utilities

| Page | Contents |
|------|----------|
| [Norms & errors](math/norms.md) | Frobenius norm, paper metrics, floor |
| [Projections](math/projections.md) | Simplex / column-stochastic |
| [Tensor ops](math/tensor_ops.md) | Unfolding, Khatri–Rao, ALS |

## Solvers

| Page | Contents |
|------|----------|
| [Overview](solvers/overview.md) | Taxonomy and comparison |
| [UncoupledCPD](solvers/uncoupled.md) | Independent CP-ALS |
| [CoupledCPD](solvers/coupled.md) | Soft $\alpha$-blend (paper method) |
| [Coupled ALS+NNLS](solvers/coupled_als_nnls.md) | Soft factors, joint NNLS $T$ |
| [Hard BCD](solvers/hard_bcd.md) | PINV / NNLS / Mirror |
| [Structured BCD](solvers/structured.md) | $A=BG$, $C=BH$ |
| [Baum–Welch](solvers/baum_welch.md) | Classical EM |

## Usage & API

| Page | Contents |
|------|----------|
| [Installation](usage/installation.md) | Environment |
| [Quick start](usage/quickstart.md) | End-to-end example |
| [API reference](usage/api.md) | Core, solvers, utils |
| [Experiments](usage/experiments.md) | Demos, sweeps, notebooks |

## Other notes

| Note | Contents |
|------|----------|
| [Permutation matching](permutation_matching.md) | Cross-channel $T$ alignment |
| [References](references.md) | Bibliography (paper + extras) |

Paper PDF:
[`A Novel Hidden Markov Model Learning Method Using Coupled Canonical Polyadic Decomposition.pdf`](A%20Novel%20Hidden%20Markov%20Model%20Learning%20Method%20Using%20Coupled%20Canonical%20Polyadic%20Decomposition.pdf).

Interactive notebooks: [`tests/notebooks/`](../tests/notebooks/README.md).
