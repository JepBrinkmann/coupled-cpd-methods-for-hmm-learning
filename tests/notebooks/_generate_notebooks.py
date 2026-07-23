#!/usr/bin/env python3
"""Generate thesis explanation notebooks under tests/."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "tests" / "notebooks"
DEMOS = ROOT / "tests" / "demos"
SWEEPS = ROOT / "tests" / "sweeps"
ANALYSIS = ROOT / "tests" / "analysis"


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def code(source: str):
    return nbf.v4.new_code_cell(source.strip() + "\n")


SETUP = '''
from pathlib import Path
import runpy
for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
    _boot = _p / "tests" / "_bootstrap.py"
    if _boot.is_file():
        runpy.run_path(str(_boot))
        break
else:
    raise RuntimeError(
        "Thesis repo root not found (need hmm_lib/ and tests/). "
        "cd to the repo or: pip install -e ."
    )

from tests.notebooks.nb_util import bootstrap, OUTPUT_DEMOS, OUTPUT_SWEEPS, OUTPUT_ANALYSIS
bootstrap()

%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
'''


def _fix_md_math(text: str) -> str:
    """Cursor/VS Code Markdown: use $ / $$; \( \) is treated as escaped parens."""
    import re
    text = re.sub(
        r"\\\[(.*?)\\\]",
        lambda m: "\n$$\n" + m.group(1).strip() + "\n$$\n",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda m: "$" + m.group(1) + "$",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\\begin\{align\}(.*?)\\end\{align\}",
        lambda m: "$$\n\\begin{aligned}" + m.group(1) + "\\end{aligned}\n$$",
        text,
        flags=re.S,
    )
    text = text.replace("[[A,B,C]]", r"[\![A,B,C]\!]")
    text = text.replace("length-$m$", "length $m$")
    return text


def write(path: Path, cells, title: str):
    fixed = []
    for cell in cells:
        if cell.cell_type == "markdown":
            cell = nbf.v4.new_markdown_cell(_fix_md_math(cell.source))
        fixed.append(cell)
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        "thesis_title": title,
    }
    nb["cells"] = fixed
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        nbf.write(nb, f)
    print(f"wrote {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# 00 math
# ---------------------------------------------------------------------------
write(NB / "00_hmm_jpt_cpd_math.ipynb", [
    md(r"""
# HMM → JPT → CPD mathematics

This notebook introduces the generative model and the tensor view used by the
thesis solvers. Run cells top-to-bottom; plots appear inline.
"""),
    code(SETUP),
    md(r"""
## Multivariate discrete HMM

We have \(K\) hidden states and \(N\) observation channels. Transitions are
**column-stochastic**:

\[
T_{ij} = P(X_{t+1}=i \mid X_t=j),\qquad
\sum_{i=1}^{K} T_{ij}=1.
\]

Channel \(n\) has categorical emissions \(O^{(n)}\in\mathbb{R}^{D\times K}\):

\[
O^{(n)}_{d k}=P(Y_t^{(n)}=d\mid X_t=k).
\]

The process is stationary with \(\pi=T\pi\), \(\mathbf{1}^\top\pi=1\).
"""),
    code(r"""
from hmm_lib import HMM
from hmm_lib.utils.plot.figures import plot_hmm, plot_emission_overlap

rng = np.random.default_rng(0)
hmm = HMM.random(K=4, D=20, N=3, epsilon=0.15, emission_spread=2.0, rng=rng)
print(f"K={hmm.K}, D={hmm.D}, N={hmm.N}")
print(f"T column sums: {hmm.T.sum(axis=0)}")
print(f"π sum: {hmm.pi.sum():.6f}")

plot_hmm(hmm, title="Example random HMM", show=True)
plot_emission_overlap(hmm, channel=0, show=True)
"""),
    md(r"""
## Joint probability tensor (JPT)

For a single channel, consecutive triples \((Y_{t-1},Y_t,Y_{t+1})\) have joint

\[
P_{abc}
= P(Y_{t-1}=a,\,Y_t=b,\,Y_{t+1}=c).
\]

Under the HMM this admits a **weighted** rank-$K$ CPD. The weights
$\lambda\in\mathbb{R}^{K}_{+}$ (here $\lambda=\pi$, the stationary distribution)
**scale the $K$ rank-1 tensors relative to each other** — they are not optional:

$$
P
\approx [\![\lambda;\, A,B,C]\!]
= \sum_{k=1}^{K} \lambda_k\,
  A_{:k}\otimes B_{:k}\otimes C_{:k}.
$$

Equivalently, with $\lambda=\pi$,

$$
P[a,b,c]
= \sum_{k=1}^{K} \pi_k\, A[a,k]\, B[b,k]\, C[c,k].
$$

Structural maps (Form 2), used by `hmm_to_cpd_factors` /
`reconstruct_jpt_from_OTpi` in this library:

$$
\begin{aligned}
B &= O,\\
C &= O T,\\
A &= O\,\mathrm{diag}(\pi)\,T^\top\,\mathrm{diag}(T\pi)^{-1},\\
\lambda &= \pi.
\end{aligned}
$$

In the solvers, ALS usually fits factors $(A,B,C)$ together with a weight
vector $\lambda$ (then $\widehat{\pi}\leftarrow\lambda/\mathbf{1}^\top\lambda$).
Dropping $\lambda$ (or setting it to $\mathbf{1}$) destroys the correct mixture
over hidden states.

Empirically we estimate $P$ by counting overlapping triples in a length-$m$
sample. As $m\to\infty$, $\widehat{P}\to P$.
"""),
    code(r"""
from hmm_lib import sample_hmm, JPTBuilder
from hmm_lib.utils.jpt.hmm_jpt import reconstruct_jpt_from_OTpi, normalized_jpt_mismatch
from hmm_lib.utils.plot.figures import plot_jpt_unfold_comparison

data = sample_hmm(hmm, m=50_000, rng=rng)
jpts_emp = JPTBuilder.empirical_set(data, D=hmm.D).arrays()
jpts_true = [reconstruct_jpt_from_OTpi(O, hmm.T, hmm.pi) for O in hmm.O]
floor = normalized_jpt_mismatch(jpts_true, jpts_emp)
print(f"Normalized ||P_true - P_emp|| / ||P_true||  (all channels): {floor:.4f}")

plot_jpt_unfold_comparison(
    jpts_true[0], jpts_emp[0], mode=1,
    title="Channel 0 — true vs empirical JPT (mode-1 unfold)",
    show=True,
)
"""),
    md(r"""
## What the solvers optimize

| Family | Input | Shared \(T\)? |
|--------|-------|----------------|
| Uncoupled CPD | empirical JPTs | only after per-channel fit |
| Coupled / BCD CPD | empirical JPTs | soft or hard during fit |
| Baum–Welch multistream | raw sequences | hard (product-emission EM) |

CPD methods never see the raw path likelihood; they see third-order moments.
BW maximises \(P(Y_{1:m})\) under the product-emission model.
"""),
], "HMM / JPT / CPD math")


# ---------------------------------------------------------------------------
# demo pipeline
# ---------------------------------------------------------------------------
write(DEMOS / "demo_pipeline.ipynb", [
    md(r"""
# Demo pipeline (interactive)

Notebook twin of `test_pipeline.py`. Uses a **smaller** problem so it runs
quickly inline; bump `m` / `N` / `D` for paper-style figures.

For the full CLI demo (large \(m\), all plots saved to disk)::

```bash
python tests/demos/test_pipeline.py --save --m-baum-welch 50000
```
"""),
    code(SETUP + r"""
from hmm_lib import HMM, sample_hmm, JPTBuilder
from hmm_lib.solvers import (
    UncoupledCPD, CoupledCPD, Coupled_ALS_NNLS_CPD,
    PINV_BCD_CPD, Structured_BCD_CPD, BaumWelch,
)
from hmm_lib.utils.metrics import hmm_error
from hmm_lib.utils.matching.permutation import align_fit_result
from hmm_lib.utils.jpt.hmm_jpt import reconstruct_jpt_from_OTpi, normalized_jpt_mismatch
from hmm_lib.utils.plot.figures import (
    plot_hmm, plot_benchmark_summary, plot_convergence_multi,
)
"""),
    md(r"""
## 1. Generate HMM and data
"""),
    code(r"""
# Interactive defaults (edit freely)
K, D, N, m = 4, 20, 3, 80_000
epsilon, emission_spread, seed = 0.1, 2.0, 12

rng = np.random.default_rng(seed)
hmm = HMM.random(
    K=K, D=D, N=N, epsilon=epsilon,
    emission_spread=emission_spread, rng=rng,
)
data = sample_hmm(hmm, m=m, rng=rng)
jpts = JPTBuilder.empirical_set(data, D=D).arrays()
jpts_true = [reconstruct_jpt_from_OTpi(O, hmm.T, hmm.pi) for O in hmm.O]
print(f"JPT floor (true vs emp): {normalized_jpt_mismatch(jpts_true, jpts):.4f}")
plot_hmm(hmm, title="True HMM", show=True)
"""),
    md(r"""
## 2. Fit solvers

CPD methods take **JPTs**. Baum–Welch multistream takes **raw sequences**.
"""),
    code(r"""
def score(name, res):
    aligned = align_fit_result(res, hmm, method="brute")
    err = hmm_error(hmm, aligned)
    print(f"{name:<18}  T={err['T']:.4f}  O={err['O']:.4f}  total={err['total']:.4f}  "
          f"time={res.elapsed_s:.2f}s  iters={res.n_iter}")
    return aligned, err

results = {}
errors = {}
times = {}

fits = [
    ("Uncoupled", UncoupledCPD(K=K, max_iter=300, rng=np.random.default_rng(seed)).fit(jpts)),
    ("Coupled", CoupledCPD(K=K, max_iter=300, rng=np.random.default_rng(seed)).fit(jpts)),
    ("Coupled_ALS_NNLS", Coupled_ALS_NNLS_CPD(K=K, max_iter=300, rng=np.random.default_rng(seed)).fit(jpts)),
    ("PINV_BCD", PINV_BCD_CPD(K=K, max_iter=300, init="random", rng=np.random.default_rng(seed)).fit(jpts)),
    ("Structured_BCD", Structured_BCD_CPD(K=K, max_iter=300, init="random", rng=np.random.default_rng(seed)).fit(jpts)),
    ("BW_multistream", BaumWelch(K=K, mode="multistream", max_iter=80, rng=np.random.default_rng(seed)).fit(data, D=D)),
]
for name, res in fits:
    aligned, err = score(name, res)
    results[name] = aligned
    errors[name] = err
    times[name] = res.elapsed_s
"""),
    md(r"""
## 3. Benchmark summary (inline)
"""),
    code(r"""
plot_benchmark_summary(
    errors, times,
    title="Demo pipeline — solver comparison",
    footnote=(
        f"Interactive demo: emission_spread={emission_spread}, m={m:,}. "
        "Mild regimes make Uncoupled ≈ Coupled; try emission_spread=1.0."
    ),
    show=True,
)

hist = {
    name: res.T_delta_history
    for name, res in results.items()
    if getattr(res, "T_delta_history", None)
}
if hist:
    plot_convergence_multi(
        hist,
        ylabel=r"$\|T-T_{\mathrm{prev}}\|_F$",
        title="Transition update size vs iteration",
        show=True,
    )
"""),
], "Demo pipeline")


# ---------------------------------------------------------------------------
# coupling
# ---------------------------------------------------------------------------
write(NB / "01_coupling_soft_vs_hard.ipynb", [
    md(r"""
# Soft vs hard coupling

Compare **Uncoupled**, **Coupled** (soft α-blend), **Coupled_ALS_NNLS**, and
**Structured_BCD** (hard shared \(T\)) in a *mild* and a *hard* emission regime.
"""),
    code(SETUP + r"""
from hmm_lib import HMM, sample_hmm, JPTBuilder
from hmm_lib.solvers import UncoupledCPD, CoupledCPD, Coupled_ALS_NNLS_CPD, Structured_BCD_CPD
from hmm_lib.utils.metrics import hmm_error
from hmm_lib.utils.matching.permutation import align_fit_result
"""),
    code(r"""
def run_regime(emission_spread, *, K=4, D=25, N=4, m=60_000, seed=7, max_iter=250):
    rng = np.random.default_rng(seed)
    hmm = HMM.random(K=K, D=D, N=N, epsilon=0.1,
                     emission_spread=emission_spread, rng=rng)
    data = sample_hmm(hmm, m=m, rng=rng)
    jpts = JPTBuilder.empirical_set(data, D=D).arrays()
    solvers = {
        "Uncoupled": UncoupledCPD(K=K, max_iter=max_iter, rng=np.random.default_rng(seed)),
        "Coupled": CoupledCPD(K=K, max_iter=max_iter, rng=np.random.default_rng(seed)),
        "ALS+NNLS": Coupled_ALS_NNLS_CPD(K=K, max_iter=max_iter, rng=np.random.default_rng(seed)),
        "Structured": Structured_BCD_CPD(K=K, max_iter=max_iter, init="random",
                                         rng=np.random.default_rng(seed)),
    }
    rows = {}
    for name, sol in solvers.items():
        res = sol.fit(jpts)
        err = hmm_error(hmm, align_fit_result(res, hmm, method="brute"))
        rows[name] = err["total"]
        print(f"  spread={emission_spread:g}  {name:<12} total={err['total']:.4f}  t={res.elapsed_s:.2f}s")
    return rows

print("Mild (spread=2.0)")
mild = run_regime(2.0)
print("\nHarder (spread=1.0)")
hard = run_regime(1.0)
"""),
    code(r"""
fig, ax = plt.subplots(figsize=(8, 4))
names = list(mild.keys())
x = np.arange(len(names))
w = 0.35
ax.bar(x - w/2, [mild[n] for n in names], w, label="spread=2.0 (mild)", color="#2196F3")
ax.bar(x + w/2, [hard[n] for n in names], w, label="spread=1.0 (harder)", color="#F44336")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15)
ax.set_ylabel("Total HMM error  C(T)+C(O)")
ax.set_title("Coupling matters more when emissions overlap")
ax.legend()
ax.set_yscale("log")
plt.tight_layout()
plt.show()
"""),
    md(r"""
### Takeaway

With well-separated emissions and large \(m\), each channel’s JPT already
identifies \((T,O)\), so Uncoupled matches Coupled. When emissions overlap
(low `emission_spread`), sharing \(T\) across channels becomes valuable.
"""),
], "Soft vs hard coupling")


# ---------------------------------------------------------------------------
# BCD variants
# ---------------------------------------------------------------------------
write(NB / "02_bcd_variants.ipynb", [
    md(r"""
# Hard-BCD variants (cold start)

Compare Coupled baseline vs PINV / NNLS / Mirror / Structured BCD in a
moderately hard emission regime. Matches the spirit of
`tests/sweeps/sweep_hard_variants.py` with fewer trials for interactivity.
"""),
    code(SETUP + r"""
from tests.common.sweep_common import (
    make_problem, trial_hard_variant_errors, HARD_VARIANT_METHODS,
)
"""),
    code(r"""
spread = 1.1
K, D, N, m = 4, 25, 4, 80_000
n_trials = 3
seed0 = 0

totals = {name: [] for name in HARD_VARIANT_METHODS}
times = {name: [] for name in HARD_VARIANT_METHODS}

for t in range(n_trials):
    hmm, jpts, data = make_problem(
        K=K, D=D, N=N, m=m, epsilon=0.1,
        emission_spread=spread, seed=seed0 + t,
    )
    trials = trial_hard_variant_errors(
        hmm, jpts, seed=seed0 + t, max_iter=300, lambda_T=0.1,
        data=data, include_bw=False,
    )
    for tr in trials:
        totals[tr.method].append(tr.total_err)
        times[tr.method].append(tr.elapsed_s)
    print(f"trial {t+1}/{n_trials} done")

means = {m: float(np.mean(totals[m])) for m in HARD_VARIANT_METHODS}
print({k: round(v, 4) for k, v in means.items()})
"""),
    code(r"""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
names = list(HARD_VARIANT_METHODS)
ax1.bar(names, [means[n] for n in names], color=plt.cm.tab10(np.linspace(0, 1, len(names))))
ax1.set_yscale("log")
ax1.set_ylabel("Mean total error")
ax1.set_title(f"Hard variants @ spread={spread}")
ax1.tick_params(axis="x", labelrotation=25)

ax2.bar(names, [float(np.mean(times[n])) for n in names],
        color=plt.cm.tab10(np.linspace(0, 1, len(names))))
ax2.set_ylabel("Mean time (s)")
ax2.set_title("Wall time")
ax2.tick_params(axis="x", labelrotation=25)
plt.tight_layout()
plt.show()
"""),
], "BCD variants")


# ---------------------------------------------------------------------------
# emission spread sweep notebook
# ---------------------------------------------------------------------------
write(SWEEPS / "nb_emission_spread.ipynb", [
    md(r"""
# Sweep: emission spread

Prefer the overnight JSON log if present (`tests/output/sweeps/sweep_emission_spread.json`);
only run a mini sweep when that file is missing. Plots are always drawn from data
(not from a saved PNG), so plotting-code updates show up immediately.

Full multi-seed CLI::

```bash
python -m tests.sweeps.sweep_emission_spread --runs 20 --m 250000
python -m tests.sweeps.sweep_emission_spread --include-bw --runs 5 --m 50000
```
"""),
    code(SETUP + r"""
from tests.notebooks.nb_util import load_or_run_sweep, plot_loaded_or_run, OUTPUT_SWEEPS
from tests.common.sweep_common import run_sweep, configure_matplotlib
configure_matplotlib()
"""),
    code(r"""
FORCE_RERUN = False  # set True to ignore existing JSON and refit
JSON_PATH = OUTPUT_SWEEPS / "sweep_emission_spread.json"

def run_mini_spread():
    spread_values = [0.8, 1.0, 1.2, 1.5, 2.0, 2.5]
    base_config = dict(
        K=4, D=20, N=3, m=40_000,
        epsilon=0.1, emission_spread=spread_values[0],
        max_iter=200, tol=1e-12,
    )
    return run_sweep(
        sweep_name="spread",
        sweep_values=spread_values,
        n_trials=2,
        base_config=base_config,
        override_param="emission_spread",
        include_bw=False,  # set True to add BW_multistream (slow)
        results_path=str(JSON_PATH),
    )

values, summary, payload, source = load_or_run_sweep(
    JSON_PATH, run_mini_spread, force_rerun=FORCE_RERUN,
)
plot_loaded_or_run(
    values, summary, payload,
    xlabel="emission_spread (larger ⇒ more peaked emissions)",
    title="Total HMM error vs emission spread",
    log_y=True, show=True,
)
print(f"source={source}")
"""),
], "Sweep emission spread")


# ---------------------------------------------------------------------------
# samples sweep
# ---------------------------------------------------------------------------
write(SWEEPS / "nb_samples.ipynb", [
    md(r"""
# Sweep: sample size \(m\)

Prefer `tests/output/sweeps/sweep_samples.json` when available; otherwise run a
mini sweep. Always plot from loaded/run data (not from a PNG).

Full CLI::

```bash
python -m tests.sweeps.sweep_samples --m-min 1000 --m-max 1000000 --num-points 10 --runs 20
```
"""),
    code(SETUP + r"""
from tests.notebooks.nb_util import load_or_run_sweep, plot_loaded_or_run, OUTPUT_SWEEPS
from tests.common.sweep_common import run_sweep, configure_matplotlib
configure_matplotlib()
"""),
    code(r"""
FORCE_RERUN = False  # set True to ignore existing JSON and refit
JSON_PATH = OUTPUT_SWEEPS / "sweep_samples.json"

def run_mini_samples():
    m_values = [2_000, 5_000, 15_000, 40_000, 100_000]
    base_config = dict(
        K=4, D=20, N=3, m=m_values[0],
        epsilon=0.1, emission_spread=2.0,
        max_iter=200, tol=1e-12,
    )
    return run_sweep(
        sweep_name="m",
        sweep_values=m_values,
        n_trials=2,
        base_config=base_config,
        override_param="m",
        results_path=str(JSON_PATH),
    )

values, summary, payload, source = load_or_run_sweep(
    JSON_PATH, run_mini_samples, force_rerun=FORCE_RERUN,
)
plot_loaded_or_run(
    values, summary, payload,
    xlabel="Number of samples  m",
    title="Total HMM error vs m",
    log_x=True, log_y=True, show=True,
)
print(f"source={source}")
"""),
], "Sweep samples m")


# ---------------------------------------------------------------------------
# Baum-Welch
# ---------------------------------------------------------------------------
write(NB / "03_baum_welch_multistream.ipynb", [
    md(r"""
# Baum–Welch multistream vs CPD

Multistream BW is classical EM with **shared** \(T\) and **product** categorical
emissions

\[
P(y_t\mid x_t=k)=\prod_{n=1}^{N} O^{(n)}(y_t^{(n)}\mid k).
\]

It fits raw sequences (not JPTs). After EM we report \(\pi=\mathrm{stationary}(T)\).
"""),
    code(SETUP + r"""
from hmm_lib import HMM, sample_hmm, JPTBuilder
from hmm_lib.solvers import CoupledCPD, BaumWelch
from hmm_lib.utils.metrics import hmm_error
from hmm_lib.utils.matching.permutation import align_fit_result
from hmm_lib.core.hmm import _stationary
"""),
    code(r"""
K, D, N, m = 4, 20, 3, 60_000
rng = np.random.default_rng(3)
hmm = HMM.random(K=K, D=D, N=N, epsilon=0.1, emission_spread=2.0, rng=rng)
data = sample_hmm(hmm, m=m, rng=rng)
jpts = JPTBuilder.empirical_set(data, D=D).arrays()

r_c = CoupledCPD(K=K, max_iter=250, rng=np.random.default_rng(3)).fit(jpts)
r_bw = BaumWelch(K=K, mode="multistream", max_iter=80, rng=np.random.default_rng(3)).fit(data, D=D)

for name, res in [("Coupled", r_c), ("BW_multistream", r_bw)]:
    err = hmm_error(hmm, align_fit_result(res, hmm, method="brute"))
    print(f"{name:<16} total={err['total']:.4f}  T={err['T']:.4f}  O={err['O']:.4f}  "
          f"time={res.elapsed_s:.2f}s")

print("π BW (stationary T):", r_bw.pi)
print("‖π - stationary(T)‖:", np.linalg.norm(r_bw.pi - _stationary(r_bw.T)))
"""),
    code(r"""
fig, ax = plt.subplots(figsize=(6, 3.5))
labels = ["Coupled", "BW_multistream"]
totals = [
    hmm_error(hmm, align_fit_result(r_c, hmm, method="brute"))["total"],
    hmm_error(hmm, align_fit_result(r_bw, hmm, method="brute"))["total"],
]
times = [r_c.elapsed_s, r_bw.elapsed_s]
x = np.arange(2)
ax.bar(x - 0.2, totals, 0.4, label="total error")
ax2 = ax.twinx()
ax2.bar(x + 0.2, times, 0.4, color="0.6", label="time (s)")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Total error")
ax2.set_ylabel("Time (s)")
ax.set_title("Accuracy vs speed (one seed)")
ax.legend(loc="upper left")
ax2.legend(loc="upper right")
plt.tight_layout()
plt.show()
"""),
    md(r"""
### Fairness notes

- Same discrete categorical model as `CategoricalHMM` (PMFs, not PDFs).
- CPD sees empirical JPTs; BW sees the full sequence likelihood.
- In mild high-\(m\) regimes BW can edge out CPD on \(C(T),C(O)\); CPD wins on wall time.
"""),
], "Baum-Welch multistream")


# ---------------------------------------------------------------------------
# JPT analysis
# ---------------------------------------------------------------------------
write(ANALYSIS / "nb_jpt_vs_samples.ipynb", [
    md(r"""
# Empirical JPT error vs sample size

The CPD pipeline is limited by how well \(\widehat{P}\) approximates the true
JPT. This notebook sketches that floor. Full study::

```bash
python -m tests.analysis.jpt_vs_samples
```
"""),
    code(SETUP + r"""
from hmm_lib import HMM, sample_hmm, JPTBuilder
from hmm_lib.utils.jpt.hmm_jpt import reconstruct_jpt_from_OTpi, normalized_jpt_mismatch
"""),
    code(r"""
K, D, N = 4, 20, 3
rng = np.random.default_rng(1)
hmm = HMM.random(K=K, D=D, N=N, epsilon=0.1, emission_spread=2.0, rng=rng)
P_true = [reconstruct_jpt_from_OTpi(O, hmm.T, hmm.pi) for O in hmm.O]

m_grid = np.unique(np.geomspace(500, 100_000, 8).astype(int))
errs = []
for m in m_grid:
    data = sample_hmm(hmm, m=int(m), rng=np.random.default_rng(1 + m))
    P_emp = JPTBuilder.empirical_set(data, D=D).arrays()
    errs.append(normalized_jpt_mismatch(P_true, P_emp))
    print(f"m={m:>7d}  floor={errs[-1]:.4f}")

fig, ax = plt.subplots()
ax.loglog(m_grid, errs, "o-", lw=2)
ax.set_xlabel("m")
ax.set_ylabel(r"$\|\widehat{P}-P\|_F / \|P\|_F$")
ax.set_title("Empirical JPT floor vs samples")
plt.tight_layout()
plt.show()
"""),
], "JPT vs samples")


# ---------------------------------------------------------------------------
# Summary gallery — sweeps from JSON; demos/analysis PNG fallback
# ---------------------------------------------------------------------------
write(NB / "99_results_summary.ipynb", [
    md(r"""
# Results summary

**Sweeps** are plotted from JSON logs under `tests/output/sweeps/` (never from
stale PNGs). If a log is missing, that section notes how to produce it — this
notebook does not launch overnight sweeps.

**Demos / analysis** do not yet write JSON checkpoints, so those cells still
embed saved PNGs when present.

Produce missing sweep logs::

```bash
python -m tests.sweeps.sweep_noise --num-points 20 --runs 20 --m 250000
python -m tests.sweeps.sweep_emission_spread --runs 10
python -m tests.sweeps.sweep_samples --runs 10
# or replot only:  python -m tests.analysis.replot_sweep tests/output/sweeps/sweep_noise.json
```
"""),
    code(r"""
from tests.notebooks.nb_util import (
    bootstrap, plot_sweep_json, KNOWN_SWEEP_JSON, list_sweep_jsons,
    show_images, OUTPUT_DEMOS, OUTPUT_SWEEPS, OUTPUT_ANALYSIS, list_output_figures,
)
bootstrap()
from tests.common.sweep_common import configure_matplotlib
configure_matplotlib()
from IPython.display import Markdown, display
%matplotlib inline
"""),
    md("## Sweeps (from JSON)"),
    code(r"""
available = {p.name for p in list_sweep_jsons()}
display(Markdown(
    f"**{len(available)}** sweep JSON file(s) on disk: "
    + (", ".join(f"`{n}`" for n in sorted(available)) if available else "*none*")
))

for name in KNOWN_SWEEP_JSON:
    path = OUTPUT_SWEEPS / name
    if path.is_file():
        plot_sweep_json(path, show=True, table=False, save=False)
    else:
        mod = name.replace(".json", "").replace("sweep_", "tests.sweeps.sweep_")
        display(Markdown(
            f"*Missing data:* `{path.name}` — run "
            f"`python -m {mod}` (or wait for overnight), then re-run this cell.*"
        ))
"""),
    md("## Demo pipeline figures (PNG fallback)"),
    code(r"""
demo_figs = [
    OUTPUT_DEMOS / "01_true_hmm.png",
    OUTPUT_DEMOS / "02_emission_overlap.png",
    OUTPUT_DEMOS / "03_jpt_unfoldings.png",
    OUTPUT_DEMOS / "05_convergence.png",
    OUTPUT_DEMOS / "05b_convergence_jpt.png",
    OUTPUT_DEMOS / "06_benchmark_summary.png",
]
show_images(demo_figs)
"""),
    md("## Analysis figures (PNG fallback)"),
    code(r"""
analysis_figs = [
    OUTPUT_ANALYSIS / "jpt_vs_samples.png",
    OUTPUT_ANALYSIS / "benchmark_100_diff_seed.png",
    OUTPUT_ANALYSIS / "benchmark_1000_diff_seed.png",
]
show_images(analysis_figs)
"""),
    md("## Everything currently on disk"),
    code(r"""
from tests.notebooks.nb_util import REPO_ROOT

all_json = list_sweep_jsons()
all_figs = list_output_figures("demos", "sweeps", "analysis")
display(Markdown(
    f"**{len(all_json)}** sweep JSON + **{len(all_figs)}** figure files under `tests/output/`."
))
for p in all_json:
    display(Markdown(f"- `{p.relative_to(REPO_ROOT)}` *(json)*"))
for p in all_figs:
    display(Markdown(f"- `{p.relative_to(REPO_ROOT)}`"))
"""),
], "Results summary")

# ---------------------------------------------------------------------------
# notebooks README
# ---------------------------------------------------------------------------
(NB / "README.md").write_text("""# Thesis notebooks

Jupyter notebooks with LaTeX math and **inline** plots. Prefer these for
explanations; use the CLI scripts under `tests/sweeps` / `tests/demos` for
large multi-seed paper figures.

## Layout

| Notebook | Location | Role |
|----------|----------|------|
| `00_hmm_jpt_cpd_math.ipynb` | `tests/notebooks/` | Model + JPT/CPD math |
| `01_coupling_soft_vs_hard.ipynb` | `tests/notebooks/` | Uncoupled vs coupled regimes |
| `02_bcd_variants.ipynb` | `tests/notebooks/` | PINV / NNLS / Mirror / Structured |
| `03_baum_welch_multistream.ipynb` | `tests/notebooks/` | BW vs CPD |
| `demo_pipeline.ipynb` | `tests/demos/` | Interactive end-to-end demo |
| `nb_emission_spread.ipynb` | `tests/sweeps/` | Spread sweep (JSON if present, else mini run) |
| `nb_samples.ipynb` | `tests/sweeps/` | Samples sweep (JSON if present, else mini run) |
| `nb_jpt_vs_samples.ipynb` | `tests/analysis/` | Empirical JPT floor |
| `99_results_summary.ipynb` | `tests/notebooks/` | Plot sweeps from JSON; PNG fallback for demos |

## Data-first plotting

Sweep notebooks and `99_results_summary.ipynb` load `tests/output/sweeps/sweep_*.json`
when available and **plot from that data** (not from saved PNGs). Set
`FORCE_RERUN = True` in a sweep notebook to ignore the log and refit. If the
JSON is missing, mini notebooks run a small sweep and checkpoint it.

## Run

From the repository root (so imports resolve)::

```bash
jupyter notebook tests/notebooks/
# or
jupyter lab tests/notebooks/00_hmm_jpt_cpd_math.ipynb
```

Kernel: the project `.venv` (`ipykernel` installed). First cell of each
runnable notebook calls `bootstrap()` to put the repo on `sys.path`.

## Regenerating notebooks

```bash
python tests/notebooks/_generate_notebooks.py
```
""".lstrip())

print("done")
