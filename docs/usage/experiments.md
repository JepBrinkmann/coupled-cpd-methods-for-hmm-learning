# Experiments

**Demos and sweeps** live under `tests/`. **Interactive curriculum** lives
under [`notebooks/`](../../notebooks/README.md) (pipeline `00`–`03` +
`experiments/`).

Full command list: [`tests/README.md`](../../tests/README.md).

---

## Demo pipeline

```bash
python tests/demos/test_pipeline.py --save
```

Panel: `Uncoupled`, `1a`, `1b`, `2c`, `3c`, `4b` (+ BW). Notebook twin:
`tests/demos/demo_pipeline.ipynb`.  
Fit-vs-truth PNGs: [`notebooks/gallery/fit_vs_truth/`](../../notebooks/gallery/fit_vs_truth/README.md).

Taxonomy: [`docs/solvers/combo_taxonomy.md`](../solvers/combo_taxonomy.md).

---

## Parameter sweeps

```bash
python -m tests.sweeps.sweep_noise
python -m tests.sweeps.sweep_emission_spread
python -m tests.sweeps.sweep_samples
python -m tests.sweeps.sweep_states
python -m tests.sweeps.sweep_epsilon
# …
```

Each overnight axis should have (or get) an experiment notebook — see
[`notebooks/TODO.md`](../../notebooks/TODO.md) and
[`notebooks/experiments/`](../../notebooks/experiments/README.md).

---

## Notebooks

| Location | Role |
|----------|------|
| `notebooks/00`–`03` | Main pipeline (math → generation → data/JPT → solvers) |
| `notebooks/experiments/` | Side questions (noise, $m$, spread, $K$, $\varepsilon$, …) |
| `notebooks/gallery/fit_vs_truth/` | Single-run comparison PNG index |

Theory wiki: [docs/README](../README.md).
