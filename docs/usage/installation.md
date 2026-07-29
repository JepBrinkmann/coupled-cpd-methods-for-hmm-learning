# Installation

**Create a venv, install requirements, optionally install the package
editable so `import hmm_lib` works from any cwd.**

## Requirements

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Core stack: `numpy`, `scipy`, `matplotlib`, `seaborn`, `hmmlearn`,
`tqdm`, `streamlit`, `jupyter` / `ipykernel`, `pyqt6`.

Optional: `pomegranate>=1.0` for Baum–Welch backends other than the
built-in multistream NumPy path / `hmmlearn`.

## Editable install

There is a minimal [`pyproject.toml`](../../pyproject.toml):

```bash
pip install -e .
```

That makes `import hmm_lib` work in any Jupyter kernel that uses this
venv. Scripts under `tests/` also bootstrap `sys.path` via
`tests/_bootstrap.py`. Notebooks locate that file by walking parents of
`cwd` before `from tests...` (so opening a notebook under
`tests/analysis/` does not raise `ModuleNotFoundError: tests`).

Without an editable install, run from the repo root or set `PYTHONPATH`
to the repo root.

## Check import

```bash
python -c "from hmm_lib import HMM; print(HMM.random(2, 5, 2))"
```

## Related docs

- [Quick start](quickstart.md)
- [API](api.md)
- [Experiments](experiments.md)
- Theory wiki: [docs/README](../README.md)
- Root [README](../../README.md)
