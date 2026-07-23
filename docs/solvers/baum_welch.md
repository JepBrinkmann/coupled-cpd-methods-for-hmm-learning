# BaumWelch

Code: [`hmm_lib/solvers/baum_welch.py`](../../hmm_lib/solvers/baum_welch.py).

Classical **expectation–maximization** for discrete HMMs. Not a tensor /
CPD method: it maximizes (a lower bound on) the **sequence likelihood**
under categorical emissions. Multistream / multi-observation-space EM:
([Baggenstoss, 2001](../references.md#ref-baggenstoss2001)); comparison
context in ([Brinkmann et al., 2025](../references.md#ref-brinkmann2025)).

## Model (multistream — default)

Shared chain $X_{1:m}$, product emissions across channels:

$$
P(Y_t^{(1)},\ldots,Y_t^{(N)}\mid X_t=k)
=
\prod_{n=1}^{N}
O^{(n)}\bigl(Y_t^{(n)}\mid k\bigr).
$$

Parameters $(T,\{O^{(n)}\},\pi)$ with the same column-stochastic
conventions as elsewhere. After fitting, $\pi$ is set to the
**stationary** distribution of $T$ so evaluation matches stationary
JPT / CPD metrics.

## Objective

Maximize the observed-data likelihood

$$
\max_{T,\{O^{(n)}\},\pi}
P\bigl(Y_{1:m}^{(1)},\ldots,Y_{1:m}^{(N)}\bigr)
$$

via EM (Baum–Welch): E-step forward–backward posteriors; M-step
closed-form updates of transitions and emissions from expected counts.

This is **not** equivalent to minimizing
$\sum_n\|\hat P^{(n)}-P_{\mathrm{rec}}^{(n)}\|_F$. In mild, high-$m$
regimes BW often matches or slightly beats CPD accuracy; it is typically
much slower.

## Modes

| Mode | Coupling | Notes |
|------|----------|-------|
| `multistream` (default) | hard shared $T$, product emissions, one FB | Fair classical counterpart to coupled CPD. Pure NumPy. |
| `independent` | per-channel univariate EM, then align/average $T$ | Analogous spirit to UncoupledCPD. |
| `joint` | compound alphabet of size $D^N$ | Exact joint emission table; expensive. |

For `independent` / `joint` only, backend `hmmlearn` (default) or
`pomegranate` (`pip install 'pomegranate>=1.0'`). Multistream ignores
backend.

## API

```python
from hmm_lib.solvers import BaumWelch

bw = BaumWelch(K=4, mode="multistream", max_iter=100)
result = bw.fit(data, D=hmm.D)   # raw sequences, NOT JPTs
```

| Parameter | Role |
|-----------|------|
| `mode` | `multistream` / `independent` / `joint` |
| `backend` | `hmmlearn` / `pomegranate` (non-multistream) |
| `max_iter` | EM iterations |
| `tol` | convergence tolerance |

## CPD vs BW (summary)

| | CPD family | Baum–Welch |
|--|------------|------------|
| Input | empirical JPTs | full sequences |
| Loss | tensor / structured reconstruction | sequence likelihood |
| Shared $T$ | soft → hard depending on solver | hard in multistream |
| Speed | usually faster at large $m$ | slower FB passes |

Prefer `multistream` over `independent` for fair multivariate
comparisons against coupled / BCD methods.

See notebook `03_baum_welch_multistream.ipynb`.
