"""STDecode returns a standard FitResult."""

from __future__ import annotations

import os
import runpy

import numpy as np

runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "_bootstrap.py"))

from hmm_lib import HMM, STDecode, sample_hmm
from hmm_lib.utils.metrics import FitResult


def test_st_decode_fitresult_fields():
    rng = np.random.default_rng(0)
    K, D, N, m = 3, 6, 3, 8_000
    hmm = HMM.random(K=K, D=D, N=N, epsilon=0.2, emission_spread=2.5, rng=rng)
    data = sample_hmm(hmm, m=m, rng=rng)

    solver = STDecode(
        K=K, max_iter=40, n_inits=2, max_entries=D**N + 1, rng=rng,
    )
    res = solver.fit(data, D=D)
    assert isinstance(res, FitResult)
    assert res.T.shape == (K, K)
    assert len(res.O) == N and res.O[0].shape == (D, K)
    assert res.pi.shape == (K,)
    assert res.n_iter >= 1
    assert res.elapsed_s >= 0.0
    assert solver.rec_error_ is not None
    assert solver.n_tied_ is not None
    assert solver.M_ is not None and solver.M_.shape == (D,) * N
    assert np.allclose(res.T.sum(axis=0), 1.0, atol=1e-6)
    assert np.allclose(res.pi.sum(), 1.0, atol=1e-6)


if __name__ == "__main__":
    test_st_decode_fitresult_fields()
    print("ok")
