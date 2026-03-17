from __future__ import annotations

import numpy as np

from sp500_rl.projection import project_weights


def test_projection_constraints_hold() -> None:
    rng = np.random.default_rng(7)
    raw = rng.uniform(-0.2, 0.2, size=450)
    sectors = np.array([f"S{i % 11}" for i in range(450)], dtype=object)
    out = project_weights(
        raw_weights=raw,
        sectors=sectors,
        name_cap=0.05,
        sector_cap=0.75,
        budget_cap=1.0,
        max_iters=50,
        tol=1e-10,
    )

    w = out.weights
    assert np.all(w >= -1e-12)
    assert float(w.sum()) <= 1.0 + 1e-8
    assert float(w.max()) <= 0.05 + 1e-8
    for s in np.unique(sectors):
        sec_sum = float(w[sectors == s].sum())
        assert sec_sum <= 0.75 + 1e-8
