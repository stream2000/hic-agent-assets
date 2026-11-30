"""A P(s) maximum has the same prominence and noise whatever the search range around it."""
import sys

import numpy as np
import pandas as pd

import _fixture  # noqa: F401  (puts the recipes on the path)
import _decay as D

x = 1e5 * 1.12 ** np.arange(60)
rng = np.random.default_rng(3)
log_ps = -1.0 * np.log10(x) + 0.3 * np.exp(-0.5 * ((np.log10(x) - 6.9) / 0.1) ** 2) + rng.normal(0, 0.004, len(x))
curve = pd.DataFrame({'distance_bp': x, 'ps': 10 ** log_ps, 'step_share': 0.0})
rows = []
for lo, hi in ((1e6, 4e7), (2e6, 2.5e7), (4e6, 1.3e7), (x[0], x[-1])):
    maxima, n = D.ps_maxima(curve, lo, hi)
    near = maxima.loc[(maxima.observed_bp > 6e6) & (maxima.observed_bp < 1.1e7)].sort_values('prominence').iloc[-1]
    rows.append((near.prominence, near.noise))
    assert n == int(curve.distance_bp.between(lo, hi).sum())
assert all(np.isclose(r, rows[0]).all() for r in rows), rows
