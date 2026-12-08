"""_stats.block_interval, the asset set's one block sampler, in the forms the recipes take it: a share, a difference of
two shares drawn together, the mean of one value per block (a paired change per chromosome), with and without strata.
Each interval is the percentile interval of the statistic recomputed on block_weights' draws; strata keep each
stratum's number of blocks in every draw; under BLOCK_FEWEST blocks there is none."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'recipes'))
import _stats as st  # noqa: E402

rng = np.random.default_rng(5)
values = rng.normal(0.2, 1.0, 12)
S = np.c_[values, np.ones(12)]
got = st.block_interval(S, lambda t: t[:, 0] / t[:, 1])
w = st.block_weights(12)
by_hand = np.quantile((w @ values) / w.sum(axis=1), [0.025, 0.975])
assert np.isclose(got['estimate'], values.mean()) and np.allclose([got['low'], got['high']], by_hand), got
assert (w.sum(axis=1) == 12).all() and got['n_blocks'] == 12 and got['n_finite'] == st.BLOCK_DRAWS

strata = ['a'] * 4 + ['b'] * 5 + ['c'] * 3
ws = st.block_weights(12, strata=strata)
assert (ws[:, :4].sum(1) == 4).all() and (ws[:, 4:9].sum(1) == 5).all() and (ws[:, 9:].sum(1) == 3).all()
inner = st.block_interval(S, lambda t: t[:, 0] / t[:, 1], strata=strata)
assert inner['strata'] == 3 and np.allclose([inner['low'], inner['high']],
                                            np.quantile((ws @ values) / 12, [0.025, 0.975])), inner

blocks = [f'chr{i % 6}' for i in range(60)]
a = rng.random(60) < 0.4
share = st.share_columns('s', blocks, a, ~a)
assert share['s'] == a.sum() / 60 and share['s_blocks'] == 6, share
assert share['s_block_low'] <= share['s'] <= share['s_block_high'], share
diff = st.difference_columns('d', blocks[:30], a[:30], blocks[30:], a[30:])
assert np.isclose(diff['d'], a[:30].mean() - a[30:].mean()) and diff['d_blocks'] == 6, diff
assert np.isnan(st.share_columns('s', ['chr1', 'chr2'], [1, 0], [0, 1])['s_block_low'])      # two blocks: no interval
print('ok')
