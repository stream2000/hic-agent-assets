"""Fractional maps give comparable full-depth SCC and explicitly skip thinning."""
import sys
from pathlib import Path

import numpy as np
from _fixture import BIN, job, parameters, result_table, toy

root = Path(sys.argv[1])
a = toy(root / 'a.cool', scale=.25)
b = toy(root / 'b.cool', scale=.50)
params = parameters('replicate_scc', resolution=BIN, chroms='all', h=0, max_dist=6 * BIN)
result = job(root / 'scc', 'replicate_scc.py',
             {'maps': [{'label': 'a', 'path': a.uri}, {'label': 'b', 'path': b.uri}]}, params)
scc = result_table(result, 'scc')
assert set(scc.branch) == {'main'} and set(scc.chrom) == {'chr1', 'ALL'}
np.testing.assert_allclose(scc.scc, 1.)
assert result['facts']['equal_depth_skipped_fractional'] == ['a', 'b']
