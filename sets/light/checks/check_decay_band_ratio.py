"""decay_slope's far/near ratio equals balanced contacts per pixel over the two bands' diagonals, computed directly."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import BIN, N, job, parameters, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool', ('chr1', 'chr2'), weight=0.5)
near, far = [2 * BIN, 6 * BIN], [10 * BIN, 20 * BIN]
p = parameters('decay_slope', resolution=BIN, chroms='all', near_band=near, far_band=far,
               slope_ranges=[[2 * BIN, 20 * BIN]])
result = job(root / 'job', 'decay_slope.py', {'map': clr.uri}, p)
ratios = pd.read_csv(result['tables']['ratios'], sep='\t').set_index('region')
summary = pd.read_csv(result['tables']['summary'], sep='\t').iloc[0]


def band(chroms, lo, hi):
    contacts = pixels = 0.0
    for chrom in chroms:
        m = clr.matrix(balance=True).fetch(chrom)
        for d in range(lo // BIN, -(-hi // BIN)):
            if lo <= d * BIN < hi:
                contacts += np.diagonal(m, d).sum()
                pixels += N - d
    return contacts / pixels


for region, chroms in (('combined', ['chr1', 'chr2']), ('chr1', ['chr1'])):
    want = band(chroms, *far) / band(chroms, *near)
    assert np.isclose(ratios.loc[region, 'far_near_ratio'], want, rtol=1e-12), (region, ratios.loc[region], want)
assert np.isclose(summary.far_near_ratio, ratios.loc['combined', 'far_near_ratio'])
assert summary.near_band == f'{near[0]}-{near[1]}' and summary.far_band == f'{far[0]}-{far[1]}'
try:
    job(root / 'bad', 'decay_slope.py', {'map': clr.uri}, dict(p, far_band=[5 * BIN, 20 * BIN]))
except ValueError as error:
    assert 'far_band' in str(error)
else:
    raise AssertionError('overlapping bands must stop the job')
