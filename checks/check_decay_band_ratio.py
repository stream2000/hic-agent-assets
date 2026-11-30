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

# slope_by_range holds the call's first range (fit range_1, the main reading slope_1) and the fixed decades and
# half-decades with 3 log bins or more; a fixed row is the slope a call with that range as its first one reads. A map
# of 400 kb with a power-law decay (the toy map is too short for log bins)
import cooler
n, rng = 400, np.random.default_rng(3)
long_bins = cooler.binnify(pd.Series({'chr1': n * BIN, 'chr2': n * BIN}), BIN).assign(weight=1.0)
pix = pd.DataFrame([(i, j, int(rng.poisson(2e4 * (1 + j - i) ** -1.1)) + 1) for c in range(2)
                    for i in range(c * n, (c + 1) * n) for j in range(i, (c + 1) * n)],
                   columns=['bin1_id', 'bin2_id', 'count'])
cooler.create_cooler(str(root / 'long.cool'), long_bins, pix)
long_uri = str(root / 'long.cool')
p = dict(p, slope_ranges=[[20000, 200000]], near_band=[20000, 60000], far_band=[100000, 200000])
result = job(root / 'long', 'decay_slope.py', {'map': long_uri}, p)
summary = pd.read_csv(result['tables']['summary'], sep='\t').iloc[0]
fits = pd.read_csv(result['tables']['slope_by_range'], sep='\t').set_index('fit')
assert fits.index[0] == 'range_1' and fits.loc['range_1', 'slope'] == summary.slope_1, fits
assert (fits.n_points >= 3).all() and {'10kb-100kb', '100kb-300kb'} <= set(fits.index), fits
assert '1Mb-10Mb' not in fits.index, fits                        # beyond the chromosomes: no log bins, no row
alone = job(root / 'decade', 'decay_slope.py', {'map': long_uri}, dict(p, slope_ranges=[[10000, 100000]]))
alone_summary = pd.read_csv(alone['tables']['summary'], sep='\t').iloc[0]
assert fits.loc['10kb-100kb', 'slope'] == alone_summary.slope_1, (fits, alone_summary)
alone_fits = pd.read_csv(alone['tables']['slope_by_range'], sep='\t')
assert list(alone_fits.fit).count('10kb-100kb') == 0 and alone_fits.fit.iloc[0] == 'range_1', alone_fits
print('decay_slope far/near ratio and slope by range ok')
