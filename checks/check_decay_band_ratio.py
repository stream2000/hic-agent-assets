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
assert (fits.n_points >= 3).all() and '10kb-100kb' in fits.index, fits
# chromosomes of 400 kb: the tail starts at 200 kb (half the N50), so no fixed range reaching past it has a row
assert not {'100kb-300kb', '1Mb-10Mb'} & set(fits.index), fits
alone = job(root / 'decade', 'decay_slope.py', {'map': long_uri}, dict(p, slope_ranges=[[10000, 100000]]))
alone_summary = pd.read_csv(alone['tables']['summary'], sep='\t').iloc[0]
assert fits.loc['10kb-100kb', 'slope'] == alone_summary.slope_1, (fits, alone_summary)
alone_fits = pd.read_csv(alone['tables']['slope_by_range'], sep='\t')
assert list(alone_fits.fit).count('10kb-100kb') == 0 and alone_fits.fit.iloc[0] == 'range_1', alone_fits

# auto: the library ranges and bands cut at the tail start, half the N50 of the chosen chromosomes; a range or band
# starting past it is none. On mammalian chromosome lengths auto is the library ranges unchanged
import importlib
slope = importlib.import_module('decay_slope')
assert slope.tail_start([400e3, 400e3]) == 200e3 and slope.tail_start([9.8e6, 4.5e6, 5.3e6, 6.0e6, 6.4e6, 4.2e6, 4.3e6]) == 3.0e6
human = slope.tail_start([248.9e6, 242.2e6, 198.3e6, 190.2e6, 181.5e6, 171.1e6, 159.3e6, 145.1e6, 138.4e6, 133.8e6])
assert [slope.cut(r, human) for r in slope.LIBRARY_RANGES] == slope.LIBRARY_RANGES
assert slope.cut(slope.LIBRARY_FAR, human) == slope.LIBRARY_FAR and slope.cut(slope.LIBRARY_FAR, 1.5e6) is None
auto = job(root / 'auto', 'decay_slope.py', {'map': long_uri},
           parameters('decay_slope', resolution=BIN, chroms='all'))
summary = pd.read_csv(auto['tables']['summary'], sep='\t').iloc[0]
assert summary.range_1 == '100000-200000' and np.isfinite(summary.slope_1), summary
assert summary.range_2 == 'none' and np.isnan(summary.slope_2) and summary.n_points_2 == 0, summary
assert summary.near_band == 'none' and summary.far_band == 'none' and np.isnan(summary.far_near_ratio), summary
given = job(root / 'given', 'decay_slope.py', {'map': long_uri}, dict(p, slope_ranges=[[100000, 200000]]))
assert pd.read_csv(given['tables']['summary'], sep='\t').iloc[0].slope_1 == summary.slope_1
# slope_long: the combined slope from 10 Mb to the tail start in every call; none with its reason when the tail starts
# at or before 10 Mb (these 400 kb chromosomes), and on a curve that reaches past it the same line as range_slopes
assert np.isnan(summary.slope_long) and summary.range_long == 'none', summary
assert 'not past 10000000' in summary.long_why_empty, summary
import _decay as D
n_mb = 120
dist = np.arange(n_mb)
power = pd.DataFrame({'region1': 'chr1', 'region2': 'chr1', 'dist': dist, 'n_valid': (n_mb - dist).astype(float),
                      'balanced.sum': (n_mb - dist) * np.maximum(dist, 1.0) ** -1.5})
value, span, n_long, why = slope.long_slope(power, 1_000_000, 60e6, 10, 2)
want = D.range_slopes(power, 1_000_000, [(1e7, 60e6)], 10, 2)[0].set_index('region').loc['combined']
assert span == (1e7, 60e6) and why == '' and n_long == want.n_points >= 3, (span, why, n_long, want)
assert value == want.slope and abs(value + 1.5) < 0.05, (value, want)
short = slope.long_slope(power, 1_000_000, 9e6, 10, 2)
assert np.isnan(short[0]) and short[1] is None and 'not past' in short[3], short
assert [f for f in slope.FIT_RANGES if f[1] >= 1e7] == [('10Mb-100Mb', 1e7, 1e8), ('10Mb-30Mb', 1e7, 3e7),
                                                         ('30Mb-100Mb', 3e7, 1e8)]
facts = auto['facts']
assert facts['tail_start_bp'] == 200e3 and facts['choices']['slope_ranges']['chosen'].startswith('100000-200000, none')
assert facts['choices']['far_band']['chosen'].startswith('none') and any('no far band' in n for n in auto['notes'])
print('decay_slope far/near ratio, slope by range and auto ranges ok')
