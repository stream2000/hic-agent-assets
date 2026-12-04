"""The contact-decay measures, each value computed directly:
- decay_slope: the far/near ratio is balanced contacts per pixel over the two bands' diagonals (overlapping bands
  refused); slope_by_range holds the call's first range (the main reading) and the fixed decades with 3 log bins or
  more, a fixed row being the slope of a call with that range first; auto ranges and bands are the library's, cut at
  the tail start (half the N50 of the chosen chromosomes; unchanged on mammalian lengths); slope_long, from 10 Mb to the
  tail start, is the range_slopes line there and empty with a reason when the tail starts before 10 Mb;
- decay_ratio: the distance quantiles are the cumulative contact-distance curve of the raw cis contacts between
  different bins, the balanced share the balanced contacts in the band over the balanced cis total, per chromosome too;
- decay_curve: the slope maximum below 1 Mb that stands highest above the noise, whatever a more prominent maximum past
  1 Mb, with a reason when there is none; P(s) maxima stop at the tail start (only maxima past it: empty with a reason;
  no maximum: a value not found, no reason; peak_range set: nothing cut); a maximum's prominence and noise do not
  depend on the search range around it."""
import importlib
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import BIN, N, job, parameters, toy
import _decay as D

root = Path(sys.argv[1])
slope = importlib.import_module('decay_slope')
curve = importlib.import_module('decay_curve')
clr = toy(root / 'map.cool', ('chr1', 'chr2'), weight=0.5)

# ---- decay_slope: far/near ratio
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

# ---- decay_slope: slope by range, on a 400 kb map with a power-law decay (the toy map is too short for log bins)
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

# ---- decay_slope: auto ranges and bands cut at the tail start
assert slope.tail_start([400e3, 400e3]) == 200e3 and slope.tail_start([9.8e6, 4.5e6, 5.3e6, 6.0e6, 6.4e6, 4.2e6, 4.3e6]) == 3.0e6
human = slope.tail_start([248.9e6, 242.2e6, 198.3e6, 190.2e6, 181.5e6, 171.1e6, 159.3e6, 145.1e6, 138.4e6, 133.8e6])
assert [slope.cut(r, human) for r in slope.LIBRARY_RANGES] == slope.LIBRARY_RANGES
assert slope.cut(slope.LIBRARY_FAR, human) == slope.LIBRARY_FAR and slope.cut(slope.LIBRARY_FAR, 1.5e6) is None
auto = job(root / 'auto', 'decay_slope.py', {'map': long_uri}, parameters('decay_slope', resolution=BIN, chroms='all'))
summary = pd.read_csv(auto['tables']['summary'], sep='\t').iloc[0]
assert summary.range_1 == '100000-200000' and np.isfinite(summary.slope_1), summary
assert summary.range_2 == 'none' and np.isnan(summary.slope_2) and summary.n_points_2 == 0, summary
assert summary.near_band == 'none' and summary.far_band == 'none' and np.isnan(summary.far_near_ratio), summary
assert auto['facts']['tail_start_bp'] == 200e3
given = job(root / 'given', 'decay_slope.py', {'map': long_uri}, dict(p, slope_ranges=[[100000, 200000]]))
assert pd.read_csv(given['tables']['summary'], sep='\t').iloc[0].slope_1 == summary.slope_1

# ---- decay_slope: slope_long
assert np.isnan(summary.slope_long) and summary.range_long == 'none' and summary.long_why_empty, summary
n_mb = 120
dist = np.arange(n_mb)
power = pd.DataFrame({'region1': 'chr1', 'region2': 'chr1', 'dist': dist, 'n_valid': (n_mb - dist).astype(float),
                      'balanced.sum': (n_mb - dist) * np.maximum(dist, 1.0) ** -1.5})
value, span, n_long, why = slope.long_slope(power, 1_000_000, 60e6, 10, 2)
want = D.range_slopes(power, 1_000_000, [(1e7, 60e6)], 10, 2)[0].set_index('region').loc['combined']
assert span == (1e7, 60e6) and why == '' and n_long == want.n_points >= 3, (span, why, n_long, want)
assert value == want.slope and abs(value + 1.5) < 0.05, (value, want)
short = slope.long_slope(power, 1_000_000, 9e6, 10, 2)
assert np.isnan(short[0]) and short[1] is None and short[3], short

# ---- decay_ratio: distance quantiles and balanced share
band_q = [2 * BIN, 6 * BIN]
p = parameters('decay_ratio', resolution=BIN, chroms='all', ratio_range=[BIN, 20 * BIN], slope_ranges=[band_q])
result = job(root / 'ratio', 'decay_ratio.py', {'map': clr.uri}, p)
summary = pd.read_csv(result['tables']['summary'], sep='\t').iloc[0]
per = pd.read_csv(result['tables']['chroms_quantiles'], sep='\t').set_index('chrom')


def by_distance(chroms, balance):
    out = np.zeros(N)
    for chrom in chroms:
        m = clr.matrix(balance=balance).fetch(chrom)
        for d in range(N):
            out[d] += np.nansum(np.diagonal(m, d))
    return out


def quantile(counts, q):
    d = np.arange(1, N) * BIN
    cum = np.cumsum(counts[1:]) / counts[1:].sum()
    k = int(np.searchsorted(cum, q))
    return d[0] if k == 0 else d[k - 1] + (d[k] - d[k - 1]) * (q - cum[k - 1]) / (cum[k] - cum[k - 1])


raw = by_distance(['chr1', 'chr2'], False)
for q in (0.25, 0.5, 0.75):
    assert np.isclose(summary[f'distance_q{round(q * 100)}'], quantile(raw, q), rtol=1e-12), (q, summary)
    assert np.isclose(per.loc['chr1', f'distance_q{round(q * 100)}'], quantile(by_distance(['chr1'], False), q))
bal = by_distance(['chr1', 'chr2'], True)
inside = [d for d in range(N) if band_q[0] <= d * BIN <= band_q[1]]
assert np.isclose(summary.balanced_share_1, bal[inside].sum() / bal.sum(), rtol=1e-12), (summary, bal)
assert np.isclose(summary.share_1, raw[inside].sum() / raw.sum(), rtol=1e-12)

# ---- decay_curve: the slope maximum below 1 Mb
maxima = pd.DataFrame({'peak_bp': [1.2e5, 1.7e5, 1.2e7], 'prominence_over_noise': [2.2, 3.4, 8.6]})
top = curve.top_maximum(maxima, 'deriv_max', 'peak_bp')
below = curve.below_maximum(maxima, pd.DataFrame({'distance_bp': [3e4, 1e5, 1e6, 1e7]}))
assert top == {'deriv_max_bp': 1.2e7, 'deriv_max_prominence_over_noise': 8.6}, top
assert below == {'deriv_max_below_1mb_bp': 1.7e5, 'deriv_max_below_1mb_prominence_over_noise': 3.4,
                 'deriv_below_1mb_why_empty': ''}, below
none = curve.below_maximum(maxima.iloc[2:], pd.DataFrame({'distance_bp': [1.1e6, 1e7]}))
assert np.isnan(none['deriv_max_below_1mb_bp']) and none['deriv_below_1mb_why_empty'], none

# ---- decay_curve: P(s) maxima stop at the tail start
assert D.tail_start([171e6]) == 85.5e6
cap = 65e6
ps_max = pd.DataFrame({'counts': ['balanced', 'raw', 'raw', 'balanced'],
                       'peak_bp': [1.32e8, 1.42e8, 5.8e6, 6.0e6], 'prominence_over_noise': [1.7, 5.4, 3.2, 2.1],
                       'step_share': [0.0, 0.0, 0.0, 0.0]})
ps_max['past_tail_start'] = ps_max.peak_bp.gt(cap)
end = curve.ps_max_summary(ps_max.iloc[:2], 'raw', 0.01, cap)          # only maxima past the tail start
assert np.isnan(end['ps_max_raw_bp']) and end['ps_max_raw_why_empty'], end
both = curve.ps_max_summary(ps_max, 'raw', 0.01, cap)                   # the one before it is read
assert both['ps_max_raw_bp'] == 5.8e6 and both['ps_max_raw_why_empty'] == '', both
none = curve.ps_max_summary(ps_max.iloc[:0].assign(past_tail_start=pd.Series(dtype=bool)), 'raw', 0.01, cap)
assert np.isnan(none['ps_max_raw_bp']) and none['ps_max_raw_why_empty'] == '', none
free = curve.ps_max_summary(ps_max.iloc[:2], 'raw', 0.01, cap, capped=False)   # peak_range set by the caller
assert free['ps_max_raw_bp'] == 1.42e8 and free['ps_max_raw_why_empty'] == '', free

# ---- decay_curve: a maximum's prominence and noise whatever the search range
x = 1e5 * 1.12 ** np.arange(60)
rng = np.random.default_rng(3)
log_ps = -1.0 * np.log10(x) + 0.3 * np.exp(-0.5 * ((np.log10(x) - 6.9) / 0.1) ** 2) + rng.normal(0, 0.004, len(x))
ps = pd.DataFrame({'distance_bp': x, 'ps': 10 ** log_ps, 'step_share': 0.0})
rows = []
for lo, hi in ((1e6, 4e7), (2e6, 2.5e7), (4e6, 1.3e7), (x[0], x[-1])):
    found, n_read = D.ps_maxima(ps, lo, hi)
    near_peak = found.loc[(found.observed_bp > 6e6) & (found.observed_bp < 1.1e7)].sort_values('prominence').iloc[-1]
    rows.append((near_peak.prominence, near_peak.noise))
    assert n_read == int(ps.distance_bp.between(lo, hi).sum())
assert all(np.isclose(r, rows[0]).all() for r in rows), rows
print('ok')
