"""Contact decay against direct cooltools, pixel sums, and curves with known shapes."""
import importlib
import sys
from pathlib import Path
from shutil import copyfile

import cooler
import cooltools
import numpy as np
import pandas as pd

from cooltools.api.expected import combine_binned_expected, logbin_expected
from cooltools.lib.numutils import robust_gauss_filter, weighted_groupby_mean
from scipy.optimize import brentq

from _fixture import BIN, N, SET, job, parameters, poisson_map, result_table, set_attrs, toy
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
long_uri = str(SET / 'tests/data/decay/long.cool')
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
given = job(root / 'given', 'decay_slope.py', {'map': long_uri}, dict(p, slope_ranges=[[100000, 200001]]))
assert result_table(given, 'summary').iloc[0].slope_1 == summary.slope_1
assert '100000-200001 ends past the tail start 200000 bp' in given['facts']['choices']['slope_ranges']['chosen']

# ---- decay_slope: slope_long
assert np.isnan(summary.slope_long) and summary.range_long == 'none' and summary.long_why_empty, summary
n_mb = 120
dist = np.arange(n_mb)
power = pd.DataFrame({'region1': 'chr1', 'region2': 'chr1', 'dist': dist, 'n_valid': (n_mb - dist).astype(float),
                      'balanced.sum': (n_mb - dist) * np.maximum(dist, 1.0) ** -1.5})
value, span, n_long, _, why = slope.long_slope(power, 1_000_000, 60e6, 10, 2)
want = D.range_slopes(power, 1_000_000, [(1e7, 60e6)], 10, 2)[0].set_index('region').loc['combined']
assert span == (1e7, 60e6) and why == '' and n_long == want.n_points >= 3, (span, why, n_long, want)
assert value == want.slope and abs(value + 1.5) < 0.05, (value, want)
short = slope.long_slope(power, 1_000_000, 9e6, 10, 2)
assert np.isnan(short[0]) and short[1] is None and short[4], short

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
assert summary.quantiles_from_bp == BIN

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
end = curve.ps_max_summary(ps_max.iloc[:2], 'raw', 0.01, cap, 20)          # only maxima past the tail start
assert np.isnan(end['ps_max_raw_bp']) and end['ps_max_raw_why_empty'], end
both = curve.ps_max_summary(ps_max, 'raw', 0.01, cap, 20)                   # the one before it is read
assert both['ps_max_raw_bp'] == 5.8e6 and both['ps_max_raw_why_empty'] == '', both
none = curve.ps_max_summary(ps_max.iloc[:0].assign(past_tail_start=pd.Series(dtype=bool)), 'raw', 0.01, cap, 20)
assert np.isnan(none['ps_max_raw_bp']) and 'no strict interior local maximum' in none['ps_max_raw_why_empty'], none
free = curve.ps_max_summary(ps_max.iloc[:2], 'raw', 0.01, cap, 20, capped=False)   # peak_range set by the caller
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
# ---- E4 and A4: compare the actual recipe outputs with direct cooltools and direct pixel sums.
data = SET / 'tests/data/decay'
bump = cooler.Cooler(str(data / 'bump.cool'))
long_map = cooler.Cooler(long_uri)


def check_curve(clr, ignore=None, **options):
    p = parameters('decay_curve', resolution=BIN, chroms='all', cumulative=True, **options)
    result = job(root / f'curve-{clr.filename.split("/")[-1]}-{options}', 'decay_curve.py', {'map': clr.uri}, p)
    if ignore is None:
        ignore = 2
    assert result['facts']['ignore_diags'] == ignore
    sizes = clr.chromsizes
    view = pd.DataFrame({'chrom': sizes.index, 'start': 0, 'end': sizes.values, 'name': sizes.index})
    expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name='weight', ignore_diags=ignore)
    binned, _, _ = logbin_expected(expected, bins_per_order_magnitude=10)
    pooled, derivative = combine_binned_expected(
        binned, der_smooth_function_combined=lambda x: robust_gauss_filter(x, 1.3))
    _, unsmoothed = combine_binned_expected(binned, der_smooth_function_combined=np.copy)
    want_curve = (pooled.dist_bin_id, BIN * pooled['dist.avg'], BIN * pooled.dist_bin_start,
                  BIN * pooled.dist_bin_end, pooled.n_valid, pooled['balanced.avg'], pooled['balanced.avg'])
    np.testing.assert_allclose(result_table(result, 'curve'), np.column_stack(want_curve), rtol=1e-9)
    want_slope = (derivative.dist_bin_id, BIN * derivative['dist.avg'], derivative.slope,
                  derivative.n_valid, unsmoothed.slope)
    np.testing.assert_allclose(result_table(result, 'derivative'), np.column_stack(want_slope), rtol=1e-9)

    n = int((sizes.max() + BIN - 1) // BIN)
    totals = {mode: np.zeros(n) for mode in ('raw', 'balanced')}
    pixels = {mode: np.zeros(n) for mode in totals}
    for chrom in sizes.index:
        for mode in totals:
            dense = clr.matrix(balance=mode == 'balanced').fetch(chrom)
            for d in range(len(dense)):
                diag = np.diagonal(dense, d)
                totals[mode][d] += np.nansum(diag)
                pixels[mode][d] += np.isfinite(diag).sum()
    for row in result_table(result, 'ps_curve').itertuples():
        low, high = int(row.low_bp) // BIN, int(row.high_bp) // BIN
        valid = pixels[row.counts][low:high]
        assert low >= max(1, ignore) and row.n_valid == valid.sum()
        np.testing.assert_allclose(row.distance_bp, np.average(np.arange(low, high) * BIN, weights=valid), rtol=1e-9)
        np.testing.assert_allclose(row.ps, totals[row.counts][low:high].sum() / valid.sum(), rtol=1e-9)
    cumulative = result_table(result, 'cumulative')
    counts = totals['raw']
    np.testing.assert_array_equal(cumulative.separation_bins, np.arange(n))
    np.testing.assert_allclose(cumulative.contacts, counts)
    np.testing.assert_allclose(cumulative.cumulative_share, np.cumsum(counts) / counts.sum())
    return result


monotonic = check_curve(long_map)
row = result_table(monotonic, 'summary').iloc[0]
assert np.isnan(row.ps_max_bp) and 'no strict interior' in row.ps_max_why_empty, row
peaked = check_curve(bump, ignore=3)
row = result_table(peaked, 'summary').iloc[0]
# The stored fixture samples log10 P = 5 - x + 0.9 exp(-0.5 ((x - 2) / 0.18)^2).
# Its P(s) maximum solves d log10 P / dx = 0 on the rising flank. Its derivative maximum is one width before x=2.
def slope_at(x):
    return -1 - 0.9 * (x - 2) / 0.18 ** 2 * np.exp(-0.5 * ((x - 2) / 0.18) ** 2)


peak_bp = 10 ** brentq(slope_at, 2 - 0.18, 2) * BIN
peak_bins = result_table(peaked, 'ps_curve').query("counts == 'raw'")
peak_bin = peak_bins.loc[(peak_bins.low_bp <= peak_bp) & (peak_bins.high_bp > peak_bp)].iloc[0]
raw_maxima = result_table(peaked, 'ps_maxima').query("counts == 'raw'")
maximum = raw_maxima.loc[np.isclose(raw_maxima.peak_bp, row.ps_max_bp)].iloc[0]
assert row.ps_max_counts == 'raw' and maximum.observed_bp == peak_bin.distance_bp, (row, maximum, peak_bin)
assert abs(np.log10(row.deriv_max_bp / (10 ** (2 - 0.18) * BIN))) < 0.10, row
np.testing.assert_allclose(row.ps_max_cis_over_trans, maximum.peak_ps /
                           bump.matrix(balance=False).fetch('chr1', 'chrX').mean(), rtol=1e-9)
balanced = check_curve(bump, ignore=0, ignore_diags=0, ps_counts=['balanced'])
row = result_table(balanced, 'summary').iloc[0]
assert row.ps_max_counts == 'balanced' and row.ps_max_bp == row.ps_max_balanced_bp, row
assert np.isnan(row.ps_max_raw_bp) and 'was not computed' in row.ps_max_raw_why_empty, row
short = job(root / 'short-curve', 'decay_curve.py', {'map': bump.uri},
            parameters('decay_curve', resolution=BIN, chroms='all', peak_range=[3000, 4100]))
assert 'insufficient support' in result_table(short, 'summary').iloc[0].ps_max_why_empty

# ---- A3 and B1: split rows agree with standalone scopes, using the same counts and masks.
def raw_cis_per_mb(chrom, ignore):
    dense = bump.matrix(balance=False).fetch(chrom)
    valid = bump.bins().fetch(chrom).weight.notna().to_numpy()
    keep = np.triu(valid[:, None] & valid[None, :], k=ignore)
    return dense[keep].sum() / (bump.chromsizes[chrom] / 1e6)


for measure, opts, columns, ignore in (
    ('decay_slope', dict(near_band=[20000, 60000], far_band=[100000, 180000]),
     ['slope_1', 'slope_2', 'slope_long', 'far_near_ratio'], 3),
    ('decay_ratio', dict(ratio_range=[1000, 300000]), ['share_1', 'share_2', 'distance_q50'], 0),
):
    p = parameters(measure, resolution=BIN, chroms='all', slope_ranges=[[20000, 80000], [80000, 180000]], **opts)
    result = job(root / f'{measure}-parts', f'{measure}.py', {'map': bump.uri}, p)
    parts = result_table(result, 'parts').set_index('part')
    for name, chrom in (('autosomes', 'chr1'), ('chrX', 'chrX')):
        kwargs = dict(p, chroms=[chrom])
        if measure == 'decay_slope' and chrom == 'chrX':
            kwargs.update(slope_ranges=[[20000, 80000], [80000, 150000]], far_band=[100000, 150000])
        just = job(root / f'{measure}-{chrom}', f'{measure}.py', {'map': bump.uri}, kwargs)
        assert 'parts' not in just['tables']
        np.testing.assert_allclose(parts.loc[name, columns].to_numpy(float),
                                   result_table(just, 'summary').iloc[0][columns].to_numpy(float), rtol=1e-9)
        coverage = 'cis_per_mb_after_diag_filter_vs_autosomes' if ignore else 'cis_per_mb_all_diags_vs_autosomes'
        np.testing.assert_allclose(parts.loc[name, coverage],
                                   raw_cis_per_mb(chrom, ignore) / raw_cis_per_mb('chr1', ignore), rtol=1e-9)
    if measure == 'decay_slope':
        trans = bump.matrix(balance=True).fetch('chr1', 'chrX')
        np.testing.assert_allclose(result['facts']['trans_mean'], np.nanmean(trans), rtol=1e-9)
        expected = cooltools.expected_cis(bump, clr_weight_name='weight', ignore_diags=ignore)
        binned, _, _ = logbin_expected(expected, bins_per_order_magnitude=10)
        pooled, _ = combine_binned_expected(binned)
        far = pooled.loc[(pooled['dist.avg'] * BIN).between(20000, 80000), 'balanced.avg'].iloc[-1]
        np.testing.assert_allclose(result_table(result, 'summary').iloc[0].cis_far_over_trans_1,
                                   far / np.nanmean(trans), rtol=1e-9)
    else:
        ratio_result = result

# A short X can lose its entire requested fit while the pooled and autosomal slopes are readable.
short_x = poisson_map(root / 'short-x.cool', {'chr1': 400 * BIN, 'chrX': 60 * BIN},
                      lambda i, j, same: 5000 / (1 + j - i), np.random.default_rng(41), weight=1.0)
opts = parameters('decay_slope', resolution=BIN, chroms='all', slope_ranges=[[40000, 100000]])
mixed = job(root / 'short-x', 'decay_slope.py', {'map': short_x.uri}, opts)
autosomal = job(root / 'short-x-autosomes', 'decay_slope.py', {'map': short_x.uri}, dict(opts, chroms=['chr1']))
parts = result_table(mixed, 'parts').set_index('part')
assert np.isfinite(result_table(mixed, 'summary').iloc[0].slope_1)
assert np.isfinite(parts.at['autosomes', 'slope_1'])
np.testing.assert_allclose(parts.at['autosomes', 'slope_1'], result_table(autosomal, 'summary').iloc[0].slope_1)
assert pd.isna(parts.at['chrX', 'slope_1']) and parts.at['chrX', 'n_points_1'] == 0
assert '30000 bp' in parts.at['chrX', 'slope_1_why_empty']

# A user range beyond both tails stays intact only for the combined fit.
past = job(root / 'past-tail', 'decay_slope.py', {'map': short_x.uri}, dict(opts, slope_ranges=[[40000, 240000]]))
assert result_table(past, 'summary').iloc[0].range_1 == '40000-240000'
assert result_table(past, 'parts').set_index('part').at['autosomes', 'range_1'] == '40000-200000'
assert 'range_1 40000-200000 vs 40000-240000' in str(past['facts']['on_these_data'])

# A cis-only weight has no common trans scale, even with positive stored trans counts.
cis_only = cooler.Cooler(str(SET / 'tests/data/region_pairs/cisonly.cool'))
trans_pixels = cis_only.matrix(balance=False).fetch(*cis_only.chromnames[:2])
assert trans_pixels.mean() > 0
for weight in ('weight', 'NONE'):
    opts = parameters('decay_slope', resolution=cis_only.binsize, chroms='all',
                      slope_ranges=[[2000, 40000]], weight=weight)
    result = job(root / f'cis-only-slope-{weight}', 'decay_slope.py', {'map': cis_only.uri}, opts)
    ratio = result_table(result, 'summary').iloc[0].cis_far_over_trans_1
    if weight == 'weight':
        assert result['facts']['trans_mean'] is None and np.isnan(ratio)
        assert 'balance cis only' in str(result['facts']['on_these_data'])
    else:
        np.testing.assert_allclose(result['facts']['trans_mean'], trans_pixels.mean())

# The analytic peak fixture guarantees a peak in both count spaces. Mark a writable copy as cis-only.
peak_cis_only = cooler.Cooler(str(copyfile(bump.filename, root / 'cis-only-peak.cool')))
set_attrs(peak_cis_only, cis_only=True)
opts = parameters('decay_slope', resolution=BIN, chroms='all', slope_ranges=[[20000, 80000]])
for weight in ('weight', 'NONE'):
    result = job(root / f'cis-only-long-slope-{weight}', 'decay_slope.py',
                 {'map': peak_cis_only.uri}, dict(opts, weight=weight))
    row = result_table(result, 'summary').iloc[0]
    assert np.isfinite(row.slope_1)
    if weight == 'weight':
        assert np.isnan(row.cis_far_over_trans_1)
    else:
        assert np.isfinite(row.cis_far_over_trans_1)
for mode in ('balanced', 'raw'):
    opts = parameters('decay_curve', resolution=BIN, chroms='all', ps_counts=[mode])
    result = job(root / f'cis-only-peak-{mode}', 'decay_curve.py', {'map': peak_cis_only.uri}, opts)
    row = result_table(result, 'summary').iloc[0]
    assert np.isfinite(row.ps_max_bp) and row.ps_max_counts == mode
    if mode == 'balanced':
        assert np.isnan(row.ps_max_cis_over_trans) and 'balance cis only' in result['facts']['on_these_data']
    else:
        want = result_table(result, 'ps_maxima').set_index('peak_bp').at[row.ps_max_bp, 'peak_ps']
        np.testing.assert_allclose(row.ps_max_cis_over_trans,
                                   want / bump.matrix(balance=False).fetch('chr1', 'chrX').mean())

# ---- A2: raw normalized bins equal cooltools' valid-pixel weighted pool and direct masked sums.
expected = cooltools.expected_cis(bump, clr_weight_name='weight', ignore_diags=0)
depth = expected['count.sum'].sum()
raw = result_table(ratio_result, 'bins')
per_diag = expected.loc[expected.dist.gt(0) & expected.n_valid.gt(0)].copy()
per_diag['logbin'] = np.floor(10 * np.log10(per_diag.dist * BIN)).astype(int)
per_diag['count.avg'] = per_diag['count.sum'] / per_diag.n_valid
pooled = weighted_groupby_mean(per_diag[['logbin', 'count.avg', 'n_valid']], group_by='logbin',
                               weigh_by='n_valid', mode='mean')
for row in raw.itertuples():
    low = int(np.ceil(row.low_bp / BIN - 1e-9))
    high = int(np.ceil(row.high_bp / BIN - 1e-9))
    inside = expected.loc[expected.dist.ge(low) & expected.dist.lt(high)]
    np.testing.assert_allclose(row.probability, inside['count.sum'].sum() / depth / inside.n_valid.sum(), rtol=1e-9)
    np.testing.assert_allclose(row.probability, pooled.loc[row.logbin, 'count.avg'] / depth, rtol=1e-9)

# A real candidate inside the range can have no prominence/scatter ratio.
derivative = pd.DataFrame({'distance_bp': [100000, 200000, 300000], 'slope': [-1.5, -1.0, -1.5]})
derivative['slope_unsmoothed'] = derivative.slope
zero_scatter = D.local_maxima(derivative, 100000, 300000, D.NOISE_WINDOW)
assert len(zero_scatter) == 1 and zero_scatter.iloc[0].noise == 0
below = curve.below_maximum(zero_scatter, derivative)
assert np.isnan(below['deriv_max_below_1mb_bp'])
assert 'candidate slope maxima' in below['deriv_below_1mb_why_empty']
assert 'Prominence divided by scatter is undefined' in below['deriv_below_1mb_why_empty']

# ---- C3: a short chromosome leaving the pool creates a spurious maximum before the tail start.
step_map = poisson_map(root / 'step.cool', {'chr1': 400 * BIN, 'chr2': 120 * BIN},
                       lambda i, j, same: (10000 * (1 + j - i) ** -0.12 * np.where(i < 400, 1, 0.04)),
                       np.random.default_rng(11), weight=1.0, cis_only=True)
step_result = job(root / 'curve-step', 'decay_curve.py', {'map': step_map.uri},
                  parameters('decay_curve', resolution=BIN, chroms='all', peak_range=[80 * BIN, 150 * BIN]))
steps = result_table(step_result, 'ps_maxima').query("counts == 'raw' and not past_tail_start")
assert len(steps) and steps.step_share.ge(0.01).all(), steps
row = result_table(step_result, 'summary').iloc[0]
assert np.isnan(row.ps_max_bp) and 'pooling steps' in row.ps_max_why_empty, row
print('ok: decay slopes, parts, raw pooling, curve, cumulative, peak, and in-tail step')
