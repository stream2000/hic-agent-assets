"""Enumerate stored contacts and possible bin pairs independently of the recipe."""
from itertools import combinations
from pathlib import Path
import sys

import cooler
import numpy as np
import pandas as pd

from _fixture import job, parameters, result_table
from _hic import raw_cis_trans
from _qc import LONG_RANGE_BP

root = Path(sys.argv[1])
sizes = pd.Series({'chr1': 35_000, 'chr2': 40_000, 'chr3': 50_000, 'chrX': 25_000, 'chrM': 10_000})
bins = cooler.binnify(sizes, 10_000)
bins['weight'] = np.where(bins.chrom.eq('chrX'), 2., 1.)
pixels = pd.DataFrame([
    (0, 0, 20), (0, 1, 2), (0, 3, 5.5), (4, 4, 20), (4, 5, 1), (4, 7, 1),
    (8, 8, 20), (13, 13, 20), (13, 15, 1.5), (16, 16, 20),
    (0, 4, 64), (0, 8, 4), (0, 13, 2), (4, 8, 0.5), (4, 13, 0.5), (8, 13, 1),
    (0, 16, 1000),
], columns=['bin1_id', 'bin2_id', 'count']).sort_values(['bin1_id', 'bin2_id']).reset_index(drop=True)
uri = str(root / 'map.cool')
cooler.create_cooler(uri, bins, pixels, dtypes={'count': float})
clr = cooler.Cooler(uri)
scope = list(sizes.index[:-1])
p = parameters('cis_trans_probability', resolution=10_000, cis_distance_bin_width=10_000,
               cis_chroms=['chr1', 'chr2', 'chr3'], min_band_contacts=1)
edge = parameters('library_batches')['long_range_bp']
assert edge == LONG_RANGE_BP
g = job(root / 'job', 'cis_trans.py', {'map': uri}, p)
summary = result_table(g, 'summary').iloc[0]
chromosomes = result_table(g, 'chromosomes').set_index('chrom')
curve = result_table(g, 'probabilities')

stored = {(int(i), int(j)): float(v) for i, j, v in pixels.itertuples(index=False, name=None)}
cis = dict.fromkeys(scope, 0.)
trans = dict.fromkeys(scope, 0.)
short = long = trans_total = 0.
for (i, j), v in stored.items():
    a, b = bins.loc[i, 'chrom'], bins.loc[j, 'chrom']
    if a not in scope or b not in scope:
        continue
    if a == b:
        cis[a] += v
        if bins.loc[j, 'start'] - bins.loc[i, 'start'] < edge:
            short += v
        else:
            long += v
    else:
        trans[a] += v
        trans[b] += v
        trans_total += v
assert raw_cis_trans(clr, scope[::-1]) == (sum(cis.values()), trans_total)
np.testing.assert_allclose([summary.trans_fraction, summary.trans_over_long_cis, summary.short_cis_share],
                           [trans_total / (short + long + trans_total), trans_total / long, short / (short + long)])
assert set(chromosomes.index) == set(scope)
for chrom in scope:
    np.testing.assert_allclose([chromosomes.loc[chrom, 'trans_fraction'], chromosomes.loc[chrom, 'trans_over_cis'],
                                chromosomes.loc[chrom, 'ends_share']],
                               [trans[chrom] / (cis[chrom] + trans[chrom]), trans[chrom] / cis[chrom],
                                (2 * cis[chrom] + trans[chrom]) / (2 * (short + long + trans_total))])
assert chromosomes.loc['chrX', 'chromosome_part'] == 'chrX'
assert chromosomes.loc['chrX', 'ratio_reason'] == 'outside cis_chroms'
assert summary.length_rho_n == 3
assert np.isclose(summary.length_rho, -0.5)

last_ratios = {}
for chrom, part in curve.groupby('chrom'):
    points = [i for i in bins.index if bins.loc[i, 'chrom'] == chrom]
    bands = {}
    for i, j in combinations(points, 2):
        start1, end1 = bins.loc[i, ['start', 'end']]
        start2, end2 = bins.loc[j, ['start', 'end']]
        low = (start2 - start1) // p['cis_distance_bin_width'] * p['cis_distance_bin_width']
        area, count = bands.get(low, (0, 0.))
        bands[low] = (area + (end1 - start1) * (end2 - start2), count + stored.get((i, j), 0.))
    has_data = []
    for row in part.itertuples(index=False):
        area, count = bands[row.distance_low_bp]
        assert row.cis_possible_bp2 == area and row.cis_contacts == count
        assert np.isclose(row.cis_probability, count / area)
        if count >= p['min_band_contacts']:
            pooled = trans[chrom] / (sizes[chrom] * sum(sizes[c] for c in scope if c != chrom))
            has_data.append(count / area / pooled)
    if has_data:
        last_ratios[chrom] = has_data[-1]
        assert np.isclose(last_ratios[chrom], chromosomes.loc[chrom, 'last_cis_over_trans'])
assert last_ratios['chr1'] > 1 and chromosomes.loc['chr1', 'cis_reaches_trans']
assert last_ratios['chr2'] <= 1
assert pd.isna(chromosomes.loc['chr3', 'last_cis_over_trans'])
assert summary.n_measurable == 2 and summary.n_not_measurable == 1 and summary.n_cis_reaches_trans == 1
assert np.isclose(summary.median_last_cis_over_trans, np.median(list(last_ratios.values())))
said = g['facts']['on_these_data']
assert any('stored signal' in line and 'non-integer' in line for line in said)
assert any('doubled main diagonal' in line for line in said)
assert any('chrX:' in line and 'balancing' in line and 'stored values' in line for line in said)

# The same four stored pixels on two grids isolate the effective distance cut from the all-contact share.
for bin_bp in (8_000, 50_000):
    grid = cooler.binnify(pd.Series({'chr1': 4 * bin_bp, 'chr2': 4 * bin_bp}), bin_bp)
    grid_pixels = pd.DataFrame([(0, 0, 20), (0, 2, 6), (0, 3, 4), (0, 4, 5)],
                               columns=['bin1_id', 'bin2_id', 'count'])
    grid_uri = str(root / f'grid-{bin_bp}.cool')
    cooler.create_cooler(grid_uri, grid, grid_pixels)
    run = job(root / f'grid-{bin_bp}', 'cis_trans.py', {'map': grid_uri},
              parameters('cis_trans_probability', resolution=bin_bp, cis_distance_bin_width=bin_bp,
                         cis_chroms=['chr1'], min_band_contacts=1))
    summary = result_table(run, 'summary').iloc[0]
    np.testing.assert_allclose(summary.trans_fraction, 5 / 35)
    facts = ' '.join(run['facts']['on_these_data'])
    if bin_bp == 50_000:
        assert pd.isna(summary.trans_over_long_cis) and pd.isna(summary.short_cis_share)
        assert 'resolution=20000' in facts
    else:
        np.testing.assert_allclose([summary.trans_over_long_cis, summary.short_cis_share], [5 / 4, 26 / 30])
        assert '24,000 bp' in facts
