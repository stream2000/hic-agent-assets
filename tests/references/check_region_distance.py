"""region_contact_counts distance readings: on a small two-chromosome map, internal_off_diagonal_oe, external_cis_oe and
by_distance.tsv (contacts, expected, O/E, per million cis per band of separation) against a hand computation from the
dense raw matrix: the expected of a pixel at separation d is the chromosome's raw contacts at d over its pixels at d
(cooltools expected_cis with no weight, ignore_diags 0). The other columns of counts.tsv keep their values."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters, poisson_map

root = Path(sys.argv[1])
BIN, N = 1_000, 40
rng = np.random.default_rng(5)
clr = poisson_map(root / 'map.cool', {'chr1': N * BIN, 'chr2': N * BIN},
                  lambda i, j, same: np.where(same, 300 / (1 + j - i), 3), rng)
uri = clr.uri
px = clr.pixels()[:]
M = clr.matrix(balance=False).fetch('chr1').astype(float)
E = np.array([np.diagonal(M, d).sum() / (N - d) for d in range(N)])
cis_total = float(px.loc[(px.bin1_id < N) == (px.bin2_id < N), 'count'].sum())
L, R = 10, 21                                           # bins of chr1:10000-22000 (midpoints inside)
I, J = np.triu_indices(N)
D = J - I
inside = (I >= L) & (I <= R) & (J >= L) & (J <= R) & (D >= 1)
external = ((I >= L) & (I <= R)) ^ ((J >= L) & (J <= R))
BANDS = [[0, 5000], [5000, -1]]

p = parameters('region_contact_counts', resolution=BIN, regions=['chr1:10000-22000'], distance_bands=BANDS)
r = job(root / 'job', 'region_counts.py', {'map': uri}, p)
counts = pd.read_csv(r['tables']['counts'], sep='\t').iloc[0]
bands = pd.read_csv(r['tables']['by_distance'], sep='\t')


def close(got, want, what):
    assert np.isclose(got, want, rtol=1e-12), (what, got, want)


close(counts['internal_off_diagonal'], M[I, J][inside].sum(), 'internal_off_diagonal')
close(counts['external_cis'], M[I, J][external].sum(), 'external_cis')
for kind, mask, col in (('internal_off_diagonal', inside, 'internal_off_diagonal_oe'),
                        ('external_cis', external, 'external_cis_oe')):
    close(counts[col], M[I, J][mask].sum() / E[D[mask]].sum(), col)
    for lo, hi in BANDS:
        sel = mask & (D * BIN >= lo) & ((D * BIN < hi) if hi != -1 else True)
        row = bands[(bands.kind == kind) & (bands.low_bp == lo) & (bands.high_bp == hi)]
        assert len(row) == 1, (kind, lo, hi, bands)
        row = row.iloc[0]
        close(row['contacts'], M[I, J][sel].sum(), (kind, lo, 'contacts'))
        close(row['expected'], E[D[sel]].sum(), (kind, lo, 'expected'))
        close(row['oe'], M[I, J][sel].sum() / E[D[sel]].sum(), (kind, lo, 'oe'))
        close(row['per_million_cis'], M[I, J][sel].sum() * 1e6 / cis_total, (kind, lo, 'per_million_cis'))
print('region_contact_counts distance readings match the hand computation')

# Each stored contact supplies one end at each bin, including two at a diagonal.
# 10 kb bins separate short (0 and 10 kb) from long (20 kb and above).
data = Path(__file__).resolve().parents[1] / 'data/region_distance'
endpoint_map = cooler.Cooler(str(data / 'endpoints.cool'))
inputs = {'map': endpoint_map.uri, 'region_set': str(data / 'regions.bed'),
          'classes': {'Joined': str(data / 'joined.bed')}}
p = parameters('region_contact_counts', resolution=10_000)
result = job(root / 'endpoints', 'region_counts.py', inputs, p)
table = pd.read_csv(result['tables']['trans_by_region'], sep='\t').set_index('region')
legacy = pd.read_csv(result['tables']['counts'], sep='\t')
assert set(legacy.region) == {'chr1:0-10000', 'chr1:20000-30000'}
assert legacy.region.is_unique
assert table.index.is_unique
# Both overlaps and the 20 kb boundary are exercised by the named class.
# Total map: 62 contact ends over 0.055 Mb. Class: 0, 2 and 3 with 49 ends.
whole_coverage = 62 / .055
for name, expected in {'chr1:0-10000': (19, 3, 7, 10_000),
                       'chr1:20000-30000': (18, 9, 7, 10_000),
                       'Joined': (49, 19, 15, 30_000)}.items():
    row = table.loc[name]
    all_ends, trans_ends, long_ends, width = expected
    for col, want in {'contact_ends': all_ends, 'trans_ends': trans_ends, 'long_cis_ends': long_ends,
                      'trans_fraction': trans_ends / all_ends, 'trans_over_long_cis': trans_ends / long_ends,
                      'trans_per_mb': trans_ends * 1e6 / width, 'coverage_per_mb': all_ends * 1e6 / width,
                      'map_coverage_per_mb': whole_coverage}.items():
        close(row[col], want, (name, col))

without_intervals = job(root / 'classes_only', 'region_counts.py',
                        {'map': endpoint_map.uri, 'classes': inputs['classes']}, p)
only = pd.read_csv(without_intervals['tables']['trans_by_region'], sep='\t').set_index('region')
pd.testing.assert_series_equal(only.loc['Joined'], table.loc['Joined'])
