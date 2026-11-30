"""region_contact_counts distance readings: on a small two-chromosome map, internal_off_diagonal_oe, external_cis_oe and
by_distance.tsv (contacts, expected, O/E, per million cis per band of separation) against a hand computation from the
dense raw matrix: the expected of a pixel at separation d is the chromosome's raw contacts at d over its pixels at d
(cooltools expected_cis with no weight, ignore_diags 0). The other columns of counts.tsv keep their values."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN, N = 1_000, 40
rng = np.random.default_rng(5)
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
px = [(i, j, int(rng.poisson(300 / (1 + abs(i - j)) if (i < N) == (j < N) else 3)))
      for i in range(2 * N) for j in range(i, 2 * N)]
px = pd.DataFrame(px, columns=['bin1_id', 'bin2_id', 'count'])
px = px[px['count'] > 0]
uri = str(root / 'map.cool')
cooler.create_cooler(uri, bins, px)
clr = cooler.Cooler(uri)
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
