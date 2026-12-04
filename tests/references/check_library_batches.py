"""library_batches: cis_fraction, the band shares and the long-range cis shares (long_cis_share of the cis contacts,
long_cis_fraction of all contacts, at long_range_bp and at every band edge in far_cis.tsv) equal a direct count over
the cooler pixel table; a long_range_bp between two edges leaves the band shares as they were."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import BIN, N, job, parameters, result_table

root = Path(sys.argv[1])
rng = np.random.default_rng(5)
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
maps = []
for k, trans_scale in enumerate((1, 3, 6)):
    pixels = [(i, j, int(rng.poisson(30 / (1 + j - i))) + 1) for c in range(2) for i in range(c * N, (c + 1) * N)
              for j in range(i, (c + 1) * N)]
    pixels += [(i, j, int(rng.poisson(trans_scale)) + 1) for i in range(N) for j in range(N, 2 * N)]
    pixels = pd.DataFrame(pixels, columns=['bin1_id', 'bin2_id', 'count'])
    path = root / f'map{k}.cool'
    cooler.create_cooler(str(path), bins, pixels)
    maps.append({'label': f's{k}', 'path': str(path), 'group': 'A' if k < 2 else 'B'})


def direct(path, low):
    """(cis / all, cis at bin-start distance >= low / cis) from the pixel table."""
    clr = cooler.Cooler(path)
    px = clr.pixels(join=True)[:]
    cis = px[px.chrom1 == px.chrom2]
    far = cis[(cis.start2 - cis.start1) >= low]
    return cis['count'].sum() / px['count'].sum(), far['count'].sum() / cis['count'].sum()


edges = [2000, 5000, 10000]
for long_bp, tag in ((5000, 'on-edge'), (3000, 'between-edges')):
    p = parameters('library_batches', resolution=BIN, distance_edges=edges, long_range_bp=long_bp)
    result = job(root / f'job-{tag}', 'library_batches.py', {'maps': maps}, p)
    samples = result_table(result, 'samples').set_index('sample')
    far = result_table(result, 'far_cis')
    assert sorted(far.min_bp.unique()) == sorted(set(edges) | {long_bp}), far
    for m in maps:
        row = samples.loc[m['label']]
        fraction, share = direct(m['path'], long_bp)
        assert np.isclose(row.cis_fraction, fraction, rtol=1e-12), (tag, m['label'])
        assert np.isclose(row.long_cis_share, share, rtol=1e-12), (tag, m['label'], row.long_cis_share, share)
        assert np.isclose(row.long_cis_fraction, fraction * share, rtol=1e-12), (tag, m['label'])
        for low in far.min_bp.unique():
            r = far[(far['sample'] == m['label']) & (far.min_bp == low)].iloc[0]
            f, sh = direct(m['path'], low)
            assert np.isclose(r.long_cis_share, sh, rtol=1e-12) and np.isclose(r.long_cis_fraction, f * sh, rtol=1e-12), \
                (tag, m['label'], low)
        # the band shares sum to 1 and their tail equals the share at the last edge, whatever long_range_bp is
        shares = [c for c in samples.columns if c.startswith('cis_share_')]
        assert np.isclose(row[shares].sum(), 1.0)
        assert np.isclose(row['cis_share_ge_10kb'], direct(m['path'], 10000)[1], rtol=1e-12)
        assert np.isclose(row['cis_share_2kb_5kb'], direct(m['path'], 2000)[1] - direct(m['path'], 5000)[1], rtol=1e-9)
    if tag == 'on-edge':
        first = samples
    else:
        cols = ['cis_fraction'] + [c for c in first.columns if c.startswith('cis_share_')] + ['library_group']
        pd.testing.assert_frame_equal(first[cols], samples[cols])
print('library_batches shares equal a direct count of the pixel table')
