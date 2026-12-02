"""A zero A–B mean leaves one saddle region missing and preserves the other readings."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import BIN, N, job, parameters, result_table

root = Path(sys.argv[1])
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
bins['weight'] = 1.
pixels = []
for chrom in range(2):
    for i in range(N):
        for j in range(i, N):
            across = (i % 2) != (j % 2)
            value = 0 if chrom == 0 and across and j - i >= 3 else 10
            # Retain positive other-class pairs at the same odd diagonal for the expected.
            if chrom == 0 and across and j - i >= 3 and i % 4 == 0:
                value = 10
            pixels.append((chrom * N + i, chrom * N + j, value))
pixels = pd.DataFrame(pixels, columns=['bin1_id', 'bin2_id', 'count'])
map_path = root / 'test.cool'
cooler.create_cooler(str(map_path), bins, pixels)
track = root / 'track.tsv'
bins.assign(E1=np.where(bins.start // BIN % 4 == 0, np.nan, np.where(bins.start // BIN % 2, 1., -1.))).to_csv(
    track, sep='\t', index=False)
p = parameters('compartment_strength', classes='sign', chroms='all', view='chrom')
result = job(root / 'job', 'saddle.py', {'map': map_path, 'track': track}, p)
classes = result_table(result, 'classes').set_index('region')
assert classes.loc['chr1', 'AB_mean'] == 0
assert np.isnan(classes.loc['chr1', 'strength_product'])
assert np.isfinite(classes.loc['chr2', 'strength_product'])
assert np.isfinite(result_table(result, 'strength').iloc[0].strength)
assert any('chr1' in note and 'A–B' in note for note in result['notes'])

# a decade band with no pixel (this 24 kb map has none beyond 1 Mb) has no strength, and its row says why
# (not_evaluable), so the across reading of the bands reads it as empty by definition, not as a value not found
bands = result_table(result, 'strength_by_distance').set_index('band')
for band in ('all', '0-1Mb'):
    assert np.isfinite(bands.loc[band, 'strength']) and not isinstance(bands.loc[band, 'not_evaluable'], str), bands
for band in ('1Mb-10Mb', '10Mb-'):
    assert np.isnan(bands.loc[band, 'strength']), bands
    assert 'A-B corner pixels' in bands.loc[band, 'not_evaluable'] and 'AB_count 0' in bands.loc[band, 'not_evaluable']
extent = result_table(result, 'strength_by_extent')
assert 'not_evaluable' in extent.columns
