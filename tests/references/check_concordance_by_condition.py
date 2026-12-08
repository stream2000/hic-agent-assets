"""e1_concordance gives one row per sample and condition: the median r of the sample's E1 with that condition's
samples, itself and its own unit left out, and a card line with the median per condition pair."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import BIN, job, parameters, result_table

root = Path(sys.argv[1])
rng = np.random.default_rng(0)
n = 400
base = np.sin(np.arange(n) / 9.)
tracks = []
for cond, noise, shift in (('normal', 0.05, 0.), ('tumour', 0.2, 0.), ('line', 0.3, 1.5)):
    for rep in (1, 2):
        label = f'{cond}{rep}'
        e1 = np.sin(np.arange(n) / 9. + shift * (cond == 'line')) + rng.normal(0, noise, n)
        path = root / f'{label}.tsv'
        pd.DataFrame({'chrom': 'chr1', 'start': np.arange(n) * BIN, 'end': (np.arange(n) + 1) * BIN, 'E1': e1}).to_csv(
            path, sep='\t', index=False)
        # the two line libraries are one unit: they are not compared with each other
        tracks.append({'label': label, 'path': str(path), 'group': cond, 'unit': 'L' if cond == 'line' else label})
result = job(root / 'job', 'concordance.py', {'tracks': tracks},
             parameters('e1_concordance', reference_condition='normal'))
by = result_table(result, 'by_condition')
assert len(by) == 6 * 3 and set(by.against) == {'normal', 'tumour', 'line'}
row = by[(by['sample'] == 'line1') & (by.against == 'line')].iloc[0]
assert row.n == 0 and np.isnan(row.median_r)          # own unit left out
within = by[(by.condition == 'normal') & (by.against == 'normal')].median_r
lines = by[(by.condition == 'line') & (by.against == 'normal')].median_r
assert (within > 0.9).all() and (lines < within.min()).all()
assert any('normal with normal' in note and 'line with normal' in note for note in result['notes'])
print('ok')
