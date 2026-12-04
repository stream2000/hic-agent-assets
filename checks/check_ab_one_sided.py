"""A bin with no contact to one class has no finite A/B score: it is left out and counted, and the sample means stay
finite (an infinite score made the segregation of the whole sample infinite)."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import BIN, N, job, parameters, result_table, toy

root = Path(sys.argv[1])
base = toy(root / 'base.cool')
pixels = base.pixels()[:]
is_a = (np.arange(N) % 6) < 3
lonely = 0
drop = ((pixels.bin1_id == lonely) & ~is_a[pixels.bin2_id]) | ((pixels.bin2_id == lonely) & ~is_a[pixels.bin1_id])
bins = base.bins()[:]
cooler.create_cooler(str(root / 'map.cool'), bins, pixels[~drop].reset_index(drop=True))
classes = bins[['chrom', 'start', 'end']].copy()
classes['E1'] = np.where(is_a, 1.0, -1.0)
classes.to_csv(root / 'classes.tsv', sep='\t', index=False)
p = parameters('ab_contact_ratio', chroms='all', resolution=BIN)
p['class_column'] = 'E1'
res = job(root / 'job', 'ab_ratio.py', {'map': str(root / 'map.cool'), 'classes': str(root / 'classes.tsv')}, p)
summary = result_table(res, 'summary').iloc[0]
assert summary.n_bins_one_sided == 1, summary
assert np.isfinite(summary.segregation) and np.isfinite(summary.A_mean), summary
scores = result_table(res, 'ab_ratio')
assert scores.one_sided.sum() == 1 and np.isnan(scores.loc[scores.one_sided, 'score']).all(), scores
print('ok')
