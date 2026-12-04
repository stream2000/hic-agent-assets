"""insulation_variance reads the track's evaluable bins: finite scores outside the mask (chromosome ends, next to
masked bins) do not enter the variance, pooled or per chromosome."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
rng = np.random.default_rng(3)
rows = []
for chrom in ('chr1', 'chr2'):
    for i in range(200):
        edge = i < 10 or i >= 190
        rows.append({'chrom': chrom, 'start': i * 1000, 'end': (i + 1) * 1000, 'is_bad_bin': False,
                     'log2_insulation_score': rng.normal(0, 2.0 if edge else 0.2), 'n_valid_pixels': 50,
                     'boundary_strength': np.nan, 'is_boundary': False, 'evaluable': not edge, 'window_bp': 10_000})
track = pd.DataFrame(rows)
track.to_csv(root / 'track.tsv', sep='\t', index=False)
r = job(root / 'job', 'insulation_variance.py', {'track': str(root / 'track.tsv')}, parameters('insulation_variance'))
v = pd.read_csv(r['tables']['variance'], sep='\t').iloc[0]
inside = track.loc[track.evaluable, 'log2_insulation_score']
assert np.isclose(v['variance'], inside.var(ddof=0)) and v['n_evaluable'] == len(inside), v
by = pd.read_csv(r['tables']['by_chrom'], sep='\t').set_index('chrom')
for chrom, g in track[track.evaluable].groupby('chrom'):
    assert np.isclose(by.loc[chrom, 'variance'], g.log2_insulation_score.var(ddof=0)), by
print('ok')
