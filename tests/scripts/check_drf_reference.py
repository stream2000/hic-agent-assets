"""drf control-control pair correlation yardstick (facts.on_these_data and control_pair_* facts):
- >= 2 control_samples emits the control-control correlation yardstick (1 pair or median/range over pairs)
  matching pairs.tsv rows with role_a=='control' and role_b=='control';
- < 2 control_samples emits no control-control yardstick."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import job, parameters, result_table

root = Path(sys.argv[1])
BIN = 10000
N = 120


def make_cool(path, rng, shift=0.0):
    bins = pd.DataFrame({'chrom': ['chr1'] * N, 'start': np.arange(N) * BIN, 'end': np.arange(1, N + 1) * BIN})
    i, j = np.triu_indices(N, k=1)
    d = j - i
    base = 100.0 / (d + 1.0)
    noise = rng.lognormal(0.0, 0.25, size=len(i))
    # add directional asymmetry for treated maps
    if shift:
        mid = N // 2
        right = (i >= mid - 5) & (i <= mid + 5) & (j > i) & (d >= 10) & (d <= 40)
        noise = np.where(right, noise * np.exp(shift), noise)
    counts = np.maximum(1, np.round(base * noise)).astype(int)
    pixels = pd.DataFrame({'bin1_id': i, 'bin2_id': j, 'count': counts})
    cooler.create_cooler(str(path), bins, pixels, dtypes={'count': 'int32'})
    return str(path)


rng = np.random.default_rng(42)
ref = make_cool(root / 'R.cool', rng)
c1 = make_cool(root / 'C1.cool', rng)
c2 = make_cool(root / 'C2.cool', rng)
c3 = make_cool(root / 'C3.cool', rng)
t1 = make_cool(root / 'T1.cool', rng, shift=0.8)
t2 = make_cool(root / 'T2.cool', rng, shift=0.8)

# 1. Three controls -> 3 control-control pairs -> median & range yardstick in facts.on_these_data
p3 = parameters('drf', resolution=BIN, reference_sample='R', control_samples=['C1', 'C2', 'C3'],
                chroms='all', block_bins=16, weight='NONE', distance_min=100000, distance_max=400000)
maps3 = [
    {'label': 'R', 'path': ref, 'group': 'Control'},
    {'label': 'C1', 'path': c1, 'group': 'Control'},
    {'label': 'C2', 'path': c2, 'group': 'Control'},
    {'label': 'C3', 'path': c3, 'group': 'Control'},
    {'label': 'T1', 'path': t1, 'group': 'Treated'},
    {'label': 'T2', 'path': t2, 'group': 'Treated'},
]
r3 = job(root / 'three_controls', 'drf.py', {'maps': maps3}, p3)
pairs3 = result_table(r3, 'pairs')
cc3 = pairs3[(pairs3.role_a == 'control') & (pairs3.role_b == 'control')]
assert len(cc3) == 3, cc3
f3 = r3['facts']
assert f3['n_control_pairs'] == 3, f3
assert abs(f3['control_pair_pearson_median'] - float(cc3.pearson.median())) < 1e-12
assert abs(f3['control_pair_pearson_min'] - float(cc3.pearson.min())) < 1e-12
assert abs(f3['control_pair_pearson_max'] - float(cc3.pearson.max())) < 1e-12
assert abs(f3['control_pair_spearman_median'] - float(cc3.spearman.median())) < 1e-12
lines3 = f3['on_these_data']
assert len(lines3) == 1, lines3
assert 'Control-control correlations (pairs.tsv, 3 pairs among 3 controls, under reference_sample=R)' in lines3[0], lines3[0]
assert 'Pearson r median' in lines3[0] and 'Spearman rho median' in lines3[0], lines3[0]
assert 'not built from control_samples' in lines3[0] and 'pooled from control_samples' in lines3[0], lines3[0]
assert 'shifts every pairwise' not in lines3[0] and 'floor' not in lines3[0], lines3[0]

# 2. Two controls -> 1 control-control pair -> names that pair directly
p2 = parameters('drf', resolution=BIN, reference_sample='R', control_samples=['C1', 'C2'],
                chroms='all', block_bins=16, weight='NONE', distance_min=100000, distance_max=400000)
maps2 = [m for m in maps3 if m['label'] != 'C3']
r2 = job(root / 'two_controls', 'drf.py', {'maps': maps2}, p2)
f2 = r2['facts']
assert f2['n_control_pairs'] == 1, f2
assert '1 pair: C1 ~ C2, under reference_sample=R' in f2['on_these_data'][0], f2['on_these_data']

# 3. Zero controls -> no control-control yardstick line
p0 = parameters('drf', resolution=BIN, reference_sample='R', control_samples=[],
                chroms='all', block_bins=16, weight='NONE', distance_min=100000, distance_max=400000)
maps0 = [m for m in maps3 if m['label'] in ('R', 'T1', 'T2')]
r0 = job(root / 'no_controls', 'drf.py', {'maps': maps0}, p0)
assert 'on_these_data' not in r0['facts'], r0['facts']
assert 'n_control_pairs' not in r0['facts'], r0['facts']
