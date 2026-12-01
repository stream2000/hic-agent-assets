"""common_mask: on three small maps with different bins lacking a balancing weight, the union of the masked bins and,
per map, its own share, the common share and the share of its read bins the union takes away, each counted by hand;
maps on different bin grids are refused."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN, N = 1_000, 20
MASKED = {'a': [2, 3], 'b': [3, 25], 'c': []}


def make(name, masked, bin_size=BIN):
    bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), bin_size)
    bins['weight'] = 1.0
    bins.loc[masked, 'weight'] = np.nan
    px = pd.DataFrame({'bin1_id': np.arange(len(bins)), 'bin2_id': np.arange(len(bins)), 'count': 5})
    uri = str(root / f'{name}.cool')
    cooler.create_cooler(uri, bins, px)
    return uri


maps = [{'label': k, 'path': make(k, v), 'group': 'wt' if k != 'c' else 'mut'} for k, v in MASKED.items()]
r = job(root / 'job', 'common_mask.py', {'maps': maps}, parameters('common_mask', resolution=BIN, chroms='all'))
mb = pd.read_csv(r['tables']['masked_bins'], sep='\t')
assert list(zip(mb.chrom, mb.start)) == [('chr1', 2000), ('chr1', 3000), ('chr2', 5000)], mb
assert list(mb.n_maps_masked) == [1, 2, 1] and mb.maps_masked.iloc[1] == 'a,b', mb
s = pd.read_csv(r['tables']['summary'], sep='\t').set_index('sample')
n = 2 * N
for k, own in MASKED.items():
    assert s.loc[k, 'masked_own'] == len(own) and s.loc[k, 'masked_common'] == 3, s
    assert np.isclose(s.loc[k, 'added_share'], (3 - len(own)) / (n - len(own))), (k, s.loc[k])
od = r['facts']['on_these_data'][0]
assert od.startswith('3 of 40 bins have no weight in at least one map') and 'takes most from c' in od, od
# the same bins read by region_pairs: its mask input takes this file as it is
assert set(mb.columns[:3]) == {'chrom', 'start', 'end'}
other = [{'label': 'd', 'path': make('d', [], 2 * BIN), 'group': 'wt'}]
try:
    job(root / 'bad', 'common_mask.py', {'maps': maps[:1] + other}, parameters('common_mask', chroms='all'))
    raise AssertionError('maps on two bin grids were read')
except ValueError as exc:
    assert 'one bin table is needed' in str(exc), exc
# weight NONE (maps stored already normalized, no weight column): a bin is masked where its row has no finite non-zero
# value; a bin reached only from another bin's row (bin2 side) is read
EMPTY = {'e': [4, 30], 'f': [4, 11]}


def bare(name, empty):
    bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
    ids = [i for i in range(len(bins)) if i not in empty]
    px = pd.DataFrame({'bin1_id': ids, 'bin2_id': ids, 'count': 2.5})
    if name == 'f':   # bin 30 has only an off-diagonal pixel from bin 29; bin 11 a stored zero
        px = pd.concat([px[px.bin1_id != 30], pd.DataFrame({'bin1_id': [29, 11], 'bin2_id': [30, 11], 'count': [1.0, 0.0]})])
        px = px.sort_values(['bin1_id', 'bin2_id'])
    uri = str(root / f'{name}.cool')
    cooler.create_cooler(uri, bins, px, dtypes={'count': float})
    return uri


nw = [{'label': k, 'path': bare(k, v), 'group': k} for k, v in EMPTY.items()]
try:
    job(root / 'noweight', 'common_mask.py', {'maps': nw}, parameters('common_mask', resolution=BIN, chroms='all'))
    raise AssertionError('maps with no weight column were read with weight')
except ValueError as exc:
    assert 'weight=NONE' in str(exc), exc
r = job(root / 'none', 'common_mask.py', {'maps': nw}, parameters('common_mask', resolution=BIN, chroms='all', weight='NONE'))
mb = pd.read_csv(r['tables']['masked_bins'], sep='\t')
assert list(zip(mb.chrom, mb.start, mb.maps_masked)) == [('chr1', 4000, 'e,f'), ('chr1', 11000, 'f'), ('chr2', 10000, 'e')], mb
assert r['facts']['weight'] == 'NONE' and r['facts']['on_these_data'][0].startswith('3 of 40 bins have no contact'), r['facts']
print('common_mask checks pass')
