"""The maps of contact_map, contact_map_ratio and contact_correlation_map (_maps.condition_maps) with equal_depth: a
condition's merged replicates are drawn per chromosome and rebalanced cis, so the merged sum is not balanced genome-wide
first (that fit is thrown away by the draw and was most of the time of a fine-bin call). The drawn maps, their weights
and the ratio table are the same as when the merged map was balanced first (the earlier path, made here by hand:
merged_map(balance=True), then equal_depth_maps); the merged map's balancing settings (the first member's, here not
cooler's defaults) reach the rebalance; maps.tsv says what was done."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import job, parameters, poisson_map
import _maps as M

root = Path(sys.argv[1])
rng = np.random.default_rng(7)
sizes = {'chr1': 40_000, 'chr2': 30_000}
members = []
for label, condition, depth in (('A1', 'A', 20), ('A2', 'A', 12), ('B1', 'B', 9), ('B2', 'B', 6)):
    clr = poisson_map(root / f'{label}.cool', sizes, lambda i, j, same: depth * (same * 3 + 0.2) / (1 + abs(j - i)), rng)
    # settings other than cooler's defaults, so a rebalance that lost them would give other weights
    cooler.balance_cooler(clr, store=True, mad_max=3, min_nnz=2, ignore_diags=1, max_iters=500)
    members.append({'label': label, 'group': condition, 'path': clr.uri})
params = parameters('contact_map_ratio', region='chr1:5000-35000', resolution=1000, values='oe', reference_condition='A',
                    equal_depth=True, figure=False)

# the earlier path by hand: each condition merged and balanced like its first member, then drawn and rebalanced cis
earlier = root / 'earlier'
earlier.mkdir()
maps = []
for k, condition in enumerate(('A', 'B')):
    group = [m for m in members if m['group'] == condition]
    uri, how, balance = M.merged_map(group, earlier / f'merged-{k}.cool')
    assert 'weight' in cooler.Cooler(uri).bins().columns
    maps.append(dict(label=f'merged_{condition}', condition=condition, members='', n_replicates=2, uri=uri, how=how,
                     weight='weight', balance=balance))
earlier_maps, earlier_draws = M.equal_depth_maps(maps, ['chr1'], 0, earlier)

# the path now
now = root / 'now'
now.mkdir()
job_now = {'inputs': {'maps': members}, 'tmp': str(now)}
now_maps, now_draws, *_ = M.condition_maps(job_now, now, params)
for k in range(2):
    merged = cooler.Cooler(str(now / f'merged-{k}.cool'))
    assert 'weight' not in merged.bins().columns, 'the merged sum is balanced although it is drawn and rebalanced'
assert now_draws == earlier_draws, (now_draws, earlier_draws)
for a, b in zip(earlier_maps, now_maps):
    ca, cb = cooler.Cooler(a['uri']), cooler.Cooler(b['uri'])
    assert ca.pixels()[:].equals(cb.pixels()[:])
    wa, wb = ca.bins()[:]['weight'].to_numpy(), cb.bins()[:]['weight'].to_numpy()
    assert np.array_equal(np.isnan(wa), np.isnan(wb)) and np.allclose(wa, wb, equal_nan=True, rtol=0, atol=0), (wa, wb)
    assert b['balance']['balance_params'] == {'mad_max': 3, 'min_nnz': 2, 'min_count': 0, 'ignore_diags': 1,
                                              'cis_only': True, 'tol': 1e-05}, b['balance']
    assert 'like' not in b['balance']
    assert b['how'] == ('merged from 2 replicates; drawn per chromosome to the lowest cis contacts among the maps, '
                        'rebalanced cis'), b['how']

# the recipe end to end: the same ratio table from either path (to summation order)
result = job(root / 'ratio', 'region_ratio.py', {'maps': members}, params)
ratios = pd.read_csv(root / 'ratio' / 'out' / 'ratios.tsv', sep='\t')
dense = {m['condition']: M.dense(cooler.Cooler(m['uri']), 'weight', *(M.region(params['region'], sizes),) * 2,
                                 M.map_expected(cooler.Cooler(m['uri']), ['chr1'], 'weight')[0])
         for m in earlier_maps}
expected = M.ratio_table(dense['B'], dense['A'], M.region(params['region'], sizes), M.region(params['region'], sizes),
                         1000, sizes, float(params['pseudocount']), int(params['median_filter']))
got, want = ratios['value'].to_numpy(), expected['value'].to_numpy()
assert len(got) == len(want) and np.allclose(got, want, equal_nan=True, rtol=0, atol=1e-12), \
    (len(got), len(want), np.nanmax(np.abs(got - want)) if len(got) == len(want) else None, ratios.head(), expected.head())
maps_table = pd.read_csv(root / 'ratio' / 'out' / 'maps.tsv', sep='\t')
assert not maps_table['how'].str.contains('rebalanced like them').any(), maps_table['how'].tolist()
print('equal depth: merged maps drawn without a genome-wide balance, same maps and ratios as before')

# units='samples' (each library its own unit): contact_map draws one map per library, its condition kept, while a
# ratio (libraries=False) still merges each condition
apart = root / 'apart'
apart.mkdir()
libraries = [dict(m, unit=m['label'], unit_basis=M.LIBRARY_UNITS) for m in members]
plain = dict(params, equal_depth=False)
maps_apart, *_ = M.condition_maps({'inputs': {'maps': libraries}, 'tmp': str(apart)}, apart, plain, libraries=True)
assert [(m['label'], m['condition'], m['n_replicates']) for m in maps_apart] == [
    ('A1', 'A', 1), ('A2', 'A', 1), ('B1', 'B', 1), ('B2', 'B', 1)], maps_apart
merged, *_ = M.condition_maps({'inputs': {'maps': libraries}, 'tmp': str(apart)}, apart, plain)
assert [m['label'] for m in merged] == ['merged_A', 'merged_B'], merged
print("units='samples': one map per library for contact_map; the ratio's conditions stay merged")
