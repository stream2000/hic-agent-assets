"""loop_strength with classes: by_set.tsv holds the whole set and the classes (each caller's rows are left to a call
without classes); every row carries the chromosome-block interval of center_oe, and a class its center_oe over every
loop's (center_oe_over_all) with an interval from the same draws, equal to the hand computation from values.tsv with
_stats.block_interval. The class line under the main reading puts a weak class below every loop and a strong one above
it in each map, then the classes' order: map A (both classes boosted) keeps weak < strong, map B (the weak class
boosted, the strong one not) reverses it."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import RECIPES, job, parameters

sys.path.insert(0, str(RECIPES))
from _stats import block_interval  # noqa: E402

root = Path(sys.argv[1])
BIN, N, FLANK = 1_000, 60, 3_000
CHROMS = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5']
chroms = pd.Series({c: N * BIN for c in CHROMS})
# per chromosome: two weak-class loops and two strong-class loops (bins); every loop 12-20 bins long
WEAK = [(8, 20), (30, 44)]
STRONG = [(14, 28), (36, 52)]


def make(path, boost, seed):
    r = np.random.default_rng(seed)
    bins = cooler.binnify(chroms, BIN)
    bins['weight'] = r.uniform(0.8, 1.2, len(bins))
    px = {}
    for k in range(len(CHROMS)):
        o = k * N
        for i in range(N):
            for j in range(i, N):
                px[(o + i, o + j)] = 300 / (1 + j - i)
        for cls, loops in (('weak', WEAK), ('strong', STRONG)):
            for a, b in loops:
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        px[(o + a + di, o + b + dj)] *= boost[cls]
    t = pd.DataFrame([(i, j, int(r.poisson(lam))) for (i, j), lam in px.items()], columns=['bin1_id', 'bin2_id', 'count'])
    cooler.create_cooler(str(path), bins, t[t['count'] > 0])
    return str(path)


maps = [{'label': 'A', 'path': make(root / 'a.cool', {'weak': 1.6, 'strong': 6.0}, 1), 'group': 'a'},
        {'label': 'B', 'path': make(root / 'b.cool', {'weak': 4.0, 'strong': 1.2}, 2), 'group': 'b'}]


def bedpe(loops):
    return pd.DataFrame([(c, a * BIN, (a + 1) * BIN, c, b * BIN, (b + 1) * BIN) for c in CHROMS for a, b in loops],
                        columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'])


weak, strong = bedpe(WEAK), bedpe(STRONG)
every = pd.concat([weak, strong], ignore_index=True)
# a loops table that names its callers (as reference_loops writes): without classes by_set reads each caller's loops
every.assign(samples=['A'] * len(weak) + ['A,B'] * len(strong)).to_csv(root / 'loops.tsv', sep='\t', index=False)
weak.to_csv(root / 'weak.bedpe', sep='\t', index=False)
strong.to_csv(root / 'strong.bedpe', sep='\t', index=False)
params = parameters('loop_strength', resolution=BIN, chroms=CHROMS, flank=FLANK, min_distance=5_000,
                    max_distance=30_000, shift_controls=0, backgrounds=[])

plain = job(root / 'plain', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'loops.tsv')}, params)
b0 = pd.read_csv(plain['tables']['by_set'], sep='\t')
assert set(b0.loop_set) == {'all', 'A', 'B'}, b0            # callers without classes
assert {'center_oe_block_low', 'center_oe_block_high'} <= set(b0.columns), b0.columns

res = job(root / 'cls', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'loops.tsv'),
                                              'classes': {'weak': str(root / 'weak.bedpe'),
                                                          'strong': str(root / 'strong.bedpe')}}, params)
b = pd.read_csv(res['tables']['by_set'], sep='\t')
assert set(b.loop_set) == {'all', 'weak', 'strong'}, b        # with classes: no caller rows
v = pd.read_csv(res['tables']['values'], sep='\t')
loops = pd.read_csv(res['tables']['loops'], sep='\t')
chrom_of = dict(zip(loops.feature_id, loops.chrom1))
v['chrom'] = v.feature_id.map(chrom_of)
v['cls'] = v.classes.fillna('')
summary = pd.read_csv(res['tables']['summary'], sep='\t').set_index('sample')


def sums(smp, cls=None):
    g = v[(v['sample'] == smp) & v.center_oe.notna()]
    if cls:
        g = g[g.cls == cls]
    return g.groupby('chrom')[['center_obs', 'center_exp']].sum()


for smp in ('A', 'B'):
    row_all = b[(b.loop_set == 'all') & (b['sample'] == smp)].iloc[0]
    assert np.isclose(row_all.center_oe, summary.loc[smp, 'center_oe'], rtol=1e-12)
    iv = block_interval(sums(smp).values, lambda t: t[:, 0] / t[:, 1])
    assert np.isclose(row_all.center_oe_block_low, iv['low']) and np.isclose(row_all.center_oe_block_high, iv['high'])
    for cls in ('weak', 'strong'):
        row = b[(b.loop_set == cls) & (b['sample'] == smp)].iloc[0]
        both = pd.concat([sums(smp, cls), sums(smp)], axis=1).fillna(0.0)
        iv = block_interval(both.values, lambda t: (t[:, 0] / t[:, 1]) / (t[:, 2] / t[:, 3]))
        assert np.isclose(row.center_oe_over_all, row.center_oe / row_all.center_oe, rtol=1e-9), (smp, cls)
        assert np.isclose(row.center_oe_over_all, iv['estimate'], rtol=1e-9)
        assert np.isclose(row.center_oe_over_all_block_low, iv['low']), (smp, cls)
        assert np.isclose(row.center_oe_over_all_block_high, iv['high']), (smp, cls)
        assert row.center_oe_block_low <= row.center_oe <= row.center_oe_block_high

ra = b.set_index(['loop_set', 'sample'])
assert ra.loc[('weak', 'A'), 'center_oe_over_all_block_high'] < 1 < ra.loc[('strong', 'A'), 'center_oe_over_all_block_low']
assert ra.loc[('strong', 'B'), 'center_oe_over_all_block_high'] < 1 < ra.loc[('weak', 'B'), 'center_oe_over_all_block_low']
line = res['facts']['on_these_data'][0]          # with classes, the class line is the first under the main reading
assert line.startswith('where each class sat'), res['facts']['on_these_data']
a_part = line.split('A (every loop')[1].split('; B (')[0]
assert 'below every loop: weak' in a_part and 'above every loop: strong' in a_part, line
b_part = line.split('B (every loop')[1]
assert 'below every loop: strong' in b_part and 'above every loop: weak' in b_part, line
assert 'weak < strong in A' in line and 'strong < weak in B' in line, line
assert 'set of weaker loops' in line and 'Give it in the answer' in line, line
print('ok loop_strength classes: intervals by hand, below / above, order per map')
