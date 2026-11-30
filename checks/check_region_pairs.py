"""region_pair_contacts: on a small two-chromosome map, cis O/E against the chromosome's own diagonal means and against
the means pooled over chromosomes, trans O/E against the chromosome pair's mean, the box's share of its own expected,
per_million over the whole map and the flank strength A / ((B + C) / 4), each computed by hand from the matrix."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN, N, MIN = 1_000, 30, 2
rng = np.random.default_rng(3)
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
bins['weight'] = 1.0
px = [(i, j, int(rng.poisson(200 / (1 + abs(i - j)) if (i < N) == (j < N) else 4)))
      for i in range(2 * N) for j in range(i, 2 * N)]
px = pd.DataFrame(px, columns=['bin1_id', 'bin2_id', 'count'])
px = px[px['count'] > 0]
uri = str(root / 'map.cool')
cooler.create_cooler(uri, bins, px)
clr = cooler.Cooler(uri)
M = {c: clr.matrix(balance=False).fetch(c).astype(float) for c in ('chr1', 'chr2')}
exp = {c: np.array([np.diagonal(m, d).mean() for d in range(N)]) for c, m in M.items()}
pooled = np.array([(np.diagonal(M['chr1'], d).sum() + np.diagonal(M['chr2'], d).sum()) / (2 * (N - d)) for d in range(N)])
total = float(px['count'].sum())
trans = clr.matrix(balance=False).fetch('chr1', 'chr2').astype(float)


def cis_box(c, w1, w2):
    i, j = np.arange(w1[0] // BIN, w1[1] // BIN), np.arange(w2[0] // BIN, w2[1] // BIN)
    d = np.abs(i[:, None] - j[None, :])
    keep = d >= MIN
    sub = M[c][np.ix_(i, j)]
    own = np.bincount(d[keep], weights=sub[keep], minlength=N) / np.where((np.arange(N) > 0) & (w1 == w2), 2, 1)
    expd = exp[c][d][keep].sum()
    return dict(observed=sub[keep].sum(), oe=sub[keep].sum() / expd, oe_pooled=sub[keep].sum() / pooled[d][keep].sum(),
                expected_self_share=(own / (N - np.arange(N)))[d[keep]].sum() / expd,
                per_million=sub[keep].sum() / total * 1e6)


pd.DataFrame({'chrom1': ['chr1', 'chr1'], 'start1': [0, 2000], 'end1': [4000, 6000], 'chrom2': ['chr1', 'chr2'],
              'start2': [15000, 10000], 'end2': [20000, 14000], 'name': ['near', 'across'], 'class': ['cis_pair', 'trans_pair']}
             ).to_csv(root / 'pairs.bedpe', sep='\t', index=False)
pd.DataFrame({'chrom': ['chr1'], 'start': [12000], 'end': [15000], 'name': ['blk']}).to_csv(root / 'blocks.bed', sep='\t',
                                                                                         index=False, header=False)
p = parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, flank_bp=4000, ends_bp=5000)
r = job(root / 'job', 'region_pairs.py', {'map': uri, 'pairs': str(root / 'pairs.bedpe'),
                                          'flanked': {'blk': str(root / 'blocks.bed')}}, p)
t = pd.read_csv(r['tables']['pairs'], sep='\t').set_index('class')


def close(got, want, what):
    assert np.isclose(got, want, rtol=1e-9), (what, got, want)


want = cis_box('chr1', (0, 4000), (15000, 20000))
for k, v in want.items():
    close(t.loc['cis_pair', k], v, ('cis_pair', k))
sub = trans[2:6, 10:14]
close(t.loc['trans_pair', 'oe'], sub.sum() / (trans.mean() * sub.size), 'trans oe')
close(t.loc['trans_pair', 'expected_self_share'], sub.sum() / trans.sum(), 'trans self share')
close(t.loc['trans_pair', 'per_million'], sub.sum() / total * 1e6, 'trans per_million')
ends = t[t.index == 'chromosome_ends'].set_index('name')
for c in ('chr1', 'chr2'):
    want = cis_box(c, (0, 5000), (N * BIN - 5000, N * BIN))
    for k in ('oe', 'oe_pooled', 'expected_self_share', 'per_million'):
        close(ends.loc[c, k], want[k], (c, 'ends', k))
assert (t.index == 'chromosome_ends_trans').sum() == 4
A = cis_box('chr1', (8000, 12000), (15000, 19000))['observed']
B = cis_box('chr1', (8000, 12000), (8000, 12000))['observed']
C = cis_box('chr1', (15000, 19000), (15000, 19000))['observed']
close(t.loc['blk:across_flanks', 'flank_strength'], A / ((B + C) / 4), 'flank strength')
flanks = pd.read_csv(r['tables']['flanks'], sep='\t')
close(flanks.flank_strength.iloc[0], A / ((B + C) / 4), 'flanks table')
classes = pd.read_csv(r['tables']['classes'], sep='\t').set_index('class')
assert classes.loc['chromosome_ends', 'expected_self_share'] > 0.5 > classes.loc['cis_pair', 'expected_self_share']
assert any('per_million' in n for n in r['notes']), r['notes']
# cells empty by definition say why: oe_pooled on trans rows; nothing on cis rows with pixels
reason = pd.read_csv(r['tables']['classes'], sep='\t', keep_default_na=False).set_index(['class', 'contact'])
assert reason.loc[('trans_pair', 'trans'), 'oe_pooled'] == '' and 'trans' in reason.loc[('trans_pair', 'trans'), 'oe_pooled_why_empty']
assert reason.loc[('cis_pair', 'cis'), 'oe_pooled_why_empty'] == '' and reason.loc[('cis_pair', 'cis'), 'oe_why_empty'] == ''
# ends_by_width (across ends_bp): half, own and double width; the own width's rows are the classes rows, and the
# double width's rows equal a call made at that width
w = pd.read_csv(r['tables']['ends_by_width'], sep='\t').set_index(['ends_bp', 'class', 'contact'])
assert sorted(set(w.index.get_level_values(0))) == [2000, 5000, 10000], w.index
own = pd.read_csv(r['tables']['classes'], sep='\t').set_index(['class', 'contact'])
wide = job(root / 'wide', 'region_pairs.py', {'map': uri},
           parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, ends_bp=10000))
wide = pd.read_csv(wide['tables']['classes'], sep='\t').set_index(['class', 'contact'])
for (cls, contact) in [('chromosome_ends', 'cis'), ('chromosome_ends_trans', 'trans')]:
    for col in ('oe', 'per_million', 'expected_self_share'):
        close(w.loc[(5000, cls, contact), col], own.loc[(cls, contact), col], f'{cls} {col} at the own width')
        close(w.loc[(10000, cls, contact), col], wide.loc[(cls, contact), col], f'{cls} {col} at double width')
print('region_pair_contacts checks pass')
