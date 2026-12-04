"""region_pair_contacts: on a small two-chromosome map, cis O/E against the chromosome's own diagonal means and against
the means pooled over chromosomes, trans O/E against the chromosome pair's mean, the box's share of its own expected,
per_million over the whole map's balanced contacts (weight 1 here: the balanced values are the counts) and the flank
strength A / ((B + C) / 4), each computed by hand from the matrix. The corner blocks (oe_over_corners): each box widened
by its side within its chromosomes, without the rows and columns it takes, the pixels under ignore_diags and across the
diagonal left out, by hand for a box far from the diagonal, a trans box, a square on the diagonal and two boxes
within twice their side of it (n_corner_across_diagonal); a box left with no corner pixel by the diagonal is empty with
its reason (the reason function on such a row: off the chromosome ends the upper-right corner always stays). A weight marked
cis_only (cooler balance --cis-only) on uneven weights: per_million is each cis box's balanced values over the map's
balanced cis contacts, and the trans boxes have neither per_million nor oe, with the reason."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _fixture import job, parameters, poisson_map

root = Path(sys.argv[1])
BIN, N, MIN = 1_000, 30, 2
rng = np.random.default_rng(3)
clr = poisson_map(root / 'map.cool', {'chr1': N * BIN, 'chr2': N * BIN},
                  lambda i, j, same: np.where(same, 200 / (1 + j - i), 4), rng, weight=1.0)
uri = clr.uri
M = {c: clr.matrix(balance=False).fetch(c).astype(float) for c in ('chr1', 'chr2')}
exp = {c: np.array([np.diagonal(m, d).mean() for d in range(N)]) for c, m in M.items()}
pooled = np.array([(np.diagonal(M['chr1'], d).sum() + np.diagonal(M['chr2'], d).sum()) / (2 * (N - d)) for d in range(N)])
total = float(clr.pixels()[:]['count'].sum())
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


def corner_hand(c1, w1, c2, w2, mat, exp_at):
    """(O, E, pixels, across) of the corner blocks of a box (bins [a0, a1) x [b0, b1)) by hand."""
    a0, a1, b0, b1 = w1[0] // BIN, w1[1] // BIN, w2[0] // BIN, w2[1] // BIN
    o = e = 0.0
    n = across = 0
    for i in range(max(0, a0 - (a1 - a0)), min(N, a1 + (a1 - a0))):
        for j in range(max(0, b0 - (b1 - b0)), min(N, b1 + (b1 - b0))):
            if a0 <= i < a1 or b0 <= j < b1:
                continue
            if c1 == c2 and i > j:
                across += 1
                continue
            if c1 == c2 and abs(i - j) < MIN:
                continue
            o += mat[i, j]
            e += exp_at(i, j)
            n += 1
    return o, e, n, across


cis_at = lambda c: (lambda i, j: exp[c][abs(i - j)])
o, e, n, across = corner_hand('chr1', (0, 4000), 'chr1', (15000, 20000), M['chr1'], cis_at('chr1'))
assert across == 0 and t.loc['cis_pair', 'n_corner_pixels'] == n
close(t.loc['cis_pair', 'oe_over_corners'], t.loc['cis_pair', 'oe'] / (o / e), 'cis oe over corners')
o, e, n, across = corner_hand('chr1', (2000, 6000), 'chr2', (10000, 14000), trans, lambda i, j: trans.mean())
close(t.loc['trans_pair', 'oe_over_corners'], t.loc['trans_pair', 'oe'] / (o / e), 'trans oe over corners')
o, e, n, across = corner_hand('chr1', (12000, 15000), 'chr1', (12000, 15000), M['chr1'], cis_at('chr1'))
assert across > 0 and t.loc['blk:core', 'n_corner_across_diagonal'] == across, (across, t.loc['blk:core'])
close(t.loc['blk:core', 'oe_over_corners'], t.loc['blk:core', 'oe'] / (o / e), 'diagonal box oe over corners')
# near the diagonal: a box 3 bins wide 1 bin off the diagonal and one 2 bins wide touching it lose the lower-left
# corner across the diagonal and keep the others
pd.DataFrame({'chrom1': ['chr1', 'chr1'], 'start1': [5000, 20000], 'end1': [8000, 22000], 'chrom2': ['chr1', 'chr1'],
              'start2': [9000, 22000], 'end2': [12000, 24000], 'name': ['near', 'touching'], 'class': ['near', 'touching']}
             ).to_csv(root / 'near.bedpe', sep='\t', index=False)
rn = job(root / 'corners', 'region_pairs.py', {'map': uri, 'pairs': str(root / 'near.bedpe')},
         parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN))
tn = pd.read_csv(rn['tables']['pairs'], sep='\t', keep_default_na=False).set_index('class')
o, e, n, across = corner_hand('chr1', (5000, 8000), 'chr1', (9000, 12000), M['chr1'], cis_at('chr1'))
assert across > 0 and n > 0 and tn.loc['near', 'n_corner_across_diagonal'] == across and tn.loc['near', 'n_corner_pixels'] == n
close(float(tn.loc['near', 'oe_over_corners']), float(tn.loc['near', 'oe']) / (o / e), 'near-diagonal oe over corners')
o, e, n, across = corner_hand('chr1', (20000, 22000), 'chr1', (22000, 24000), M['chr1'], cis_at('chr1'))
assert n > 0 and across > 0 and tn.loc['touching', 'n_corner_across_diagonal'] == across, tn.loc['touching']
close(float(tn.loc['touching', 'oe_over_corners']), float(tn.loc['touching', 'oe']) / (o / e), 'touching oe over corners')
from region_pairs import why_empty                                   # noqa: E402
gone = why_empty(pd.DataFrame({'n_pixels': [4, 4], 'contact': ['cis', 'cis'], 'n_corner_pixels': [0, 0],
                               'n_corner_across_diagonal': [3, 0]}))
assert list(gone.oe_over_corners_why_empty) == ['the box lies within twice its side of the diagonal',
                                                "no finite pixel in the corner blocks (masked bins, the chromosome's end)"]
assert any(x.startswith('corner blocks across the diagonal') and 'near ' in x for x in rn['facts']['on_these_data'])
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
# flank_strength_median, a fork of oe by background: a value on the across_flanks row, and no reason there
assert np.isfinite(classes.loc['blk:across_flanks', 'flank_strength_median'])
assert not isinstance(classes.loc['blk:across_flanks', 'flank_strength_why_empty'], str)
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
# flanks_by_width (across flank_bp): half (whole bins), own and double width; the own width's rows are the classes rows,
# the double width's rows equal a call made at that width; at half width the 2-bin flank squares hold only ignored
# diagonals, so the flank strength is empty with its reason (not infinite)
fw = pd.read_csv(r['tables']['flanks_by_width'], sep='\t', keep_default_na=False).set_index(['flank_bp', 'class', 'contact'])
assert sorted(set(fw.index.get_level_values(0))) == [2000, 4000, 8000], fw.index
wide = job(root / 'wide_flanks', 'region_pairs.py', {'map': uri, 'flanked': {'blk': str(root / 'blocks.bed')}},
           parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, flank_bp=8000))
wide = pd.read_csv(wide['tables']['classes'], sep='\t').set_index(['class', 'contact'])
for cls in ('blk:across_flanks', 'blk:left_flank', 'blk:core'):
    for col in ('oe', 'per_million'):
        close(float(fw.loc[(4000, cls, 'cis'), col]), own.loc[(cls, 'cis'), col], f'{cls} {col} at the own flank width')
        close(float(fw.loc[(8000, cls, 'cis'), col]), wide.loc[(cls, 'cis'), col], f'{cls} {col} at double flank width')
close(float(fw.loc[(4000, 'blk:across_flanks', 'cis'), 'flank_strength_median']),
      own.loc[('blk:across_flanks', 'cis'), 'flank_strength_median'], 'flank strength at the own flank width')
half = fw.loc[(2000, 'blk:across_flanks', 'cis')]
assert half.flank_strength_median == '' and 'B + C = 0' in half.flank_strength_why_empty, half
# the basis sentences of the Result lines: each flanked class's interval length with each width as a multiple of it
# (blk is 3 kb: 2, 4 and 8 kb flanks are 0.67x, 1.3x, 2.7x), and the cis self shares with the reading each class takes
fb = r['facts']['on_these_data'][1]
assert 'blk intervals median 3 kb (1 intervals)' in fb and '4 kb 1.3x (main)' in fb and '8 kb 2.7x' in fb, fb
sb = r['facts']['on_these_data'][0]
assert sb.startswith('expected_self_share: chromosome_ends') and 'per_million is the reading' in sb, sb
# no sentence where no cis class is most of its own expected: oe is then the reading and the sentence changes nothing
from region_pairs import self_share_basis
low = pd.DataFrame({'class': ['a', 'b'], 'contact': ['cis', 'cis'], 'expected_self_share': [0.03, 0.2]})
assert self_share_basis(low) == '' and self_share_basis(low.assign(expected_self_share=[0.03, 0.8])).startswith('expected_self_share: b 0.80')
# ends_by_side: the between-chromosome end class pooled (all) and per end combination, from the same pair rows; the
# combinations partition the pairs and their summed observed and expected give back the pooled oe
side = pd.read_csv(r['tables']['ends_by_side'], sep='\t').set_index('end_sides')
assert set(side.index) == {'all', 'left_left', 'left_right', 'right_right'}, side.index
assert side.loc[['left_left', 'left_right', 'right_right'], 'n_pairs'].sum() == side.loc['all', 'n_pairs']
ep = pd.read_csv(r['tables']['pairs'], sep='\t').query("`class` == 'chromosome_ends_trans'")
ll = ep[ep.name.str.count(':left') == 2]
close(side.loc['left_left', 'oe'], ll.observed.sum() / ll.expected.sum(), 'left_left oe')
# masked_share: pixels with no balancing weight over the box's pixels past ignore_diags; a sentence only past the cut
cl = pd.read_csv(r['tables']['classes'], sep='\t')
assert cl.masked_share.between(0, 1).all(), cl.masked_share
from region_pairs import masked_basis
mb = pd.DataFrame({'class': ['core', 'arm'], 'contact': ['cis', 'cis'], 'masked_share': [0.6, 0.1]})
assert masked_basis(mb).startswith('masked pixels: core (cis) 60%') and 'arm' not in masked_basis(mb)
assert masked_basis(mb.assign(masked_share=[0.2, 0.1])) == ''
# mask (common_mask's masked_bins.tsv): every box read again with the mask's bins left out too, against the same
# expected of this map. By hand: the cis box without those rows and columns over its expected there; the trans box over
# the chromosome pair's mean times the pixels left. The own-pixel reading stays as without a mask.
pd.DataFrame({'chrom': ['chr1', 'chr1', 'chr2'], 'start': [3000, 16000, 11000], 'end': [4000, 17000, 12000]}
             ).to_csv(root / 'mask.tsv', sep='\t', index=False)
r2 = job(root / 'masked', 'region_pairs.py', {'map': uri, 'pairs': str(root / 'pairs.bedpe'), 'mask': str(root / 'mask.tsv')},
         parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN))
c2 = pd.read_csv(r2['tables']['classes'], sep='\t').set_index('class')
i, j = np.arange(0, 4), np.arange(15, 20)
d = np.abs(i[:, None] - j[None, :])
keep = (d >= MIN) & (i[:, None] != 3) & (j[None, :] != 16)
sub = M['chr1'][np.ix_(i, j)]
close(c2.loc['cis_pair', 'oe_common_mask'], sub[keep].sum() / exp['chr1'][d][keep].sum(), 'cis oe under the mask')
close(c2.loc['cis_pair', 'oe'], t.loc['cis_pair', 'oe'], 'cis oe on the own pixels, as with no mask')
close(c2.loc['cis_pair', 'masked_share_common_mask'], 1 - keep.sum() / (d >= MIN).sum(), 'masked share under the mask')
tsub = trans[2:6, 10:14]
tkeep = np.ones_like(tsub, bool)
tkeep[1, :] = False   # chr1 bin 3
tkeep[:, 1] = False   # chr2 bin 11
close(c2.loc['trans_pair', 'oe_common_mask'], tsub[tkeep].sum() / (trans.mean() * tkeep.sum()), 'trans oe under the mask')
bm = pd.read_csv(r2['tables']['by_mask'], sep='\t')
assert set(bm['mask']) == {'each', 'common'} and bm.columns[0] == 'mask', bm
close(bm[bm['mask'].eq('common') & bm['class'].eq('cis_pair')].oe.iloc[0], c2.loc['cis_pair', 'oe_common_mask'], 'by_mask')
od = r2['facts']['on_these_data'][0]
assert od.startswith('mask given (3 bins)') and 'cis_pair (cis): masked 0% own' in od and 'give the change under both' in od, od
assert 'by_mask' not in r['tables'] and 'oe_common_mask' not in own.columns
pd.DataFrame({'chrom': ['chr1'], 'start': [0], 'end': [2000]}).to_csv(root / 'mask2.tsv', sep='\t', index=False)
try:
    job(root / 'masked2', 'region_pairs.py', {'map': uri, 'pairs': str(root / 'pairs.bedpe'), 'mask': str(root / 'mask2.tsv')},
        parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN))
    raise AssertionError('a mask on another bin grid was read')
except ValueError as exc:
    assert 'common_mask at resolution=1000' in str(exc), exc
# a cis-only weight on uneven weights: per_million over the balanced cis total; the trans boxes empty with the reason
from _fixture import set_attrs                                       # noqa: E402
wts = rng.uniform(0.6, 1.4, 2 * N)
cc = poisson_map(root / 'cisonly.cool', {'chr1': N * BIN, 'chr2': N * BIN},
                 lambda i, j, same: np.where(same, 200 / (1 + j - i), 4), rng, weight=wts)
set_attrs(cc, cis_only=True)
rc = job(root / 'cis-only-weight', 'region_pairs.py', {'map': cc.uri, 'pairs': str(root / 'pairs.bedpe')},
         parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN))
tc = pd.read_csv(rc['tables']['pairs'], sep='\t', keep_default_na=False).set_index('class')
B = cc.matrix(balance=True)
cis_total = sum(np.nansum(np.triu(B.fetch(c))) for c in ('chr1', 'chr2'))
i, j = np.arange(0, 4), np.arange(15, 20)
box = B.fetch('chr1')[np.ix_(i, j)]
close(float(tc.loc['cis_pair', 'per_million']), np.nansum(box[np.abs(i[:, None] - j[None, :]) >= MIN]) / cis_total * 1e6,
      'cis per_million over the balanced cis total')
assert rc['facts']['per_million_scope'] == 'cis' and np.isclose(rc['facts']['per_million_total'], cis_total, rtol=1e-9)
for col in ('per_million', 'oe', 'oe_over_corners'):
    assert tc.loc['trans_pair', col] == '', (col, tc.loc['trans_pair'])
    assert tc.loc['trans_pair', f'{col}_why_empty'].startswith('the weight balances cis only'), col
assert any(x.startswith('per_million reads each box') for x in rc['facts']['on_these_data']), rc['facts']['on_these_data']
assert r['facts']['per_million_scope'] == 'cis_trans' and np.isclose(r['facts']['per_million_total'], total)
assert r['facts']['per_million_scope_why'].startswith("the weight 'weight' was fitted genome-wide"), r['facts']
assert rc['facts']['per_million_scope_why'].startswith("the weight 'weight' was fitted per chromosome"), rc['facts']

# balance_scope=cis-only (hicrun sets it for every map of a call when one map has only cis-only weights, and hands each
# map with per-chromosome weights): the cis-only map reads as before, every per_million over its cis total, with why; a
# map handed with genome-wide weights is refused, so a call never mixes a cis total with a cis + trans one
forced = job(root / 'scope-forced', 'region_pairs.py', {'map': cc.uri, 'pairs': str(root / 'pairs.bedpe')},
             parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, balance_scope='cis-only'))
tf = pd.read_csv(forced['tables']['pairs'], sep='\t', keep_default_na=False).set_index('class')
assert tf.equals(tc), (tf, tc)
assert forced['facts']['per_million_scope'] == 'cis' and forced['facts']['per_million_total'] == rc['facts']['per_million_total']
assert forced['facts']['per_million_scope_why'].startswith('balance_scope=cis-only'), forced['facts']
try:
    job(root / 'scope-refused', 'region_pairs.py', {'map': uri, 'pairs': str(root / 'pairs.bedpe')},
        parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, balance_scope='cis-only'))
    raise AssertionError('balance_scope=cis-only on genome-wide weights must refuse')
except ValueError as e:
    assert 'balance_scope=cis-only reads per-chromosome weights' in str(e), e

# a divisive weight column (KR, VC, VC_SQRT: cooler's matrix(balance=) divides by it): the balanced total reads it as
# the pixels are read (count / (KR_i KR_j)), not multiplied (with KR = 2 everywhere, 1/16 of the multiplied total);
# cooltools reads multiplicative weights only, so a call with weight=KR is refused before any reading
import cooler                                                        # noqa: E402
import h5py                                                          # noqa: E402
from _hic import balanced_total                                      # noqa: E402
kr = poisson_map(root / 'kr.cool', {'chr1': N * BIN, 'chr2': N * BIN},
                 lambda i, j, same: np.where(same, 200 / (1 + j - i), 4), rng, weight=1.0)
with h5py.File(kr.filename, 'r+') as h5:
    h5[kr.root]['bins'].create_dataset('KR', data=np.full(2 * N, 2.0))
kr = cooler.Cooler(kr.uri)
counted = float(kr.pixels()[:]['count'].sum())
read = np.nansum(np.triu(kr.matrix(balance='KR')[:]))
assert np.isclose(read, counted / 4) and np.isclose(balanced_total(kr, ['chr1', 'chr2'], 'KR', 'cis_trans'), read), \
    (read, counted)
assert np.isclose(balanced_total(kr, ['chr1', 'chr2'], 'weight', 'cis_trans'), counted)
try:
    job(root / 'kr', 'region_pairs.py', {'map': kr.uri, 'pairs': str(root / 'pairs.bedpe')},
        parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, weight='KR'))
    raise AssertionError('weight=KR must refuse (cooltools reads multiplicative weights only)')
except KeyError as e:
    assert 'divisive' in str(e), e
print('region_pair_contacts checks pass')
