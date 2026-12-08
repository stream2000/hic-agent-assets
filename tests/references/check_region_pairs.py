"""Direct cooler matrix checks for named rectangles, corners, masks, and cis-only totals."""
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
total = sum(np.triu(m, k=MIN).sum() for m in M.values())
trans = clr.matrix(balance=False).fetch('chr1', 'chr2').astype(float)
total += trans.sum()


def cis_box(c, w1, w2):
    i, j = np.arange(w1[0] // BIN, w1[1] // BIN), np.arange(w2[0] // BIN, w2[1] // BIN)
    d = np.abs(i[:, None] - j[None, :])
    keep = d >= MIN
    sub = M[c][np.ix_(i, j)]
    expd = exp[c][d][keep].sum()
    stored = {tuple(sorted((a, b))) for a in i for b in j if abs(a - b) >= MIN}
    return dict(observed=sub[keep].sum(), oe=sub[keep].sum() / expd,
                per_million=sum(M[c][a, b] for a, b in stored) / total * 1e6,
                expected_per_million=sum(exp[c][b - a] for a, b in stored) / total * 1e6)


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
boxes = [(2, 9, 2, 9), (4, 11, 1, 8), (16, 21, 1, 5)]
pd.DataFrame([('chr1', a * BIN, b * BIN, 'chr1', c * BIN, d * BIN, name, 'shared')
              for name, (a, b, c, d) in enumerate(boxes)],
             columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2', 'name', 'class']
             ).to_csv(root / 'shares.bedpe', sep='\t', index=False)
shares = job(root / 'shares', 'region_pairs.py', {'map': uri, 'pairs': str(root / 'shares.bedpe')}, p)
pair_shares = pd.read_csv(shares['tables']['pairs'], sep='\t')
pair_shares = pair_shares[pair_shares['class'].eq('shared')].set_index('name')
class_share = pd.read_csv(shares['tables']['classes'], sep='\t').set_index('class').loc['shared']
for name, (a, b, c, d) in enumerate(boxes):
    for column, expected in cis_box('chr1', (a * BIN, b * BIN), (c * BIN, d * BIN)).items():
        close(pair_shares.loc[str(name), column], expected, (name, column))
for column in ('per_million', 'expected_per_million'):
    close(class_share[column], pair_shares[column].sum(), ('shared', column))
close(class_share.observed_per_million_readable, pair_shares.per_million.sum(), 'shared readable')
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
close(t.loc['trans_pair', 'per_million'], sub.sum() / total * 1e6, 'trans per_million')
ends = t[t.index == 'chromosome_ends'].set_index('name')
for c, other in [('chr1', 'chr2'), ('chr2', 'chr1')]:
    d = np.abs(np.arange(5)[:, None] - np.arange(N - 5, N)[None, :])
    want = t.loc['chromosome_ends'].set_index('name').loc[c]
    assert want.expected_source == 'other_chromosomes'
    close(want.oe, M[c][:5, -5:].sum() / exp[other][d].sum(), f'{c} end O/E')
assert (t.index == 'chromosome_ends_trans').sum() == 4
A = cis_box('chr1', (8000, 12000), (15000, 19000))['observed']
B = cis_box('chr1', (8000, 12000), (8000, 12000))['observed']
C = cis_box('chr1', (15000, 19000), (15000, 19000))['observed']
close(t.loc['blk:across_flanks', 'flank_strength'], A / ((B + C) / 4), 'flank strength')
# ends_by_width (across ends_bp): half, own and double width; the own width's rows are the classes rows, and the
# double width's rows equal a call made at that width
w = pd.read_csv(r['tables']['ends_by_width'], sep='\t').set_index(['ends_bp', 'class', 'contact'])
assert sorted(set(w.index.get_level_values(0))) == [2000, 5000, 10000], w.index
own = pd.read_csv(r['tables']['classes'], sep='\t').set_index(['class', 'contact'])
wide = job(root / 'wide', 'region_pairs.py', {'map': uri},
           parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, ends_bp=10000))
wide = pd.read_csv(wide['tables']['classes'], sep='\t').set_index(['class', 'contact'])
for (cls, contact) in [('chromosome_ends', 'cis'), ('chromosome_ends_trans', 'trans')]:
    for col in ('oe', 'per_million'):
        close(w.loc[(5000, cls, contact), col], own.loc[(cls, contact), col], f'{cls} {col} at the own width')
        got, want = w.loc[(10000, cls, contact), col], wide.loc[(cls, contact), col]
        assert np.isclose(got, want, equal_nan=True), (got, want)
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
(root / 'edge_flank.bed').write_text('chr1\t1000\t5000\tedge\n')
edge = job(root / 'edge_flank', 'region_pairs.py',
           {'map': uri, 'flanked': {'edge': str(root / 'edge_flank.bed')}},
           parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, flank_bp=4000))
edge_rows = pd.read_csv(edge['tables']['classes'], sep='\t').set_index('class')
edge_flank = edge_rows.loc['edge:across_flanks']
assert pd.isna(edge_flank.flank_strength_median) and 'left 1 bins' in edge_flank.flank_strength_why_empty
assert half.flank_strength_median == '' and 'resolution too coarse' in half.flank_strength_why_empty, half
# ends_by_side: the between-chromosome end class pooled (all) and per end combination, from the same pair rows; the
# combinations partition the pairs and their summed observed and expected give back the pooled oe
side = pd.read_csv(r['tables']['ends_by_side'], sep='\t').set_index('end_sides')
assert set(side.index) == {'all', 'left_left', 'left_right', 'right_right'}, side.index
assert side.loc[['left_left', 'left_right', 'right_right'], 'n_pairs'].sum() == side.loc['all', 'n_pairs']
ep = pd.read_csv(r['tables']['pairs'], sep='\t').query("`class` == 'chromosome_ends_trans'")
ll = ep[ep.name.str.count(':left') == 2]
close(side.loc['left_left', 'oe'], ll.observed.sum() / ll.expected.sum(), 'left_left oe')
pd.DataFrame({'chrom': ['chr1', 'chr1', 'chr2'], 'start': [3000, 16000, 11000], 'end': [4000, 17000, 12000]}
             ).to_csv(root / 'mask.tsv', sep='\t', index=False)
r2 = job(root / 'masked', 'region_pairs.py', {'map': uri, 'pairs': str(root / 'pairs.bedpe'), 'mask': str(root / 'mask.tsv')},
         parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN))
c2 = pd.read_csv(r2['tables']['classes'], sep='\t').set_index('class')
masked = {c: m.copy() for c, m in M.items()}
for c, ids in [('chr1', [3, 16]), ('chr2', [11])]:
    masked[c][ids, :] = np.nan
    masked[c][:, ids] = np.nan
xm = trans.copy()
xm[[3, 16], :] = np.nan
xm[:, 11] = np.nan
masked_total = sum(np.nansum(np.triu(m, k=MIN)) for m in masked.values()) + np.nansum(xm)
masked_exp = {c: np.array([np.nanmean(np.diagonal(m, d)) for d in range(N)]) for c, m in masked.items()}
i, j = np.arange(0, 4), np.arange(15, 20)
d = np.abs(i[:, None] - j[None, :])
sub = masked['chr1'][np.ix_(i, j)]
keep = np.isfinite(sub)
close(c2.loc['cis_pair', 'oe'], sub[keep].sum() / masked_exp['chr1'][d][keep].sum(), 'cis O/E on common support')
close(c2.loc['cis_pair', 'oe_own_pixels'], t.loc['cis_pair', 'oe'], 'own support O/E')
close(c2.loc['cis_pair', 'masked_share'], 1 - keep.mean(), 'common masked fraction')
sub = xm[2:6, 10:14]
obs = np.nansum(sub)
close(c2.loc['trans_pair', 'oe'], obs / (np.nanmean(xm) * np.isfinite(sub).sum()), 'trans O/E on common support')
close(c2.loc['trans_pair', 'per_million'], obs / masked_total * 1e6, 'common support map share')
close(r2['facts']['per_million_total'], masked_total, 'common support map total')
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
cis_total = sum(np.nansum(np.triu(B.fetch(c), k=MIN)) for c in ('chr1', 'chr2'))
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
read = sum(np.nansum(np.triu(kr.matrix(balance='KR').fetch(c), k=MIN)) for c in ('chr1', 'chr2'))
read += np.nansum(kr.matrix(balance='KR').fetch('chr1', 'chr2'))
close(balanced_total(kr, ['chr1', 'chr2'], 'KR', 'cis_trans'), read, 'divisive balanced total')

# Three unequal chromosomes give a short end pair that can borrow a distance background, and a longest end pair
# for which no other chromosome has pixels. A partly readable class uses just the two shorter pairs.
sizes = pd.Series({'chr1': 10 * BIN, 'chr2': 8 * BIN, 'chr3': 6 * BIN})
bins = cooler.binnify(sizes, BIN)
bins['weight'] = 1.0
px = []
left = bins.groupby('chrom', observed=True).cumcount().to_numpy()
chroms = bins.chrom.to_numpy()
for i in range(len(bins)):
    for j in range(i, len(bins)):
        if i == 4 or j == 4:
            continue
        if chroms[i] == chroms[j]:
            count = 20 + i // 4 if j - i >= MIN else 150
        else:
            count = 6 + 4 * (left[i] < 2) - 3 * (left[j] >= sizes[chroms[j]] // BIN - 2)
        px.append((i, j, count))
unequal = root / 'unequal.cool'
cooler.create_cooler(str(unequal), bins, pd.DataFrame(px, columns=['bin1_id', 'bin2_id', 'count']))
(root / 'landmarks.bed').write_text('chr1\t4000\t6000\tfirst\nchr2\t3000\t4000\tsecond\nchr3\t2000\t4000\tthird\n')
(root / 'dense.bed').write_text(''.join(f'chr1\t{i * BIN}\t{(i + 1) * BIN}\n' for i in range(7)))
(root / 'empty_mask.tsv').write_text('chrom\tstart\tend\n')
(root / 'extra_mask.tsv').write_text('chrom\tstart\tend\nchr2\t3000\t4000\nchr3\t2000\t3000\n')
inputs = {'map': str(unequal), 'flanked': {'landmark': str(root / 'landmarks.bed'), 'dense': str(root / 'dense.bed')},
          'mask': str(root / 'extra_mask.tsv')}
p = parameters('region_pair_contacts', resolution=BIN, chroms='all', ends_bp=BIN, weight='NONE')
run = job(root / 'unequal', 'region_pairs.py', inputs, p)
t = pd.read_csv(run['tables']['pairs'], sep='\t')
c = pd.read_csv(run['tables']['classes'], sep='\t').set_index('class')
ends = t[t['class'].eq('chromosome_ends')].set_index('name')
assert np.isnan(ends.loc['chr1', 'oe']) and ends.loc['chr1', 'oe_why_empty']
map_ = cooler.Cooler(str(unequal))
m = {ch: map_.matrix(balance=False).fetch(ch).astype(float) for ch in sizes.index}
for ch, bad in [('chr1',4), ('chr2',3), ('chr3',2)]:
    m[ch][bad, :] = m[ch][:, bad] = np.nan
for ch in ('chr2','chr3'):
    distance = m[ch].shape[0] - 1
    other = np.concatenate([np.diagonal(mat, distance) for name, mat in m.items() if name != ch])
    close(ends.loc[ch, 'oe'], m[ch][0, -1] / np.nanmean(other), f'{ch} ends use external expected')
assert c.loc['chromosome_ends', 'n_pairs_read'] == 2
close(c.loc['chromosome_ends', 'oe'], ends.loc[['chr2', 'chr3'], 'observed'].sum() / ends.expected.sum(),
      'partly readable class')
ends_class = c.loc['chromosome_ends']
close(ends_class.observed_per_million_readable / ends_class.expected_per_million, ends_class.oe,
      'observed and expected shares decompose class O/E')
assert ends_class.per_million > ends_class.observed_per_million_readable

assert c.loc['landmark:core_trans', 'masked_share'] >= 0.25 and c.loc['landmark:with_flanks_trans','show_on_page'] == 'yes'
assert 'dense:core_trans' not in c.index and 'dense:across_flanks' in c.index
landmarks = t[t['class'].eq('landmark:across_flanks')].set_index('name')
assert landmarks.loc['first', 'start1'] == 2000 and landmarks.loc['second','start1'] == 2000
assert landmarks.loc['second', 'end2'] == 5000 and landmarks.loc['third','end2'] == 6000
first = t[t['class'].eq('landmark:core') & t.name.eq('first')].iloc[0]
assert first.n_pixels == 0 and first.n_masked == 0   # its 2-bin square is below ignore_diags
plain = job(root / 'unequal-own', 'region_pairs.py', {**inputs, 'mask': str(root / 'empty_mask.tsv')}, p)
plain_rows = pd.read_csv(plain['tables']['pairs'], sep='\t')
assert plain_rows.loc[plain_rows['class'].eq('landmark:core_trans'), 'n_masked'].sum() > 0
weighted = job(root / 'unequal-weighted', 'region_pairs.py', {k: v for k, v in inputs.items() if k != 'mask'},
               {**p, 'weight': 'weight'})
wc = pd.read_csv(weighted['tables']['classes'], sep='\t').set_index('class')
assert wc.loc['landmark:core_trans', 'masked_share'] == 0
assert wc.loc['landmark:with_flanks_trans', 'show_on_page'] == 'no'
side = pd.read_csv(plain['tables']['ends_by_side'], sep='\t').set_index('end_sides')
assert side.loc['left_left','oe'] > 1 > side.loc['right_right','oe']
# Mask one flank bin and a bin in a trans neighbour. Check the local readings against the same dense mask.
mask_flanks = job(root / 'masked-flanks', 'region_pairs.py',
                  {'map': uri, 'pairs': str(root / 'pairs.bedpe'), 'mask': str(root / 'mask.tsv'),
                   'flanked': {'blk': str(root / 'blocks.bed')}},
                  parameters('region_pair_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, flank_bp=4000))
mc = pd.read_csv(mask_flanks['tables']['classes'], sep='\t').set_index('class')
m = masked['chr1']
a = np.nansum(m[8:12, 15:19])
q = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]) >= MIN
b = np.nansum(m[8:12, 8:12][q])
c = np.nansum(m[15:19, 15:19][q])
close(mc.loc['blk:across_flanks', 'flank_strength_median'], 4 * a / (b + c), 'common support flank contrast')
co, ce = 0.0, 0.0
for i in (0, 1, 6, 7, 8, 9):
    for j in (*range(6, 10), *range(14, 18)):
        if np.isfinite(xm[i, j]):
            co += xm[i, j]
            ce += np.nanmean(xm)
close(mc.loc['trans_pair', 'oe_over_corners'], mc.loc['trans_pair', 'oe'] / (co / ce),
      'common support corner contrast')
print('region_pair_contacts checks pass')
