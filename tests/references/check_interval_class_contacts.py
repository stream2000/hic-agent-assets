"""interval_class_contacts, each reading by hand from the matrix (diagonal-mean expected of whole chromosomes):
- enrichment_interior is the class enrichment with the class and the bins in no class both restricted to bins at least
  away_bp from the chromosome ends and from the away_from class (whose own interior cell is empty by definition);
  expected_self_share is the mean, over the class's within-class pixels, of the share of their diagonal's O/E sum lying
  within the class; ends_by_width's own width is enrichment.tsv and its double width a call at it; with mask= the
  shared pixels are used in the main estimates and comparison tables, and own pixels are shown alongside;
- on classes fitted on trans contacts (a subcompartment_states bins table: class and fit per bin) the trans readings
  leave out the chromosome pairs the fit read (odd x even autosomes), where a class contacts itself by construction: a
  class whose within-class contacts are raised only there reads enriched from BED files of the same intervals and not
  from the fitted table."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])


def fitted_classes(folder):
    BIN, N = 1_000, 30
    CHROMS = ('chr1', 'chr2', 'chr3', 'chr4')
    rng = np.random.default_rng(7)
    bins = cooler.binnify(pd.Series({c: N * BIN for c in CHROMS}), BIN)
    bins['weight'] = 1.0
    chrom = np.repeat(np.arange(len(CHROMS)), N)
    pos = np.tile(np.arange(N), len(CHROMS))
    in_class = (pos % 6) < 3                     # the class: three bins of every six on every chromosome; the rest none
    odd = chrom % 2 == 0                         # chr1, chr3

    def lam(i, j):
        if chrom[i] == chrom[j]:
            return 200 / (1 + abs(pos[i] - pos[j]))
        planted = in_class[i] and in_class[j] and odd[i] != odd[j]     # only on the pairs the fit read
        return 20 * (3.0 if planted else 1.0)

    px = pd.DataFrame([(i, j, int(rng.poisson(lam(i, j)))) for i in range(len(bins)) for j in range(i, len(bins))],
                      columns=['bin1_id', 'bin2_id', 'count'])
    uri = str(folder / 'map.cool')
    cooler.create_cooler(uri, bins, px[px['count'] > 0])
    starts = pos * BIN
    table = pd.DataFrame({'chrom': np.array(CHROMS)[chrom], 'start': starts, 'end': starts + BIN,
                          'class': np.where(in_class, 'C1', None), 'fit': np.where(odd, 'odd', 'even')})
    table.to_csv(folder / 'bins.tsv', sep='\t', index=False)
    table.loc[table['class'].eq('C1'), ['chrom', 'start', 'end']].to_csv(folder / 'C1.bed', sep='\t', index=False, header=False)
    p = parameters('interval_class_contacts', resolution=BIN, chroms='all', view='chrom', null_draws=0)

    def trans(name, classes):
        r = job(folder / name, 'interval_class_contacts.py', {'map': uri, 'classes': classes}, p)
        e = pd.read_csv(r['tables']['enrichment'], sep='\t').set_index(['contact', 'class_name'])
        return float(e.loc[('trans', 'C1'), 'enrichment']), r

    beds, _ = trans('beds', {'C1': str(folder / 'C1.bed')})
    fitted, r = trans('fitted', {'subcompartments': str(folder / 'bins.tsv')})
    assert beds > 1.5 and abs(fitted - 1) < 0.2, (beds, fitted)
    pairs = pd.read_csv(r['tables']['class_pairs_by_chromosome'], sep='\t').query("contact == 'trans'")
    read = {tuple(sorted(x)) for x in pairs[['chrom1', 'chrom2']].itertuples(index=False, name=None)}
    assert read == {('chr1', 'chr3'), ('chr2', 'chr4')}, read
    assert r['facts']['trans_pairs_left_out']['n'] == 4, r['facts']


fitted_classes(root)

# ---- interior, own expected, ends and mask
BIN, N, MIN, AWAY = 1_000, 40, 2, 6_000
rng = np.random.default_rng(5)
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN)
bins['weight'] = 1.0
X = {('chr1', b) for b in (*range(0, 4), *range(18, 23))} | {('chr2', b) for b in range(10, 15)}


def lam(i, j):
    ci, cj = ('chr1', i) if i < N else ('chr2', i - N), ('chr1', j) if j < N else ('chr2', j - N)
    base = 300 / (1 + abs(i - j)) if ci[0] == cj[0] else 3
    return base * (2.0 if ci in X and cj in X else 1.0) * (1.5 if min(ci[1], cj[1]) < 4 else 1.0)


px = pd.DataFrame([(i, j, int(rng.poisson(lam(i, j)))) for i in range(2 * N) for j in range(i, 2 * N)],
                  columns=['bin1_id', 'bin2_id', 'count'])
uri = str(root / 'map.cool')
cooler.create_cooler(uri, bins, px[px['count'] > 0])
clr = cooler.Cooler(uri)
pd.DataFrame([('chr1', 0, 4000), ('chr1', 18000, 23000), ('chr2', 10000, 15000)]).to_csv(root / 'x.bed', sep='\t', index=False, header=False)
pd.DataFrame([('chr1', 30000, 33000)]).to_csv(root / 'cen.bed', sep='\t', index=False, header=False)
p = parameters('interval_class_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, view='chrom', null_draws=0,
               away_from=['CEN'], away_bp=AWAY)
r = job(root / 'job', 'interval_class_contacts.py', {'map': uri, 'classes': {'X': str(root / 'x.bed'), 'CEN': str(root / 'cen.bed')}}, p)
e = pd.read_csv(r['tables']['enrichment'], sep='\t')
row = e[e.contact.eq('cis') & e.class_name.eq('X')].iloc[0]

mid = np.arange(N) * BIN + BIN // 2
in_x = {c: np.array([(c, b) in X for b in range(N)]) for c in ('chr1', 'chr2')}
in_cen = {'chr1': (mid >= 30000) & (mid < 33000), 'chr2': np.zeros(N, bool)}
keep = {c: (mid >= AWAY) & (mid < N * BIN - AWAY) for c in in_x}
keep['chr1'] &= ~((mid > 30000 - AWAY) & (mid < 33000 + AWAY))
sums = {'all': np.zeros(4), 'interior': np.zeros(4)}
num = den = 0.0
for c in ('chr1', 'chr2'):
    m = clr.matrix(balance=False).fetch(c).astype(float)
    exp = np.array([np.diagonal(m, d).mean() for d in range(N)])
    d = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    oe = np.where(d >= MIN, m / exp[d], np.nan)
    fin = np.isfinite(oe)
    other = ~in_x[c] & ~in_cen[c]
    for name, sel in (('all', np.ones(N, bool)), ('interior', keep[c])):
        a, o = in_x[c] & sel, other & sel
        w, wo = np.outer(a, a) & fin, np.outer(a, o) & fin
        sums[name] += [oe[w].sum(), w.sum(), oe[wo].sum(), wo.sum()]
    for k in range(MIN, N):
        di, total = np.diagonal(oe, k), np.nansum(np.diagonal(oe, k))
        both = in_x[c][:-k] & in_x[c][k:]
        if both.any():
            num += both.sum() * di[both].sum() / total
            den += both.sum()
enr = {k: (s[0] / s[1]) / (s[2] / s[3]) for k, s in sums.items()}
assert np.isclose(row.enrichment, enr['all'], rtol=1e-6), (row.enrichment, enr['all'])
assert np.isclose(row.enrichment_interior, enr['interior'], rtol=1e-6), (row.enrichment_interior, enr['interior'])
assert row.n_bins_interior == sum(int((in_x[c] & keep[c]).sum()) for c in in_x), row.n_bins_interior
assert np.isclose(row.expected_self_share, num / den, rtol=1e-6), (row.expected_self_share, num / den)
# the away_from class's own interior cell is empty by definition and says why (no fork from it)
t_all = pd.read_csv(r['tables']['enrichment'], sep='\t', keep_default_na=False).set_index(['contact', 'class_name'])
assert t_all.loc[('cis', 'CEN'), 'enrichment_interior'] == '' and t_all.loc[('cis', 'CEN'), 'interior_why_empty']
assert t_all.loc[('cis', 'X'), 'interior_why_empty'] == ''
# ends_bp with whole-chromosome view
p = parameters('interval_class_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, view='chrom', null_draws=0, ends_bp=5000)
r = job(root / 'ends', 'interval_class_contacts.py', {'map': uri, 'classes': {'X': str(root / 'x.bed')}}, p)
# ends_by_width (across ends_bp): the own width's rows are enrichment.tsv; the double width's equal a call at it
w = pd.read_csv(r['tables']['ends_by_width'], sep='\t').set_index(['ends_bp', 'contact', 'class_name'])
assert sorted(set(w.index.get_level_values(0))) == [2000, 5000, 10000], w.index
own = pd.read_csv(r['tables']['enrichment'], sep='\t').set_index(['contact', 'class_name'])
p2 = parameters('interval_class_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, view='chrom', null_draws=0, ends_bp=10000)
wide = job(root / 'wide', 'interval_class_contacts.py', {'map': uri, 'classes': {'X': str(root / 'x.bed')}}, p2)
wide = pd.read_csv(wide['tables']['enrichment'], sep='\t').set_index(['contact', 'class_name'])
for key in own.index:
    for col in ('enrichment', 'within_oe', 'n_bins'):
        a, b = w.loc[(5000, *key), col], own.loc[key, col]
        assert a == b or abs(a - b) <= 1e-12 * abs(b), (key, col, a, b)
        a, b = w.loc[(10000, *key), col], wide.loc[key, col]
        assert a == b or abs(a - b) <= 1e-12 * abs(b), (key, col, 'double', a, b)
# without ends_bp, away_bp or away_from: no interior column
p = parameters('interval_class_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, view='chrom', null_draws=0)
r = job(root / 'plain', 'interval_class_contacts.py', {'map': uri, 'classes': {'X': str(root / 'x.bed')}}, p)
assert 'enrichment_interior' not in pd.read_csv(r['tables']['enrichment'], sep='\t').columns
# With a common mask the primary means use the shared pixels and the same map expected. The map's own means
# provide the comparison on individual support.
MASKED = {('chr1', 19), ('chr1', 20), ('chr1', 30), ('chr2', 12)}
pd.DataFrame([(c, b * BIN, (b + 1) * BIN) for c, b in sorted(MASKED)], columns=['chrom', 'start', 'end']).to_csv(
    root / 'mask.tsv', sep='\t', index=False)
p = parameters('interval_class_contacts', resolution=BIN, chroms='all', ignore_diags=MIN, view='chrom', null_draws=0)
r = job(root / 'masked', 'interval_class_contacts.py', {'map': uri, 'classes': {'X': str(root / 'x.bed')},
                                                        'mask': str(root / 'mask.tsv')}, p)
e = pd.read_csv(r['tables']['enrichment'], sep='\t').set_index(['contact', 'class_name'])
plain = pd.read_csv(job(root / 'unmasked', 'interval_class_contacts.py', {'map': uri, 'classes': {'X': str(root / 'x.bed')}},
                        p)['tables']['enrichment'], sep='\t').set_index(['contact', 'class_name'])
assert np.allclose(e.loc[plain.index, 'enrichment_own_pixels'], plain.enrichment, rtol=1e-12)
s = np.zeros(4)
for c in ('chr1', 'chr2'):
    m = clr.matrix(balance=False).fetch(c).astype(float)
    exp = np.array([np.diagonal(m, d).mean() for d in range(N)])
    d = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    oe = np.where(d >= MIN, m / exp[d], np.nan)
    ok = np.array([(c, b) not in MASKED for b in range(N)])
    fin = np.isfinite(oe) & np.outer(ok, ok)
    w, wo = np.outer(in_x[c], in_x[c]) & fin, np.outer(in_x[c], ~in_x[c]) & fin
    s += [oe[w].sum(), w.sum(), oe[wo].sum(), wo.sum()]
want = (s[0] / s[1]) / (s[2] / s[3])
got = e.loc[('cis', 'X')]
assert np.isclose(got.enrichment, want, rtol=1e-6)
assert np.isclose(got.within_oe, s[0] / s[1], rtol=1e-6)
assert np.isclose(got.with_other_oe, s[2] / s[3], rtol=1e-6)
assert got.n_bins == got.n_bins_own_pixels - 3
assert np.isfinite(e.loc[('trans', 'X'), 'enrichment'])
assert 'by_mask' not in r['tables']
assert 'enrichment_own_pixels' not in plain.columns
assert any('38% masked pixels' in line and 'region_pair_contacts' in line for line in r['facts']['on_these_data'])
assert not any('region_pair_contacts' in line for line in job(
    root / 'landmark_clear', 'interval_class_contacts.py', {'map': uri, 'classes': {'X': str(root / 'x.bed')}},
    p)['facts']['on_these_data'])

# Hand-pool matched means on each pair of bands (only the diagonal for A/B)
# and recover every class pair, including unlike labels, from the per-chromosome table.
data = Path(__file__).resolve().parents[1] / 'data/interval_class_contacts'
# The paired directions and additive tables are checked on the agreed pixel set.
job_result = job(root / 'matched_common', 'interval_class_contacts.py',
                 {'map': str(data / 'map.v2.cool'), 'classes': {'X': str(data / 'x.bed')},
                  'strata': {name: str(data / f'{name}.bed') for name in ('A', 'B')}, 'mask': str(data / 'mask.tsv')},
                 {**p, 'link_threshold_cis': 0.5, 'null_draws': 4}, {'arms': str(data / 'arms.tsv')})
matched = pd.read_csv(job_result['tables']['enrichment'], sep='\t').set_index(['contact', 'class_name'])
blocks = pd.read_csv(job_result['tables']['by_chromosome'], sep='\t')
parts = pd.read_csv(job_result['tables']['class_pairs_by_chromosome'], sep='\t')
genome = pd.read_csv(job_result['tables']['pairs'], sep='\t')
test_map = cooler.Cooler(str(data / 'map.v2.cool'))
axis = test_map.bins()[:]
matrix = test_map.matrix(balance=False)[:].astype(float)
chrom_names = axis.chrom.astype(str).to_numpy()
midpoints = ((axis.start + axis.end) // 2).to_numpy()
end_band = np.searchsorted([2_000, 6_000], np.minimum(midpoints, 40_000 - midpoints), side='right')
cen_dist = np.maximum(0, np.maximum(18_000 - midpoints, midpoints - 22_000))
cen_band = np.where(chrom_names == 'chr1', np.searchsorted([2_000, 6_000], cen_dist, side='right'), -1)
compartment = (midpoints >= 14_000).astype(int)
is_x = np.concatenate([in_x[c] for c in test_map.chromnames])
oe = np.zeros_like(matrix)
oe[:] = np.nan
for a in test_map.chromnames:
    lo, hi = test_map.extent(a)
    for b in test_map.chromnames:
        begin, end = test_map.extent(b)
        block = matrix[lo:hi, begin:end]
        if a != b:
            oe[lo:hi, begin:end] = block / block.mean()
        else:
            for d in range(MIN, len(block)):
                indexes = np.arange(lo, hi - d)
                diagonal = np.diag(block, k=d)
                oe[indexes, indexes + d] = diagonal / diagonal.mean()
                oe[indexes + d, indexes] = diagonal / diagonal.mean()
common = np.array([(chrom, int(start // BIN)) not in MASKED for chrom, start in zip(chrom_names, axis.start)])
on_common = np.logical_and.outer(common, common)
actual_bins = pd.read_csv(job_result['tables']['bins'], sep='\t')
assert np.array_equal(actual_bins.valid.to_numpy(), common)
# The selected bins stay fixed across draws. Independently shift only the class labels on them.
random = np.random.default_rng(p['null_seed'])
shifted = []
for _ in range(4):
    treatment = is_x.copy()
    for chrom in test_map.chromnames:
        indexes = np.flatnonzero((chrom_names == chrom) & common)
        treatment[indexes] = np.roll(is_x[indexes], random.integers(len(indexes)))
    shifted.append(treatment)
cis = np.equal.outer(chrom_names, chrom_names)
for scope, finite in [('cis', np.isfinite(oe) & cis & on_common), ('trans', np.isfinite(oe) & ~cis & on_common)]:
    class_pixels = finite & np.logical_and.outer(is_x, is_x)
    controls = finite & np.logical_and.outer(is_x, ~is_x)
    main = oe[class_pixels].mean() / oe[controls].mean()
    row = matched.loc[scope, 'X']
    assert np.isclose(row.enrichment, main)
    for name, labels, same in [('end_matched', end_band, False),
                               ('centromere_matched', cen_band, False),
                               ('strata_matched', compartment, True)]:
        numer = denom = used = 0
        for a in sorted(set(labels) - {-1}):
            for b in ([a] if same else sorted(set(labels) - {-1})):
                cells = np.logical_and.outer(labels == a, labels == b)
                within, outside = oe[class_pixels & cells], oe[controls & cells]
                if len(within) and len(outside):
                    numer += within.sum()
                    denom += len(within) * outside.mean()
                    used += len(within)
        assert np.isclose(row[f'{name}_pixel_share'], used / class_pixels.sum())
        if used:
            assert np.isclose(row[f'enrichment_{name}'], numer / denom)
        else:
            assert pd.isna(row[f'enrichment_{name}']) and row[f'{name}_why_empty']
    simulated = []
    for treatment in shifted:
        w = oe[finite & np.logical_and.outer(treatment, treatment)]
        outside = oe[finite & np.logical_and.outer(treatment, ~treatment)]
        simulated.append(w.mean() / outside.mean())
    assert np.isclose(row.null_mean, np.mean(simulated))
    if scope == 'cis':
        link = genome[(genome.contact == scope) & (genome.class_a == 'X') & (genome.class_b == 'X')].iloc[0]
        assert link.n_links == np.count_nonzero(oe[class_pixels] >= 2 ** 0.5)
        assert np.isclose(link.link_share, link.n_links / class_pixels.sum())
    with_x = parts[parts.contact.eq(scope) & parts.class_a.eq('X')]
    assert {'X', 'other'} <= set(with_x.class_b)
    by_block = blocks[blocks.contact.eq(scope) & blocks.class_name.eq('X')]
    assert by_block.within_n_pixels.sum() == class_pixels.sum()
    assert by_block.outside_n_pixels.sum() == controls.sum()
    assert np.isclose(by_block.within_sum_oe.sum(), oe[class_pixels].sum())
    assert np.isclose(by_block.outside_sum_oe.sum(), oe[controls].sum())
    pooled_within = by_block.within_sum_oe.sum() / by_block.within_n_pixels.sum()
    pooled_outside = by_block.outside_sum_oe.sum() / by_block.outside_n_pixels.sum()
    assert np.isclose(pooled_within / pooled_outside, row.enrichment)
    for record in genome[genome.contact.eq(scope) & genome.n_pixels.gt(0)].itertuples():
        rows = parts[(parts.contact == scope) & (parts.class_a == record.class_a) & (parts.class_b == record.class_b)]
        assert rows.n_pixels.sum() == record.n_pixels
        assert np.isclose(rows.sum_oe.sum() / record.n_pixels, record.mean_oe)

# One bin with no contacts falls inside X. Remove it from the dense reference before computing the expectations.
missing_bin = 1
sparse_uri = str(root / 'empty_row.cool')
cooler.create_cooler(sparse_uri, bins.drop(columns='weight'),
                     px[(px['count'] > 0) & px.bin1_id.ne(missing_bin) & px.bin2_id.ne(missing_bin)])
raw = job(root / 'empty_row', 'interval_class_contacts.py',
          {'map': sparse_uri, 'classes': {'X': str(root / 'x.bed')}}, {**p, 'weight': 'NONE', 'away_from': []})
got = pd.read_csv(raw['tables']['enrichment'], sep='\t').set_index('contact').loc['cis']
within_sum = within_count = outside_sum = outside_count = 0
for chrom in ('chr1', 'chr2'):
    dense = cooler.Cooler(sparse_uri).matrix(balance=False).fetch(chrom).astype(float)
    valid = np.ones(N, bool)
    if chrom == 'chr1':
        valid[missing_bin] = False
    inside = in_x[chrom]
    for d in range(MIN, N):
        support = valid[:-d] & valid[d:]
        if not support.any():
            continue
        diag = np.diagonal(dense, d)
        oe = diag / diag[support].mean()
        same = support & inside[:-d] & inside[d:]
        cross = support & (inside[:-d] != inside[d:])
        within_sum += oe[same].sum()
        within_count += same.sum()
        outside_sum += oe[cross].sum()
        outside_count += cross.sum()
np.testing.assert_allclose([got.n_bins, got.within_oe, got.with_other_oe, got.enrichment],
                           [len(X) - 1, within_sum / within_count, outside_sum / outside_count,
                            (within_sum / within_count) / (outside_sum / outside_count)], rtol=1e-6)
