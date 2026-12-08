"""scaled_contacts (the centre pixels' share of the whole map, every map scaled to 100 million balanced cis contacts):
loop_strength, site_pair_contacts and loop_anchor_pair_contacts give the same number on the same pairs, and it equals
the hand computation from the dense balanced matrices (centre pixels of the pairs finite in every map, per pixel, over
the map's finite balanced upper-triangle cis total). loop_strength also counts the loops given, measured and left
out, reads every map on one caller's loops (by_set.tsv) beside the whole set and named classes in one call;
loop_anchor_pair_contacts reads the single centre pixel (center_oe_pixel) and takes a pair's selection from the loops
giving both its anchors (the middle primary loop, selected on A, gives the 3' anchor of 10->35 kb and the 5' anchor of
22->47 kb: two of the three pairs selected on A); site_pair_contacts splits the pairs by distance."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN, N, CW, FLANK = 1_000, 60, 3, 3_000
SCALE = 1e8
rng = np.random.default_rng(7)
chroms = pd.Series({'chr1': N * BIN, 'chr2': N * BIN})
sites = [('chr1', 10), ('chr1', 22), ('chr1', 35), ('chr1', 47), ('chr2', 12), ('chr2', 30)]


def make(path, boost, seed):
    r = np.random.default_rng(seed)
    bins = cooler.binnify(chroms, BIN)
    bins['weight'] = r.uniform(0.5, 1.5, len(bins))
    bins.loc[40, 'weight'] = np.nan                       # a masked bin: chr1 bin 40 (no pair centre touches it)
    bins.loc[N + 31, 'weight'] = np.nan                   # chr2 bin 31: the chr2 pair's centre is masked in this map
    at = {list(chroms.index).index(c) * N + b for c, b in sites}
    px = []
    for i in range(2 * N):
        for j in range(i, 2 * N):
            cis = (i < N) == (j < N)
            lam = 300 / (1 + abs(i - j)) if cis else 3
            if cis and i in at and j in at:
                lam *= boost
            px.append((i, j, int(r.poisson(lam))))
    px = pd.DataFrame(px, columns=['bin1_id', 'bin2_id', 'count'])
    cooler.create_cooler(str(path), bins, px[px['count'] > 0])
    return str(path)


maps = [{'label': 'A', 'path': make(root / 'a.cool', 4.0, 1), 'group': 'a'},
        {'label': 'B', 'path': make(root / 'b.cool', 2.0, 2), 'group': 'b'}]
bed = pd.DataFrame([(c, b * BIN, (b + 1) * BIN) for c, b in sites], columns=['chrom', 'start', 'end'])
bed.to_csv(root / 'sites.bed', sep='\t', header=False, index=False)
min_d, max_d = 10_000, 40_000
mids = bed.assign(mid=(bed.start + bed.end) // 2)
pairs = [(a.chrom, a.start, a.end, b.chrom, b.start, b.end) for a in mids.itertuples() for b in mids.itertuples()
         if a.chrom == b.chrom and a.mid < b.mid and min_d <= b.mid - a.mid <= max_d]
pairs = pd.DataFrame(pairs, columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'])
assert len(pairs) >= 4, pairs
# loop_strength's loops: the same pairs, one trans pair and one too close (both left out before the pileup)
extra = pd.DataFrame([('chr1', 10_000, 11_000, 'chr2', 12_000, 13_000), ('chr1', 22_000, 23_000, 'chr1', 25_000, 26_000)],
                     columns=pairs.columns)
pd.concat([pairs, extra]).to_csv(root / 'loops.bedpe', sep='\t', index=False)


def by_hand(uri):
    clr = cooler.Cooler(uri)
    before, after = 0.0, 0.0
    with clr.open('r') as handle:
        diag = int(handle['bins/weight'].attrs.get('ignore_diags', 2))
    for c in chroms.index:
        m = clr.matrix(balance=True).fetch(c)
        before += float(np.nansum(np.triu(m)))
        after += float(np.nansum(np.triu(m, k=diag)))
    print(f'{Path(clr.filename).name}: scaled ratio {before / after:.10g}, total {before:.10g} -> {after:.10g}')
    return clr, after


hand = {}
support = np.ones(len(pairs), bool)
blocks = {}
for m in maps:
    clr, total = by_hand(m['path'])
    blk = []
    for r in pairs.itertuples(index=False):
        i, j = clr.extent((r.chrom1, r.start1, r.end1))[0], clr.extent((r.chrom2, r.start2, r.end2))[0]
        lo = clr.offset(r.chrom1)
        mat = clr.matrix(balance=True).fetch(r.chrom1)
        blk.append(mat[i - lo - 1:i - lo + 2, j - lo - 1:j - lo + 2])
    blk = np.array(blk)
    support &= np.isfinite(blk).all(axis=(1, 2))
    blocks[m['label']] = (blk, total)
assert 0 < support.sum() < len(pairs), support          # the masked chr2 bin removes one pair, the rest stay
for label, (blk, total) in blocks.items():
    hand[label] = blk[support].sum() / (support.sum() * CW * CW) * SCALE / total, total

ls = job(root / 'ls', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'loops.bedpe')},
         parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                    max_distance=max_d), nproc=1)
s_ls = pd.read_csv(ls['tables']['summary'], sep='\t').set_index('sample')
sp = job(root / 'sp', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'sites.bed')},
         parameters('site_pair_contacts', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                    max_distance=max_d, shift_controls=0), nproc=1)
s_sp = pd.read_csv(sp['tables']['summary'], sep='\t').set_index('sample')
for label, (want, total) in hand.items():
    for name, s in (('loop_strength', s_ls), ('site_pair_contacts', s_sp)):
        assert np.isclose(s.loc[label, 'scaled_contacts'], want, rtol=1e-9), (name, label, s.loc[label, 'scaled_contacts'], want)
        assert np.isclose(s.loc[label, 'balanced_cis_total'], total, rtol=1e-9), (name, label, 'total')
assert (s_ls.n_loops_given == len(pairs) + 2).all() and (s_ls.n_loops == len(pairs)).all(), s_ls
assert (s_ls.n_eligible == support.sum()).all() and (s_ls.n_loops_left_out == len(pairs) + 2 - support.sum()).all()
# the scaled reading keeps the decay: the boosted map A has the larger share and the larger O/E here
assert s_ls.loc['A', 'scaled_contacts'] > s_ls.loc['B', 'scaled_contacts']

# loop_anchor_pair_contacts on primary loops whose extended pairs are these pairs gives the same scaled_contacts
primary = pd.DataFrame([('chr1', 10_000, 11_000, 'chr1', 22_000, 23_000), ('chr1', 22_000, 23_000, 'chr1', 35_000, 36_000),
                        ('chr1', 35_000, 36_000, 'chr1', 47_000, 48_000)], columns=pairs.columns)
primary.assign(selected_on=['', 'A', '']).to_csv(root / 'primary.bedpe', sep='\t', index=False)
lap = job(root / 'lap', 'loop_anchor_pairs.py', {'maps': maps, 'loops': str(root / 'primary.bedpe')},
          parameters('loop_anchor_pair_contacts', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK,
                     min_distance=min_d, max_distance=max_d, direction='downstream',
                     distance_classes=0), nproc=1)
s_lap = pd.read_csv(lap['tables']['summary'], sep='\t').set_index('sample')
links = pd.read_csv(lap['tables']['pairs'], sep='\t').drop_duplicates('feature_id')
assert len(links) == 3, links
links[['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']].to_csv(root / 'links.bedpe', sep='\t', index=False)
ls2 = job(root / 'ls2', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'links.bedpe')},
          parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                     max_distance=max_d), nproc=1)
s_ls2 = pd.read_csv(ls2['tables']['summary'], sep='\t').set_index('sample')
for label in hand:
    assert np.isclose(s_ls2.loc[label, 'scaled_contacts'], s_lap.loc[label, 'scaled_contacts'], rtol=1e-12), label
    assert np.isclose(s_ls2.loc[label, 'center_oe'], s_lap.loc[label, 'center_oe'], rtol=1e-12), label

# loop_anchor_pair_contacts keeps the single centre pixel beside its 3 x 3 window
for label in hand:
    assert np.isfinite(s_lap.loc[label, 'center_oe_pixel']), label
# a pair's selection: its primary loop and the loop giving its target anchor
got = s_lap[['n_eligible', 'n_selected_high', 'n_selected_on_read', 'selected_on_read_mixed']].to_dict('index')
assert got == {'A': dict(n_eligible=3, n_selected_high=2, n_selected_on_read=2, selected_on_read_mixed=1),
               'B': dict(n_eligible=3, n_selected_high=0, n_selected_on_read=0, selected_on_read_mixed=0)}, got

# every map on one caller's loops (by_set.tsv): 'all' is the summary's set, each caller's rows are by_caller's, and
# own_calls marks the map that called them
named = pairs.assign(samples=['A', 'A', 'B', 'A;B', 'B', 'A'][:len(pairs)] + ['B'] * max(0, len(pairs) - 6))
named.to_csv(root / 'named.tsv', sep='\t', index=False)
ls3 = job(root / 'ls3', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'named.tsv')},
          parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                     max_distance=max_d), nproc=1)
s3 = pd.read_csv(ls3['tables']['summary'], sep='\t').set_index('sample')
sets = pd.read_csv(ls3['tables']['by_set'], sep='\t')
assert 'by_caller' not in ls3['tables'] and set(sets.loop_set) == {'all', 'A', 'B'}, sets
whole = sets[sets.loop_set == 'all'].set_index('sample')
v3s = pd.read_csv(ls3['tables']['values'], sep='\t')
for label in hand:
    assert np.isclose(whole.loc[label, 'center_oe'], s3.loc[label, 'center_oe'], rtol=1e-12), label
    for caller in ('A', 'B'):
        a = sets[(sets.loop_set == caller) & (sets['sample'] == label)].iloc[0]
        ids = named.loc[named.samples.str.split(';').map(lambda x: caller in x)]
        x = v3s[(v3s['sample'] == label) & v3s.center_oe.notna()]
        x = x[x.feature_id.isin(pd.read_csv(ls3['tables']['loops'], sep='\t').merge(ids)['feature_id'])]
        assert np.isclose(a.center_oe, x.center_obs.sum() / x.center_exp.sum(), rtol=1e-12), (a, label, caller)
        assert a.own_calls == int(caller == label), a

# named classes in one call: each class's by_set rows equal a separate call on that class's loops alone (same
# readings over the same loops: the classes' loops are all in loops.bedpe, so the common support is the same), and
# the job sets the classes against each other in each map under the main reading
near, far = pairs[(pairs.start2 - pairs.start1) < 20_000], pairs[(pairs.start2 - pairs.start1) >= 20_000]
assert len(near) and len(far), (near, far)
near.to_csv(root / 'near.bedpe', sep='\t', index=False)
far.to_csv(root / 'far.bedpe', sep='\t', index=False)
lsc = job(root / 'lsc', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'loops.bedpe'),
                                             'classes': {'near': str(root / 'near.bedpe'), 'far': str(root / 'far.bedpe')}},
          parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                     max_distance=max_d), nproc=1)
sc = pd.read_csv(lsc['tables']['summary'], sep='\t').set_index('sample')
bc = pd.read_csv(lsc['tables']['by_set'], sep='\t')
assert set(bc.loop_set) == {'all', 'near', 'far'}, bc
for label in hand:
    assert np.isclose(sc.loc[label, 'center_oe'], s_ls.loc[label, 'center_oe'], rtol=1e-12), label   # same loops
for cls, path in (('near', 'near.bedpe'), ('far', 'far.bedpe')):
    alone = job(root / f'ls_{cls}', 'loop_strength.py', {'maps': maps, 'loops': str(root / path)},
                parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                           max_distance=max_d), nproc=1)
    sa = pd.read_csv(alone['tables']['summary'], sep='\t').set_index('sample')
    for label in hand:
        row = bc[(bc.loop_set == cls) & (bc['sample'] == label)].iloc[0]
        for col in ('center_oe',):
            assert np.isclose(row[col], sa.loc[label, col], rtol=1e-12), (cls, label, col, row[col], sa.loc[label, col])
        assert row.n_loops == sa.loc[label, 'n_eligible'] and row.own_calls == 0, (row, sa.loc[label])
order = [x for x in lsc['facts']['on_these_data'] if x.startswith('where each class sat')]
assert len(order) == 1 and 'near' in order[0] and 'far' in order[0] and '(every loop ' in order[0], lsc['facts']['on_these_data']
assert 'no interval: fewer than 3 chromosomes' in order[0], order       # two chromosomes: no block interval
assert lsc['facts']['classes']['near']['n_given'] == len(near), lsc['facts']['classes']
# values.tsv names each loop's classes (loop_recovery loop_set= reads one class from it)
vc = pd.read_csv(lsc['tables']['values'], sep='\t', keep_default_na=False).drop_duplicates('feature_id')
want = {f'{r.chrom1}:{r.start1}': ('near' if (r.start2 - r.start1) < 20_000 else 'far') for r in pairs.itertuples()}
got = {f'{r.chrom1}:{r.start1}': r.classes for r in vc.itertuples()}
assert all(got[k] == v for k, v in want.items()), (got, want)

# site_pair_contacts per distance class (log-spaced from min_distance to max_distance): `all` is the summary, the
# classes split the eligible pairs, and each class's center_oe is its pairs' summed observed over summed expected
dist = pd.read_csv(sp['tables']['by_distance'], sep='\t')
vals = pd.read_csv(sp['tables']['values'], sep='\t')
edges = sp['facts']['distance_classes']['edges_bp']
assert sp['facts']['distance_classes']['k'] == 4 and np.allclose(edges, np.geomspace(min_d, max_d, 5)), edges
for label in hand:
    d = dist[dist['sample'] == label]
    whole = d[d.distance_range == 'all'].iloc[0]
    assert np.isclose(whole.center_oe, s_sp.loc[label, 'center_oe'], rtol=1e-12), label
    assert whole.n_pairs == s_sp.loc[label, 'n_eligible'] == d[d.distance_range != 'all'].n_pairs.sum(), d
    v = vals[(vals['sample'] == label) & vals.center_oe.notna()]
    sep = v.distance_bp.abs()
    for k, row in enumerate(d[d.distance_range != 'all'].itertuples()):
        inside = (sep >= edges[k]) & ((sep < edges[k + 1]) if k < 3 else (sep <= edges[k + 1]))
        x = v[inside]
        assert len(x) == row.n_pairs, (label, row)
        if len(x):
            assert np.isclose(row.center_oe, x.center_obs.sum() / x.center_exp.sum(), rtol=1e-12), (label, row)
# the job says under the main reading whether the conditions keep their order in every class
lines = sp['facts']['on_these_data']
assert lines[1].startswith("the conditions' mean center_oe"), lines
# and first, with no threshold, on how many maps the reading lies below 1 and the share of the bins the sites hold
below = [m for m in s_sp.index if s_sp.loc[m, 'center_oe'] < 1]
assert lines[0].startswith(f'center_oe lies below 1 on ' + (f'none of the {len(s_sp)} maps' if not below else
                           f'every one of the {len(s_sp)} maps' if len(below) == len(s_sp) else f'{len(below)} of')), lines[0]
assert f"the sites hold {s_sp.site_bin_share.iloc[0]:.1%} of the analysed bins" in lines[0], lines[0]

# ---- the decay and the coverage of the maps (expected_scaled, n_unreadable_here_only, center_oe_why_empty and the
# lowest anchor coverage), each from the dense balanced matrices by hand
import h5py


def rebuilt(path, src, counts=None, weight=None, nan_bins=()):
    """A cooler with the bins and pixels of `src`, counts changed by `counts(i, j, count)`, balanced by ICE
    (cooler.balance_cooler: ignore_diags 2, mad_max 0 so a low-coverage bin keeps its weight) unless `weight` (an
    array) is given; `nan_bins` lose their weight."""
    clr = cooler.Cooler(src)
    px = clr.pixels()[:]
    if counts is not None:
        px['count'] = counts(px.bin1_id.to_numpy(), px.bin2_id.to_numpy(), px['count'].to_numpy())
    px = px[px['count'] > 0]
    cooler.create_cooler(str(path), clr.bins()[['chrom', 'start', 'end']][:], px)
    new = cooler.Cooler(str(path))
    if weight is None:
        weight, _ = cooler.balance_cooler(new, ignore_diags=2, mad_max=0, min_nnz=0, store=False)
    weight = np.array(weight, float)
    weight[list(nan_bins)] = np.nan
    with h5py.File(path, 'r+') as h5:
        h5['bins'].create_dataset('weight', data=weight)
        h5['bins/weight'].attrs['ignore_diags'] = 2
    return str(path)


def expected_by_hand(clr, chrom):
    """cooltools expected_cis balanced.avg from the dense balanced matrix: per diagonal the mean over the pixels whose
    two bins have a weight (an absent pixel counts 0), the first two diagonals missing (ignore_diags 2)."""
    m = clr.matrix(balance=True).fetch(chrom)
    return np.array([np.nan if d < 2 else np.nanmean(np.diagonal(m, d)) if np.isfinite(np.diagonal(m, d)).any()
                     else np.nan for d in range(len(m))]), m


def read_by_hand(uris, loops):
    """Per map: center_oe (summed O / summed E over the centre 3 x 3 pixels of the loops finite in every map),
    expected_scaled and scaled_contacts (the same pixels' mean E and mean O x 1e8 / the balanced cis total), and
    which loops each map cannot read."""
    cl = [cooler.Cooler(u) for u in uris]
    blocks = []
    for clr in cl:
        out, tot = [], 0.0
        exp = {c: expected_by_hand(clr, c) for c in chroms.index}
        _, tot = by_hand(clr.uri)
        for r in loops.itertuples(index=False):
            e, m = exp[r.chrom1]
            i, j = r.start1 // BIN, r.start2 // BIN
            o = m[i - 1:i + 2, j - 1:j + 2]
            ee = np.array([[e[abs(b - a)] for b in range(j - 1, j + 2)] for a in range(i - 1, i + 2)])
            out.append((o, ee))
        blocks.append((out, tot))
    readable = np.array([[np.isfinite(o / ee).all() for o, ee in out] for out, _ in blocks])
    keep = readable.all(axis=0)
    res = []
    for out, tot in blocks:
        O = sum(o.sum() for (o, _), k in zip(out, keep) if k)
        E = sum(ee.sum() for (_, ee), k in zip(out, keep) if k)
        n = keep.sum() * CW * CW
        res.append(dict(center_oe=O / E if keep.any() else np.nan, expected_scaled=E / n * SCALE / tot if n else np.nan,
                        scaled_contacts=O / n * SCALE / tot if n else np.nan))
    return res, readable


def strength(tag, uris, loops_file, **kw):
    ms = [{'label': k, 'path': u, 'group': k.lower()} for k, u in uris.items()]
    r = job(root / tag, 'loop_strength.py', {'maps': ms, 'loops': str(root / loops_file)},
            parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK,
                       **{'min_distance': min_d, 'max_distance': max_d, **kw}), nproc=1)
    return r, pd.read_csv(r['tables']['summary'], sep='\t', keep_default_na=False, na_values=['']).set_index('sample')


a = maps[0]['path']
# decay: C is A's counts times a factor that grows with the distance, balanced again
c_map = rebuilt(root / 'c.cool', a, counts=lambda i, j, n: np.round(n * (1 + 0.15 * np.abs(j - i))).astype(int))
dec, s_dec = strength('decay', {'A': a, 'C': c_map}, 'loops.bedpe')
want, _ = read_by_hand([a, c_map], pairs)
for label, w in zip(('A', 'C'), want):
    row = s_dec.loc[label]
    assert np.isclose(row.scaled_contacts, row.center_oe * row.expected_scaled, rtol=1e-12), (label, row)
    for col in ('center_oe', 'expected_scaled', 'scaled_contacts'):
        assert np.isclose(row[col], w[col], rtol=1e-9), (label, col, row[col], w[col])
# the decay moved the expected of C, not only its contacts: the two readings move apart
assert not np.isclose(s_dec.loc['C', 'expected_scaled'] / s_dec.loc['A', 'expected_scaled'], 1, rtol=1e-3)

# coverage: D keeps chr1 bin 22's weight with a tenth of its contacts; E loses chr1 bin 35's weight (its counts as A's)
low, gone = 22, 35
d_map = rebuilt(root / 'd.cool', a, counts=lambda i, j, n: np.where((i == low) | (j == low),
                                                                     np.random.default_rng(3).binomial(n, 0.1), n))
w_a = cooler.Cooler(a).bins()['weight'][:].to_numpy()
e_map = rebuilt(root / 'e.cool', a, weight=w_a, nan_bins=[gone])
cov, s_cov = strength('coverage', {'A': a, 'D': d_map, 'E': e_map}, 'loops.bedpe')
want, readable = read_by_hand([a, d_map, e_map], pairs)
for label, w in zip(('A', 'D', 'E'), want):
    assert np.isclose(s_cov.loc[label, 'center_oe'], w['center_oe'], rtol=1e-9), (label, s_cov.loc[label], w)
through = ((pairs.chrom1 == 'chr1') & ((pairs.start1 // BIN - gone).abs().le(1) | (pairs.start2 // BIN - gone).abs().le(1)))
here_only = {k: int((~readable[i] & np.delete(readable, i, axis=0).all(axis=0)).sum()) for i, k in enumerate('ADE')}
assert here_only == {'A': 0, 'D': 0, 'E': int(through.sum())} and through.sum() > 0, here_only
assert s_cov.n_unreadable_here_only.to_dict() == here_only, s_cov.n_unreadable_here_only
# the lowest relative anchor coverage from the weights, by hand: per anchor bin with a weight on every map, the median
# weight over the maps over this map's, over this map's median of that ratio
ids = sorted({cooler.Cooler(a).offset(r.chrom1) + r.start1 // BIN for r in pairs.itertuples()} |
             {cooler.Cooler(a).offset(r.chrom2) + r.start2 // BIN for r in pairs.itertuples()})
W = np.array([cooler.Cooler(u).bins()['weight'][:].to_numpy()[ids] for u in (a, d_map, e_map)])
ok = np.isfinite(W).all(axis=0)
ratio = np.median(W[:, ok], axis=0) / W[:, ok]
rel = ratio / np.median(ratio, axis=1)[:, None]
k, b = np.unravel_index(np.argmin(rel), rel.shape)
fact = cov['facts']['lowest_anchor_coverage']
assert np.isclose(fact['value'], rel[k, b], rtol=1e-12) and fact['map'] == 'ADE'[k], (fact, rel)
print('lowest anchor coverage', round(fact['value'], 4), fact['map'], fact['chrom'], fact['start'], '; unreadable here only',
      here_only, '; decay expected_scaled A, C', s_dec.expected_scaled.round(4).to_dict())
assert (fact['map'], fact['chrom'], fact['start']) == ('D', 'chr1', low * BIN) and fact['value'] < 0.3, fact
assert 'lowest anchor coverage' in fact['line'] and 'chr1:22,000-23,000' in fact['line'], fact['line']
assert fact['line'] in cov['notes'], cov['notes']                    # printed among the call's facts (CARD.md)
# only E cannot read the loops through bin 35: given alone, the reading is empty and says where E has no weight
pairs[through.to_numpy()].to_csv(root / 'through.bedpe', sep='\t', index=False)
alone, s_alone = strength('through', {'A': a, 'E': e_map}, 'through.bedpe')
assert (s_alone.n_eligible == 0).all() and s_alone.center_oe.isna().all(), s_alone
why = s_alone.center_oe_why_empty.iloc[0]
assert why.startswith('only E cannot read') and 'no balancing weight at chr1:35,000-36,000 in E' in why, why
# a loop whose centre window reaches the masked diagonals: every map has the weights, the O/E is not finite anywhere
pd.DataFrame([('chr1', 10_000, 11_000, 'chr1', 11_000, 12_000)], columns=pairs.columns).to_csv(
    root / 'diagonal.bedpe', sep='\t', index=False)
diag, s_diag = strength('diagonal', {'A': a, 'E': e_map}, 'diagonal.bedpe', min_distance=0)
why = s_diag.center_oe_why_empty.iloc[0]
assert why.startswith('no centre is readable on every map') and 'O/E not finite in A' in why and 'no balancing' not in why, why
print('why_empty:', s_alone.center_oe_why_empty.iloc[0], '|', s_diag.center_oe_why_empty.iloc[0])
print('scaled_contacts, centre pixel, loop-set, distance-class, decay and coverage checks pass')
