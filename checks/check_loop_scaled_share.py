"""scaled_contacts (the centre pixels' share of the whole map, every map scaled to 100 million balanced cis contacts):
loop_strength, site_pair_contacts and loop_anchor_pair_contacts give the same number on the same pairs, and it equals
the hand computation from the dense balanced matrices (centre pixels of the pairs finite in every map, per pixel, over
the map's finite balanced upper-triangle cis total). loop_strength also counts the loops given, measured and left
out, reads the single centre pixel (center_oe_pixel) beside the 3 x 3 window with its ratio to the 8 neighbours, and
every map on one caller's loops (by_set.tsv) beside the whole set; site_pair_contacts splits the pairs by distance."""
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
    total = 0.0
    for c in chroms.index:
        m = clr.matrix(balance=True).fetch(c)
        up = np.triu(m)
        total += float(np.nansum(up[np.isfinite(up)]))
    return clr, total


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
                    max_distance=max_d, shift_controls=0, backgrounds=[]), nproc=1)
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
primary.to_csv(root / 'primary.bedpe', sep='\t', index=False)
lap = job(root / 'lap', 'loop_anchor_pairs.py', {'maps': maps, 'loops': str(root / 'primary.bedpe')},
          parameters('loop_anchor_pair_contacts', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK,
                     min_distance=min_d, max_distance=max_d, direction='downstream', shift_controls=0,
                     distance_classes=0), nproc=1)
s_lap = pd.read_csv(lap['tables']['summary'], sep='\t').set_index('sample')
links = pd.read_csv(lap['tables']['pairs'], sep='\t').drop_duplicates('feature_id')
assert len(links) == 3, links
links[['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']].to_csv(root / 'links.bedpe', sep='\t', index=False)
ls2 = job(root / 'ls2', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'links.bedpe')},
          parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                     max_distance=max_d, shift_controls=0, backgrounds=[]), nproc=1)
s_ls2 = pd.read_csv(ls2['tables']['summary'], sep='\t').set_index('sample')
for label in hand:
    assert np.isclose(s_ls2.loc[label, 'scaled_contacts'], s_lap.loc[label, 'scaled_contacts'], rtol=1e-12), label
    assert np.isclose(s_ls2.loc[label, 'center_oe'], s_lap.loc[label, 'center_oe'], rtol=1e-12), label

# the single centre pixel beside the 3 x 3 window: center_oe_pixel is the pileup aggregate at offset 0, 0 of the same
# loops, and equals the centre pixels read with center_window 1 (where it is not written) summed over the loops
# eligible at 3 x 3 (center_window 1 keeps more loops: only the centre pixel must be finite)
cells = pd.read_csv(ls['tables']['pileup'], sep='\t')
mid = cells[(cells.offset_x == 0) & (cells.offset_y == 0)].set_index('sample')
ls1 = job(root / 'ls1', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'loops.bedpe')},
          parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                     max_distance=max_d, shift_controls=0, backgrounds=[], center_window=1), nproc=1)
s_ls1 = pd.read_csv(ls1['tables']['summary'], sep='\t').set_index('sample')
assert 'center_oe_pixel' not in s_ls1.columns, s_ls1.columns
v3 = pd.read_csv(ls['tables']['values'], sep='\t')
v1 = pd.read_csv(ls1['tables']['values'], sep='\t')
for label in hand:
    got = s_ls.loc[label, 'center_oe_pixel']
    assert np.isclose(got, mid.loc[label, 'value_aggregate'], rtol=1e-12), (label, got)
    ids = v3[(v3['sample'] == label) & v3.center_oe.notna()].feature_id
    one = v1[(v1['sample'] == label) & v1.feature_id.isin(ids)]
    assert len(one) == len(ids) and np.isclose(got, one.center_obs.sum() / one.center_exp.sum(), rtol=1e-12), (label, got)
    assert np.isfinite(s_lap.loc[label, 'center_oe_pixel']), label

# every map on one caller's loops (by_set.tsv): 'all' is the summary's set, each caller's rows are by_caller's, and
# own_calls marks the map that called them
named = pairs.assign(samples=['A', 'A', 'B', 'A;B', 'B', 'A'][:len(pairs)] + ['B'] * max(0, len(pairs) - 6))
named.to_csv(root / 'named.tsv', sep='\t', index=False)
ls3 = job(root / 'ls3', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'named.tsv')},
          parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                     max_distance=max_d, shift_controls=0, backgrounds=[]), nproc=1)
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
# a map's held-out value is over the other caller's loops: A on B's calls, B on A's
for label, other in (('A', 'B'), ('B', 'A')):
    want = sets[(sets.loop_set == other) & (sets['sample'] == label)].center_oe.iloc[0]
    assert np.isclose(s3.loc[label, 'held_out_center_oe'], want, rtol=1e-12), label

# the centre pixel over its 8 neighbours, each summed observed over summed expected in the pileup; the boosted pair
# pixels hold the peak, so the job says under the main reading that the two windows read one dot
for label in hand:
    g = cells[cells['sample'] == label].set_index(['offset_y', 'offset_x'])
    ring = [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if (y, x) != (0, 0)]
    want = s_ls.loc[label, 'center_oe_pixel'] / (g.loc[ring, 'observed_sum'].sum() / g.loc[ring, 'expected_sum'].sum())
    assert np.isclose(s_ls.loc[label, 'center_pixel_over_ring'], want, rtol=1e-12), (label, want)
    assert want > 1, want
said = ls['facts']['on_these_data']
assert len(said) == 1 and said[0].startswith("the centre pixel is the aggregate's peak in every map"), said
assert 'on_these_data' not in ls1['facts'], ls1['facts'].get('on_these_data')       # one pixel: nothing to set beside

# the per-loop centre pixel and its 8 neighbours in values.tsv sum to the summary's pixel readings
for label in hand:
    x = v3[(v3['sample'] == label) & v3.center_oe.notna()]
    assert np.isclose(x.pixel_obs.sum() / x.pixel_exp.sum(), s_ls.loc[label, 'center_oe_pixel'], rtol=1e-12), label
    want = (x.pixel_obs.sum() / x.pixel_exp.sum()) / (x.ring_obs.sum() / x.ring_exp.sum())
    assert np.isclose(want, s_ls.loc[label, 'center_pixel_over_ring'], rtol=1e-12), label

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
                     max_distance=max_d, shift_controls=0, backgrounds=[]), nproc=1)
sc = pd.read_csv(lsc['tables']['summary'], sep='\t').set_index('sample')
bc = pd.read_csv(lsc['tables']['by_set'], sep='\t')
assert set(bc.loop_set) == {'all', 'near', 'far'}, bc
for label in hand:
    assert np.isclose(sc.loc[label, 'center_oe'], s_ls.loc[label, 'center_oe'], rtol=1e-12), label   # same loops
for cls, path in (('near', 'near.bedpe'), ('far', 'far.bedpe')):
    alone = job(root / f'ls_{cls}', 'loop_strength.py', {'maps': maps, 'loops': str(root / path)},
                parameters('loop_strength', resolution=BIN, chroms=['chr1', 'chr2'], flank=FLANK, min_distance=min_d,
                           max_distance=max_d, shift_controls=0, backgrounds=[]), nproc=1)
    sa = pd.read_csv(alone['tables']['summary'], sep='\t').set_index('sample')
    for label in hand:
        row = bc[(bc.loop_set == cls) & (bc['sample'] == label)].iloc[0]
        for col in ('center_oe', 'center_oe_pixel', 'center_pixel_over_ring'):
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
assert sp['facts']['on_these_data'][0].startswith("the conditions' mean center_oe"), sp['facts'].get('on_these_data')
print('scaled_contacts, centre pixel, loop-set and distance-class checks pass')
