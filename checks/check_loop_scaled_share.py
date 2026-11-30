"""scaled_contacts (the centre pixels' share of the whole map, every map scaled to 100 million balanced cis contacts):
loop_strength, site_pair_contacts and loop_anchor_pair_contacts give the same number on the same pairs, and it equals
the hand computation from the dense balanced matrices (centre pixels of the pairs finite in every map, per pixel, over
the map's finite balanced upper-triangle cis total). loop_strength also counts the loops given, measured and left out."""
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
print('scaled_contacts checks pass')
