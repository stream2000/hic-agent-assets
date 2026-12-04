"""compartment_segments: a run is a stretch of adjacent bins of one class; it is a segment with min_bins bins or more and
the other class right next to it on both sides (a chromosome end, a gap or an unclassified bin is no bound); the
centre and the edges are the parts round(i * n / pieces) of its bins; a headerless BED of labels gives the same
segments as a signed E1 table; require_bounded false keeps unbounded runs; min_bins below pieces is refused. On a
random track the segments equal a direct run-length segmentation written here. site_track_profile reads the centre
and edge tables as site sets: a change put on the A edge bins only is the change of A_edge against A_centre."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import job, parameters

root = Path(sys.argv[1])
W = 1000
nan = np.nan
# chr1: B B | A x7 (bounded) | B x6 (then an unclassified bin: unbounded right) | . | A x4 (short, chromosome end)
# chr2: A x3 (short) | B x5 (bounded) | A x3 (gap after: unbounded) | (bin 11 missing) | B x6 (gap before) | A A
chr1 = [-1, -1] + [1] * 7 + [-1] * 6 + [nan] + [1] * 4
chr2 = [1] * 3 + [-1] * 5 + [1] * 3 + [None] + [-1] * 6 + [1, 1]
rows = [('chr1', i * W, (i + 1) * W, s) for i, s in enumerate(chr1)]
rows += [('chr2', i * W, (i + 1) * W, s) for i, s in enumerate(chr2) if s is not None]
e1 = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'E1'])
e1.to_csv(root / 'e1.tsv', sep='\t', index=False)
lab = e1.assign(label=[('Strong A' if s > 0 else 'B1') if s == s else 'NA' for s in e1.E1])
lab[['chrom', 'start', 'end', 'label']].to_csv(root / 'labels.bed', sep='\t', index=False, header=False)


def table(r, name):
    return pd.read_csv(r['tables'][name], sep='\t')


def spans(t):
    return [(c, int(s), int(e)) for c, s, e in zip(t.chrom, t.start, t.end)]


p = parameters('compartment_segments')
assert (p['min_bins'], p['pieces'], p['require_bounded']) == (5, 5, True), p
r = job(root / 'e1', 'compartment_segments.py', {'track': str(root / 'e1.tsv')}, p)
seg = table(r, 'segments')
assert len(seg) == 9, seg
used = seg[seg.used]
assert spans(used) == [('chr1', 2000, 9000), ('chr2', 3000, 8000)], used
b6 = seg[(seg.chrom == 'chr1') & (seg.start == 9000)].iloc[0]
assert b6.bins == 6 and b6.bounded_left and not b6.bounded_right and 'bounded' in b6.why_not, b6
a4 = seg[(seg.chrom == 'chr1') & (seg.start == 16000)].iloc[0]
assert not a4.bounded_left and not a4.bounded_right and 'fewer than 5' in a4.why_not, a4
gap = seg[(seg.chrom == 'chr2') & (seg.start == 12000)].iloc[0]
assert not gap.bounded_left and gap.bounded_right, gap
# A, 7 bins in fifths: bounds 0 1 3 4 6 7, centre bin 3 of the run, edges bins 0 and 6
assert spans(table(r, 'A_whole')) == [('chr1', 2000, 9000)]
assert spans(table(r, 'A_centre')) == [('chr1', 5000, 6000)]
assert spans(table(r, 'A_edge')) == [('chr1', 2000, 3000), ('chr1', 8000, 9000)]
assert list(table(r, 'A_edge').name) == ['chr1:2000-9000'] * 2
# B, 5 bins: one bin a part
assert spans(table(r, 'B_centre')) == [('chr2', 5000, 6000)]
assert spans(table(r, 'B_edge')) == [('chr2', 3000, 4000), ('chr2', 7000, 8000)]
cl = table(r, 'classes').set_index('class')
assert cl.loc['A', 'runs'] == 5 and cl.loc['A', 'segments'] == 1 and cl.loc['A', 'short'] == 4, cl
assert cl.loc['B', 'runs'] == 4 and cl.loc['B', 'segments'] == 1 and cl.loc['B', 'unbounded'] == 3, cl
assert np.isclose(cl.loc['A', 'share_bins_in_segments'], 7 / 19), cl
assert r['facts']['segments'] == {'A': 1, 'B': 1}, r['facts']

# the labels give the same segments
r2 = job(root / 'lab', 'compartment_segments.py', {'track': str(root / 'labels.bed')}, p)
assert spans(table(r2, 'segments')[table(r2, 'segments').used]) == spans(used)

# quarters: bounds 0 2 4 5 7, the centre the middle two parts (bins 2-4 of the run), the edges two bins and two bins
r3 = job(root / 'q', 'compartment_segments.py', {'track': str(root / 'e1.tsv')}, {**p, 'pieces': 4})
assert spans(table(r3, 'A_centre')) == [('chr1', 4000, 7000)], table(r3, 'A_centre')
assert spans(table(r3, 'A_edge')) == [('chr1', 2000, 4000), ('chr1', 7000, 9000)]

# unbounded runs kept: the six-bin B runs on both chromosomes come in
r4 = job(root / 'u', 'compartment_segments.py', {'track': str(root / 'e1.tsv')}, {**p, 'require_bounded': False})
assert spans(table(r4, 'B_whole')) == [('chr1', 9000, 15000), ('chr2', 3000, 8000), ('chr2', 12000, 18000)]

for bad, word in (({'min_bins': 4}, 'below pieces'), ({'pieces': 2, 'min_bins': 5}, '3 or more')):
    try:
        job(root / f'bad{len(word)}', 'compartment_segments.py', {'track': str(root / 'e1.tsv')}, {**p, **bad})
    except ValueError as e:
        assert word in str(e), e
    else:
        raise AssertionError(f'{bad} accepted')

# a random track against a direct run-length segmentation
rng = np.random.default_rng(3)
n = 400
v = np.where(rng.random(n) < 0.03, np.nan, np.sign(np.sin(np.arange(n) / 4.0) + rng.normal(0, 0.4, n)))
t = pd.DataFrame({'chrom': 'chr3', 'start': np.arange(n) * W, 'end': np.arange(1, n + 1) * W, 'E1': v})
t = t.drop(index=[100, 250])      # two gaps
t.to_csv(root / 'rand.tsv', sep='\t', index=False)
cls = [0 if x != x else int(x) for x in t.E1]
starts = list(t.start)
groups, i = [], 0
for key, g in itertools.groupby(range(len(cls)), key=lambda j: (cls[j], j - starts[j] // W)):
    g = list(g)
    groups.append((key[0], g[0], g[-1]))
want = []
for a, (c, lo, hi) in enumerate(groups):
    if c == 0 or hi - lo + 1 < 5:
        continue
    left = a > 0 and groups[a - 1][0] == -c and groups[a - 1][2] == lo - 1 and starts[lo] - starts[lo - 1] == W
    right = a + 1 < len(groups) and groups[a + 1][0] == -c and groups[a + 1][1] == hi + 1 \
        and starts[hi + 1] - starts[hi] == W
    if left and right:
        want.append(('chr3', starts[lo], starts[hi] + W))
r5 = job(root / 'rand', 'compartment_segments.py', {'track': str(root / 'rand.tsv')}, p)
got = table(r5, 'segments')
got = spans(got[got.used])
assert got == want and len(want) > 10, (len(got), len(want))

# the tables are site sets for site_track_profile: KO adds 0.5 on the A edge bins only
edges = table(r5, 'A_edge')
on_edge = np.zeros(len(t), bool)
for c, a, b in spans(edges):
    on_edge |= (t.start.to_numpy() >= a) & (t.end.to_numpy() <= b)
tracks = []
for s in ('WT1', 'WT2', 'KO1', 'KO2'):
    x = t.assign(value=t.E1.fillna(0) + np.where(on_edge & s.startswith('KO'), 0.5, 0.0))
    x[['chrom', 'start', 'end', 'value']].to_csv(root / f'{s}.tsv', sep='\t', index=False)
    tracks.append({'label': s, 'group': s[:2], 'path': str(root / f'{s}.tsv')})
sites = {name: r5['tables'][name] for name in ('A_centre', 'A_edge')}
sp = parameters('site_track_profile', mode='scale_regions', flank=2000, bin_size=W, body_bins=1, column='value',
                reference_condition='WT', compare_to='A_centre', permutations=0)
c = pd.read_csv(job(root / 'profile', 'site_track_profile.py', {'tracks': tracks, 'sites': sites}, sp)['tables']
                ['contrast'], sep='\t').set_index(['set', 'reading'])
assert np.isclose(c.loc[('A_edge', 'vs A_centre'), 'change'], 0.5), c
assert np.isclose(c.loc[('A_centre', 'center'), 'change'], 0.0), c
print('ok', len(want), 'random segments')
