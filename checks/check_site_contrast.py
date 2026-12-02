"""site_track_profile contrast: with a genome-wide shift per library and a bump at each of two site sets, the change
at the centre carries the shift, the change against the flanks is the bump change, the change against the other set
is the difference of the two bump changes; the library-pair range uses the registered pairs when every sample names
one, else every condition x reference library; compare_to must name a set of the call."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN = 1_000
shift = {'WT1': 0.0, 'WT2': 0.2, 'KO1': 0.5, 'KO2': 0.9}       # genome-wide level of each library
bump_a = {'WT1': 1.0, 'WT2': 1.2, 'KO1': 0.7, 'KO2': 0.6}      # extra at set A sites
bump_b = {'WT1': 0.5, 'WT2': 0.5, 'KO1': 0.5, 'KO2': 0.3}      # extra at set B sites
a_sites, b_sites = [20_000, 40_000], [70_000, 85_000]
tracks = []
for s in shift:
    start = np.arange(0, 100) * BIN
    v = np.full(len(start), shift[s])
    v[np.isin(start, a_sites)] += bump_a[s]
    v[np.isin(start, b_sites)] += bump_b[s]
    path = root / f'{s}.tsv'
    pd.DataFrame({'chrom': 'chr1', 'start': start, 'end': start + BIN, 'value': v}).to_csv(path, sep='\t', index=False)
    tracks.append({'label': s, 'group': s[:2], 'path': str(path), 'pair_with': {'KO1': 'WT1', 'KO2': 'WT2'}.get(s, '')})
for name, pos in (('A', a_sites), ('B', b_sites)):
    pd.DataFrame({'chrom': 'chr1', 'start': pos, 'end': [x + BIN for x in pos]}).to_csv(root / f'{name}.bed', sep='\t',
                                                                                       index=False, header=False)
sites = {'A': str(root / 'A.bed'), 'B': str(root / 'B.bed')}
p = parameters('site_track_profile', flank=5000, grid='track_bins', reference_condition='WT', compare_to='B', column='value')
r = job(root / 'paired', 'site_track_profile.py', {'tracks': tracks, 'sites': sites}, p)
c = pd.read_csv(r['tables']['contrast'], sep='\t').set_index(['set', 'reading'])
ko, wt = ('KO1', 'KO2'), ('WT1', 'WT2')
mean = lambda d, xs: np.mean([d[x] for x in xs])
want = {('A', 'center'): mean(shift, ko) + mean(bump_a, ko) - mean(shift, wt) - mean(bump_a, wt),
        ('A', 'vs_flanks'): mean(bump_a, ko) - mean(bump_a, wt),
        ('A', 'vs B'): (mean(bump_a, ko) - mean(bump_b, ko)) - (mean(bump_a, wt) - mean(bump_b, wt)),
        ('B', 'vs_flanks'): mean(bump_b, ko) - mean(bump_b, wt)}
for key, value in want.items():
    assert np.isclose(c.loc[key, 'change'], value), (key, c.loc[key, 'change'], value)
pairs = [((bump_a[k] - bump_b[k]) - (bump_a[w] - bump_b[w])) for k, w in (('KO1', 'WT1'), ('KO2', 'WT2'))]
row = c.loc[('A', 'vs B')]
assert row.n_pairs == 2 and np.isclose(row.pair_min, min(pairs)) and np.isclose(row.pair_max, max(pairs)), row
assert row.pairing.startswith('registered pairs') and ('B', 'vs B') not in c.index
assert c.loc[('A', 'center'), 'n_pairs_above_zero'] == 2 and c.loc[('A', 'vs_flanks'), 'n_pairs_below_zero'] == 2
assert any(n.startswith('A, KO vs WT: change at the centre') and 'against B' in n for n in r['notes']), r['notes']
# the vs_flanks change at the flank and its halvings (5 bins: 5, 2, 1): the bumps sit on the site bins only, so every
# width gives the same change; the row at the flank is the contrast's vs_flanks row, interval included
w = pd.read_csv(r['tables']['contrast_by_flank'], sep='\t')
assert sorted(set(w.flank)) == [1000, 2000, 5000] and w.reading.eq('vs_flanks').all(), w
at = w[w.flank.eq(5000)].set_index('set')
for name in ('A', 'B'):
    row = c.loc[(name, 'vs_flanks')]
    assert np.isclose(at.loc[name, 'change'], row.change), (name, at.loc[name].to_dict(), row.to_dict())
    assert np.isclose(at.loc[name, 'block_low'], row.block_low, equal_nan=True)
    assert np.isclose(at.loc[name, 'block_high'], row.block_high, equal_nan=True)
assert np.allclose(w[w.set.eq('A')].change, want[('A', 'vs_flanks')])
# a KO change that spreads one bin around the A sites moves the 1 kb flanks with it: the change against them is
# smaller by the spread, the 2 kb and 5 kb flanks do not see it
spread = 0.3
for t in tracks:
    if t['group'] == 'KO':
        x = pd.read_csv(t['path'], sep='\t')
        x.loc[x.start.isin([a + d for a in a_sites for d in (-BIN, BIN)]), 'value'] += spread
        t['path'] = str(root / f"{t['label']}_spread.tsv")
        x.to_csv(t['path'], sep='\t', index=False)
w = pd.read_csv(job(root / 'spread', 'site_track_profile.py', {'tracks': tracks, 'sites': sites}, p)['tables']
                ['contrast_by_flank'], sep='\t')
a = w[w.set.eq('A')].set_index('flank').change
assert np.isclose(a[1000], want[('A', 'vs_flanks')] - spread) and np.allclose(a[[2000, 5000]], want[('A', 'vs_flanks')]), a
for t in tracks:
    t['path'] = t['path'].replace('_spread', '')
# without registered pairs: every KO x WT library
for t in tracks:
    t['pair_with'] = ''
r = job(root / 'unpaired', 'site_track_profile.py', {'tracks': tracks, 'sites': sites}, p)
c = pd.read_csv(r['tables']['contrast'], sep='\t').set_index(['set', 'reading'])
assert c.loc[('A', 'vs_flanks'), 'n_pairs'] == 4 and c.loc[('A', 'vs_flanks'), 'pairing'].startswith('every KO x WT')
# compare_to must name a set of the call
try:
    job(root / 'bad', 'site_track_profile.py', {'tracks': tracks, 'sites': sites}, dict(p, compare_to='C'))
    raise AssertionError('compare_to C should fail')
except ValueError as e:
    assert 'compare_to' in str(e)
print('site_track_profile contrast checks pass')

# a choice the site files cannot carry says so on its Choices line (facts not_read): these BED sites have no strand and
# no summit, so use_strand reads genome order and reference=summit reads the centre
assert r['facts']['not_read'] == {'use_strand': 'no site has a strand (+ or -) in every set: read in genome order'}, r['facts']
s = job(root / 'summit', 'site_track_profile.py', {'tracks': tracks, 'sites': sites},
        {**p, 'reference': 'summit', 'use_strand': False})
assert s['facts']['not_read'] == {'reference': 'no site has a summit (narrowPeak column 10 or a peak column) in every '
                                               'set: read at the centre'}, s['facts']
