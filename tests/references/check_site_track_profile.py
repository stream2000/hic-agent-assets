"""site_track_profile, each change computed directly from the bins:
- contrast: with a genome-wide shift per library and a bump at each of two site sets, the change at the centre carries
  the shift, the change against the flanks is the bump change, the change against the other set is the difference of
  the two bump changes; contrast_by_flank's own flank is the vs_flanks row, and a change spreading one bin round the
  sites moves only the narrowest flank; a flank that is not whole bins is read at the nearest whole number of bins,
  half a bin up (flank_bp); the library-pair range uses the registered pairs when every sample names one,
  else every condition x reference library; compare_to must name a set of the call; a choice the site files cannot
  carry (strand, summit) is named in facts not_read;
- pool=[numerator, denominator] in scale_regions mode: the set's centre is the numerator summed over the set's bodies
  merged into one set of bases over the denominator summed the same way (overlapping intervals count their shared bases
  once), the flanks the same over the two outermost windows of every site merged less the bases of any body; it differs
  from center_bp_weighted; the pooled changes get an arm-block interval; pool in reference_point mode is refused."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _fixture import job, parameters
from site_track_profile import flank_bins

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
assert 'A against B: exact coordinates 0/2, overlap of at least 1 bp 0/2' in r['facts']['on_these_data'][0]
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
assert np.allclose(w[w.set.eq('A')].change, want[('A', 'vs_flanks')]) and w.flank_bp.eq(w.flank).all()
# a flank that is not whole bins is read on the grid as the insulation window is (4.5 bins: 5, half a bin up): the
# same windows as flank=5000, the main row named by the call's flank and flank_bp the width read
off = job(root / 'flank-off-grid', 'site_track_profile.py', {'tracks': tracks, 'sites': sites}, dict(p, flank=4500))
pd.testing.assert_frame_equal(pd.read_csv(off['tables']['contrast'], sep='\t'), pd.read_csv(r['tables']['contrast'], sep='\t'))
wo = pd.read_csv(off['tables']['contrast_by_flank'], sep='\t')
assert sorted(set(wo.flank)) == [1000, 2000, 4500] and sorted(set(wo.flank_bp)) == [1000, 2000, 5000], wo
assert np.allclose(wo.change, w.change) and wo.loc[wo.flank.eq(4500), 'flank_bp'].eq(5000).all()
assert pd.read_csv(off['tables']['summary'], sep='\t').flank_bp.eq(5000).all() and off['facts']['flank_bp'] == 5000
assert flank_bins(500_000, 40_000) == 13 and flank_bins(480_000, 40_000) == 12   # 500 kb at 40 kb: 520 kb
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
# a choice the site files cannot carry is named in facts not_read: these BED sites have no strand and no summit
assert set(r['facts']['not_read']) == {'use_strand'}, r['facts']
s = job(root / 'summit', 'site_track_profile.py', {'tracks': tracks, 'sites': sites},
        {**p, 'reference': 'summit', 'use_strand': False})
assert set(s['facts']['not_read']) == {'reference'}, s['facts']


def pooled(root, BIN):
    FLANK = 4_000
    rng = np.random.default_rng(3)
    start = np.arange(0, 120) * BIN
    CHROMS = ['chr1', 'chr2', 'chr3', 'chr4']
    # two overlapping intervals (20-30 kb and 25-35 kb share 5 bins); 12-17 kb's outer downstream window (20-21 kb) lies
    # in a body and 20-35 kb's outer upstream window (16-17 kb) in another: those bases are body, not flank
    intervals = [(12_000, 17_000), (20_000, 30_000), (25_000, 35_000), (60_000, 64_000), (90_000, 108_000)]
    tracks, frames = [], {}
    for s, extra in (('WT1', 0.00), ('KO1', 0.05)):
        parts = []
        for c in CHROMS:
            coverage = rng.integers(50, 400, len(start)).astype(float)
            share = 0.15 + 0.05 * rng.random(len(start))
            for lo, hi in intervals:
                share[(start >= lo) & (start < hi)] += extra * rng.random()
            trans = np.round(coverage * share)
            parts.append(pd.DataFrame({'chrom': c, 'start': start, 'end': start + BIN, 'icf': trans / coverage,
                                       'trans': trans, 'coverage': coverage}))
        frame = pd.concat(parts, ignore_index=True)
        frame.loc[5, ['trans']] = np.nan                    # a bin with one count only: in neither sum
        frame.to_csv(root / f'{s}.tsv', sep='\t', index=False)
        frames[s] = frame
        tracks.append({'label': s, 'group': s[:2], 'path': str(root / f'{s}.tsv'), 'pair_with': 'WT1' if s == 'KO1' else ''})
    pd.DataFrame([(c, lo, hi) for c in CHROMS for lo, hi in intervals]).to_csv(root / 'R.bed', sep='\t', index=False,
                                                                               header=False)
    p = parameters('site_track_profile', mode='scale_regions', flank=FLANK, column='icf', reference_condition='WT',
                   pool=['trans', 'coverage'], permutation='circular_shift', permutations=200, seed=1)
    r = job(root / 'job', 'site_track_profile.py', {'tracks': tracks, 'sites': {'R': str(root / 'R.bed')}}, p)
    summ = pd.read_csv(r['tables']['summary'], sep='\t').set_index('sample')


    def direct(f):
        body = np.zeros(len(f), bool)
        for lo, hi in intervals:
            body |= (f.start >= lo).to_numpy() & (f.start < hi).to_numpy()      # a bin once however many bodies hold it
        ends = np.zeros(len(f), bool)
        for lo, hi in intervals:                # the outermost window on each side: the bin flank - bin_size .. flank away
            ends |= (f.start == lo - FLANK).to_numpy() | (f.start == hi + FLANK - BIN).to_numpy()
        ends &= ~body
        ok = f.trans.notna().to_numpy() & f.coverage.notna().to_numpy()
        return (f.trans[body & ok].sum() / f.coverage[body & ok].sum(),
                f.trans[ends & ok].sum() / f.coverage[ends & ok].sum())


    def by_site(f):
        # the old sum over sites: each site's bins summed on their own (overlapping bodies twice)
        n = d = 0.0
        for lo, hi in intervals:
            on = (f.start >= lo).to_numpy() & (f.start < hi).to_numpy() & f.trans.notna().to_numpy()
            n, d = n + f.trans[on].sum(), d + f.coverage[on].sum()
        return n / d


    for s, f in frames.items():
        centre, flank = direct(f)
        assert np.isclose(summ.loc[s, 'center_pooled'], centre, rtol=1e-9), (s, summ.loc[s].to_dict(), centre)
        assert np.isclose(summ.loc[s, 'flank_mean_pooled'], flank, rtol=1e-9), (s, summ.loc[s].to_dict(), flank)
        assert not np.isclose(summ.loc[s, 'center_pooled'], by_site(f), rtol=1e-6)
        assert not np.isclose(summ.loc[s, 'center_pooled'], summ.loc[s, 'center_bp_weighted'], rtol=1e-6)
    c = pd.read_csv(r['tables']['contrast'], sep='\t').set_index(['set', 'reading'])
    assert np.isclose(c.loc[('R', 'center_pooled'), 'change'], summ.loc['KO1', 'center_pooled'] - summ.loc['WT1', 'center_pooled'])
    # the per-sample value of vs_flanks_pooled, so compare can read it over samples (one sample a condition here)
    flanks = summ.center_minus_flank_pooled
    assert np.isclose(c.loc[('R', 'vs_flanks_pooled'), 'change'], flanks['KO1'] - flanks['WT1'])
    for reading in ('center_pooled', 'vs_flanks_pooled'):
        row = c.loc[('R', reading)]
        assert row.n_blocks == len(CHROMS) and np.isfinite(row.block_low) and row.block_low < row.block_high, row.to_dict()
        assert row.block_low <= row.change <= row.block_high, row.to_dict()
        assert 'p_perm' not in row or not np.isfinite(row.p_perm)
    try:
        job(root / 'bad', 'site_track_profile.py', {'tracks': tracks, 'sites': {'R': str(root / 'R.bed')}},
            dict(p, mode='reference_point'))
    except ValueError as error:
        assert 'pool takes' in str(error)
    else:
        raise AssertionError('pool in reference_point mode was accepted')


(root / 'pool').mkdir()
pooled(root / 'pool', BIN)
print('ok')

# The same sites with both chromosome parts and with each part supplied on its own.
data = Path(__file__).resolve().parents[1] / 'data/site_track_profile'
part_tracks = [{'label': label, 'group': label, 'path': str(data / f'parts-{label}.tsv'),
                'pair_with': 'WT' if label == 'KO' else ''} for label in ('WT', 'KO')]
part_params = parameters('insulation_profile', flank=5000, reference_condition='WT')
mixed_sites = data / 'parts.bed'
mixed = job(root / 'parts-mixed', 'site_track_profile.py', {'tracks': part_tracks, 'sites': {'A': str(mixed_sites)}},
            part_params)
parts = pd.read_csv(mixed['tables']['parts'], sep='\t')
bed = pd.read_csv(mixed_sites, sep='\t', header=None)
for chrom, part, n_effective, change in (('chr1', 'autosomes', 2, -1), ('chrX', 'chrX', 1, 1)):
    bed_path = root / f'{chrom}.bed'
    bed[bed[0].eq(chrom)].to_csv(bed_path, sep='\t', index=False, header=False)
    single = job(root / f'parts-{chrom}', 'site_track_profile.py',
                 {'tracks': part_tracks, 'sites': {'A': str(bed_path)}}, part_params)
    assert 'parts' not in single['tables']
    sample_rows = parts[parts.part.eq(part) & parts.row_type.eq('sample')]
    change_rows = parts[parts.part.eq(part) & parts.row_type.eq('contrast')]
    assert sample_rows.n_sites_with_center.eq(n_effective).all()
    assert change_rows.change.eq(change).all() and change_rows.n_pairs.eq(1).all()
    for wanted, actual in ((pd.read_csv(single['tables']['summary'], sep='\t'), sample_rows),
                           (pd.read_csv(single['tables']['contrast'], sep='\t'), change_rows)):
        columns = wanted.columns.intersection(actual.columns)
        pd.testing.assert_frame_equal(wanted[columns], actual[columns].reset_index(drop=True), check_dtype=False)

print('site_track_profile parts: autosomes and X reproduce the corresponding single-part calls')
