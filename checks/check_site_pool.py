"""site_track_profile pool=[numerator, denominator]: in scale_regions mode the set's centre is the numerator summed over
the set's bodies merged into one set of bases over the denominator summed the same way (a ratio of sums: overlapping
intervals count their shared bases once, so each contact end counts once), computed here directly from the bins; the
flanks the same over the two outermost windows of every site merged, less the bases of any body. It differs from
center_bp_weighted, the mean of the bins' ratios weighted by interval length, where bins hold different numbers of
contacts. With the spatial reading the pooled changes get an arm-block interval (here whole chromosomes)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN, FLANK = 1_000, 4_000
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
assert any('as one pool of contacts' in n and 'block interval' in n.split('as one pool of contacts')[1][:80]
           for n in r['notes']), r['notes']
try:
    job(root / 'bad', 'site_track_profile.py', {'tracks': tracks, 'sites': {'R': str(root / 'R.bed')}},
        dict(p, mode='reference_point'))
except ValueError as error:
    assert 'pool takes' in str(error)
else:
    raise AssertionError('pool in reference_point mode was accepted')
print('site_track_profile pool: the ratio of summed counts over the merged bodies and the flanks less the bodies, as '
      'computed directly, with an arm-block interval')
