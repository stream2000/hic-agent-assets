# image: macs3-3.0.4
"""track_peaks (runs in the macs3-3.0.4 image, which has no cooler or yaml: the job is written here, not by _fixture):
two replicate tracks of three chromosomes with planted strong, medium and weak peaks over a flat background, one broad
enrichment and one peak only the first replicate has (planted fold 20, 7 and 3 at the top; over MACS's background,
which holds the peak itself in its 10 kb, about 11, 5.4 and 2.6). At the main cutoff (4) each track's peaks are the strong and
medium ones, summits within 100 bp of the planted centre; the fold at a summit is the signal over max(genome mean, the
10 kb mean around it), computed here by hand; the cutoffs read across keep fewer sites as they rise and 2 adds the
weak ones, and each cutoff's set is a file of its own; combine shared drops the peak of one replicate, any keeps it; sites are centred on their summits; a bigWig
of the same track gives the same peaks as its bedGraph."""
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyBigWig

root = Path(sys.argv[1])
RECIPES = Path(__file__).resolve().parents[2] / 'recipes'
SIZE, STEP = 200_000, 50
CHROMS = ['chr1', 'chr2', 'chr3']
PARAMS = dict(fold_cutoff=4,      # the check's main cutoff (the measure's default is 2)
              cutoffs=[2, 3, 4, 6, 8], combine='shared', step=50, local_bp=10_000, min_length=200,
                max_gap=30, chroms='all_nuclear')
STRONG = [20_000, 70_000, 140_000]
MEDIUM = [45_000, 110_000, 170_000]
WEAK = [95_000, 125_000]
ONLY_A = 60_000            # a strong peak on chr2 the second replicate lacks
BROAD = (150_000, 158_000)  # a 4x enrichment 8 kb wide on chr3: its own local background halves it


def track(seed, only_a):
    rng = np.random.default_rng(seed)
    rows = []
    for c in CHROMS:
        pos = np.arange(0, SIZE, STEP)
        v = 10 * rng.gamma(50, 1 / 50, len(pos))
        for centre, fold in [(x, 20) for x in STRONG] + [(x, 7) for x in MEDIUM] + [(x, 3) for x in WEAK] \
                + ([(ONLY_A, 20)] if only_a and c == 'chr2' else []):
            hit = np.abs(pos + STEP // 2 - centre) <= 250
            v[hit] = 10 * fold * (1 - np.abs(pos[hit] + STEP // 2 - centre) / 1000)
        if c == 'chr3':
            v[(pos >= BROAD[0]) & (pos < BROAD[1])] *= 4
        rows.append(pd.DataFrame({'chrom': c, 'start': pos, 'end': pos + STEP, 'value': v}))
    return pd.concat(rows, ignore_index=True)


def job(name, inputs, **params):
    folder = root / name
    (folder / 'tmp').mkdir(parents=True, exist_ok=True)
    payload = {'inputs': inputs, 'params': {**PARAMS, **params}, 'references': {}, 'tmp': str(folder / 'tmp'),
               'out_dir': str(folder / 'out'), 'result': str(folder / 'result.json'), 'nproc': 1}
    (folder / 'job.json').write_text(json.dumps(payload))
    sys.path.insert(0, str(RECIPES))
    with patch.object(sys, 'argv', [str(RECIPES / 'track_peaks.py'), str(folder / 'job.json')]):
        runpy.run_path(str(RECIPES / 'track_peaks.py'), run_name='__main__')
    r = json.loads((folder / 'result.json').read_text())
    return r, {k: pd.read_csv(v, sep='\t') for k, v in r['tables'].items()}


a, b = track(1, True), track(2, False)
a.to_csv(root / 'a.bdg', sep='\t', header=False, index=False)
b.to_csv(root / 'b.bdg', sep='\t', header=False, index=False)
bw = pyBigWig.open(str(root / 'a.bw'), 'w')
bw.addHeader([(c, SIZE) for c in CHROMS])
for c in CHROMS:
    part = a[a.chrom == c]
    bw.addEntries([c] * len(part), part.start.tolist(), ends=part.end.tolist(), values=part.value.astype(float).tolist())
bw.close()

r, t = job('one', {'tracks': {'A': str(root / 'a.bdg')}})
peaks = t['peaks']
planted = {(c, x) for c in CHROMS for x in STRONG + MEDIUM} | {('chr2', ONLY_A)}
found = {(c, x) for c in CHROMS for x in STRONG + MEDIUM + WEAK + [ONLY_A]
         if ((peaks.chrom == c) & ((peaks.summit - x).abs() <= 100)).any()}
assert found == planted, (sorted(found ^ planted), peaks)
assert len(peaks) == len(planted), peaks          # the broad 4x enrichment is not a peak over its own 10 kb background
# the fold at a summit: the step's signal over max(genome mean, the mean over 10 kb centred), by hand
genome = a.value.mean()
for row in peaks.head(4).itertuples():
    part = a[a.chrom == row.chrom].reset_index(drop=True)
    i = row.summit // STEP
    local = part.value[max(i - 100, 0):i + 101].mean()
    assert np.isclose(row.fold, part.value[i] / max(genome, local), rtol=1e-4), (row, part.value[i], genome, local)
by = t['by_cutoff']
n = by.set_index('cutoff').n_sites
assert list(by.cutoff) == [2, 3, 4, 6, 8] and by.main.tolist() == [0, 0, 1, 0, 0], by
assert n[2] == len(planted) + 3 * len(WEAK) and n[4] == len(planted) and n[6] == n[8] == 3 * len(STRONG) + 1, by
sites = t['sites']
assert ((sites.start + sites.end) // 2 - sites.summit).abs().max() <= 1, sites
line = r['facts']['on_these_data'][0]
assert line.startswith('sites (peaks of A) by fold cutoff: 2: ') and f'4: {len(planted)} (main)' in line, line
assert f'at the main cutoff 4 and at 3 and 6 ({len(planted)} and {3 * len(STRONG) + 1} sites)' in line, line
# every cutoff's set beside sites.tsv (the call's files), the main one equal to sites.tsv, each with its count
files = r['files']
assert sorted(files) == [f'sites_at_fold{c:g}' for c in (2, 3, 4, 6, 8)], files
for c in (2, 3, 4, 6, 8):
    at = pd.read_csv(files[f'sites_at_fold{c:g}'], sep='\t')
    assert len(at) == n[c] and list(at.columns) == list(sites.columns), (c, at)
assert pd.read_csv(files['sites_at_fold4'], sep='\t').equals(sites)
assert 'give it in the answer at each of them' in line and 'site_sets={fold4: sites_at/fold4.tsv, fold3: sites_at/fold3.tsv, fold6: sites_at/fold6.tsv} with site_sets_combine each' in line, line

r, t = job('shared', {'tracks': {'A': str(root / 'a.bdg'), 'B': str(root / 'b.bdg')}})
sites = t['sites']
assert f'4: {len(planted) - 1} ({(len(planted) - 1) / len(planted):.0%} of A kept) (main)' in r['facts']['on_these_data'][0]
assert len(sites) == len(planted) - 1 and not ((sites.chrom == 'chr2') & ((sites.summit - ONLY_A).abs() <= 100)).any()
assert set(t['peaks'].track) == {'A', 'B'} and sites.tracks.eq('A,B').all()
assert f'of the {len(planted)} peaks of A have a peak of every other track overlapping by half (shared)' in r['facts']['on_these_data'][1]
r, t = job('any', {'tracks': {'A': str(root / 'a.bdg'), 'B': str(root / 'b.bdg')}}, combine='any')
assert len(t['sites']) == len(planted), t['sites']

r, t = job('bigwig', {'tracks': {'A': str(root / 'a.bw')}})
p1 = pd.read_csv(root / 'one' / 'out' / 'peaks.tsv', sep='\t')
assert t['peaks'][['chrom', 'start', 'end', 'summit']].equals(p1[['chrom', 'start', 'end', 'summit']]), (t['peaks'], p1)
print('ok track_peaks: planted peaks, MACS background by hand, cutoffs across with a site file each, shared and any, bigWig = bedGraph')
