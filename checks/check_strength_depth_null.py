"""compartment_strength's depth-matched null (depth_draws=1 redoes the measure on maps drawn to the lowest cis depth,
recomputing a track given as a compartment_eigenvector result): on two synthetic maps of one pattern, one deep and one
shallow, the deep map drawn by map_draw to the shallow map's cis contacts reads its own-track strength near the
shallow map's, so the full-depth difference is depth, not pattern; a track kept at full depth on the drawn map (a
track given as a file, which the branch does not redo) reads another number. The grouping in the facts is named from
the track's source: own, baseline (another sample's E1, or a map pooled within one condition), pooled (over two or
more conditions), unknown (a file of no library job)."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import job, parameters, result_table

root = Path(sys.argv[1])
BIN, N = 10_000, 150
rng = np.random.default_rng(11)


def blocks(n):
    out, sign = [], 1
    while len(out) < n:
        out += [sign] * int(rng.integers(6, 18))
        sign = -sign
    return np.array(out[:n], float)


chroms = ('chr1', 'chr2')
s = np.concatenate([blocks(N) for _ in chroms])
ids = np.repeat(np.arange(len(chroms)), N)
pos = np.tile(np.arange(N), len(chroms))
i, j = np.triu_indices(len(s))
cis = ids[i] == ids[j]
i, j = i[cis], j[cis]
lam = 300.0 / (np.abs(pos[i] - pos[j]) + 1) * np.exp(0.3 * s[i] * s[j])
bins = cooler.binnify(pd.Series({c: N * BIN for c in chroms}), BIN)
gc = bins[['chrom', 'start', 'end']].assign(GC=0.45 + 0.05 * s)
gc.to_parquet(root / 'gc.parquet', index=False)
refs = {'gc': str(root / 'gc.parquet')}


def make(name, scale):
    counts = rng.poisson(lam * scale)
    keep = counts > 0
    path = root / f'{name}.cool'
    cooler.create_cooler(str(path), bins, pd.DataFrame({'bin1_id': i[keep], 'bin2_id': j[keep],
                                                        'count': counts[keep].astype(np.int32)}))
    clr = cooler.Cooler(str(path))
    cooler.balance_cooler(clr, ignore_diags=2, cis_only=True, store=True)
    return clr


deep, shallow = make('deep', 1.0), make('shallow', 0.05)
targets = {c: int(shallow.matrix(balance=False).fetch(c).sum()) for c in chroms}
drawn = cooler.Cooler(job(root / 'draw', 'map_draw.py', {'map': deep.uri},
                          {'targets': targets, 'seed': 0, 'weight': 'weight'})['files']['cool'])


def e1(name, clr):
    p = parameters('compartment_eigenvector', chroms='all', resolution=BIN, view='chrom')
    return job(root / f'e1-{name}', 'e1.py', {'map': clr.uri}, p, refs)['tables']['e1']


def strength(name, clr, track):
    p = parameters('compartment_strength', chroms='autosomes', resolution=BIN, view='chrom', n_groups=10)
    return float(result_table(job(root / f's-{name}', 'saddle.py', {'map': clr.uri, 'track': track}, p, refs),
                              'strength').iloc[0].strength)


tracks = {'deep': e1('deep', deep), 'shallow': e1('shallow', shallow), 'drawn': e1('drawn', drawn)}
own = {n: strength(n, c, tracks[n]) for n, c in (('deep', deep), ('shallow', shallow), ('drawn', drawn))}
kept = strength('drawn-kept', drawn, tracks['deep'])
full_gap, equal_gap = own['deep'] - own['shallow'], own['drawn'] - own['shallow']
assert abs(equal_gap) < 0.5 * abs(full_gap), (own, kept)
assert abs(kept - own['drawn']) > abs(equal_gap), (own, kept)
from saddle import grouping_of

job_dir = '/w/jobs/{}/{}-0123456789abcdef/out/{}'
e1_path = job_dir.format('compartment_eigenvector', 's1', 'e1.tsv')
pooled = lambda conds: pd.DataFrame({'E1': [0.1], 'pooled_conditions': [conds]})
assert grouping_of(e1_path, None, 's1')[0] == 'own'
assert grouping_of(e1_path, None, 's2') == ('baseline', 'the E1 of s1')
assert grouping_of(job_dir.format('compartment_baseline', 'pooled', 'reference.tsv'), pooled('a | b'), 's1')[0] == 'pooled'
assert grouping_of(job_dir.format('compartment_baseline', 'reference', 'reference.tsv'), pooled('a'), 's1')[0] == 'baseline'
assert grouping_of('/data/track.tsv', pooled('a'), 's1')[0] == 'unknown'
facts = job(root / 's-label', 'saddle.py', {'map': drawn.uri, 'track': tracks['deep']},
            parameters('compartment_strength', chroms='autosomes', resolution=BIN, view='chrom', n_groups=10), refs)['facts']
assert facts['grouping'] == 'unknown', facts
print('ok')
