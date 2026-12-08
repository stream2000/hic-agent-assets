# image: hmmlearn-0.2.2
"""dihmm_domains hands over its directionality index as the track table, and site_track_profile reads it per sample
(runs in the hmmlearn-0.2.2 image, which has no yaml to read a row: the jobs are written here, not by _fixture).
Two toy maps of nested-free domains (25 bins, one condition each, Poisson counts): the track table has a row per bin
with chrom start end upstream downstream di, and its sums and DI equal Dixon's Eq. 1 computed here on the dense map
(each flank cut at the chromosome ends, as DI_from_matrix.pl). The domains table stays the result's first output, so a
result given whole still gives the domains to the boundary measures. Given the two track tables as a list of
{label, group, path} (the form the core hands a dihmm_domains result given whole as tracks=, by input_tables; the
binding itself is the core's), site_track_profile keeps both samples, their conditions and the di column: its centre at
the domain starts is the mean DI there, computed here."""
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import cooler
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
SET = Path(__file__).resolve().parents[2]
RECIPES = SET / 'recipes'
sys.path.insert(0, str(RECIPES))
BIN, DOM, D = 1000, 25, 10                     # bin size, domain length and DI window in bins
SIZES = {'chr1': 300 * BIN, 'chr2': 200 * BIN}
DIHMM = dict(resolution=BIN, chroms='all', di_window=D * BIN, n_states=3,
             max_mixtures=3, hmm_iterations=500, hmm_tolerance=1e-5, relative_aic=0.9, hmm_seed=0, min_run_bins=2,
             min_run_posterior=0.99, terminal_run_bins=3, max_gap_bp=4 * BIN)


def toy(path, seed, bin_size=BIN):
    rng = np.random.default_rng(seed)
    bins = cooler.binnify(pd.Series({c: n // BIN * bin_size for c, n in SIZES.items()}), bin_size)
    i, j = np.triu_indices(len(bins))
    chrom = pd.factorize(bins.chrom)[0]
    start = bins.start.to_numpy() // bin_size
    gap = j - i
    near = (chrom[i] == chrom[j]) & (gap <= 3 * D)
    rate = np.where(near, 60.0 / (1 + gap) * np.where(start[i] // DOM == start[j] // DOM, 3.0, 1.0), 0.0)
    counts = rng.poisson(rate)
    keep = counts > 0
    cooler.create_cooler(str(path), bins, pd.DataFrame({'bin1_id': i[keep], 'bin2_id': j[keep], 'count': counts[keep]}))
    return cooler.Cooler(str(path))


def run(folder, recipe, inputs, params):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'tmp').mkdir(exist_ok=True)
    job = {'inputs': inputs, 'params': params, 'references': {}, 'tmp': str(folder / 'tmp'),
           'out_dir': str(folder / 'out'), 'result': str(folder / 'result.json'), 'nproc': 1}
    (folder / 'job.json').write_text(json.dumps(job))
    with patch.object(sys, 'argv', [str(RECIPES / recipe), str(folder / 'job.json')]):
        runpy.run_path(str(RECIPES / recipe), run_name='__main__')
    return json.loads((folder / 'result.json').read_text())


def dense_di(clr, chrom, flank=D):
    """Dixon Eq. 1 on the dense raw map, each flank cut at the chromosome ends."""
    m = clr.matrix(balance=False).fetch(chrom).astype(float)
    n = len(m)
    a = np.array([m[i, max(0, i - flank):i].sum() for i in range(n)])
    b = np.array([m[i, i + 1:min(n, i + flank + 1)].sum() for i in range(n)])
    e = (a + b) / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        di = np.sign(b - a) * ((a - e) ** 2 / e + (b - e) ** 2 / e)
    di[a == b] = 0.0
    di[e == 0] = np.nan
    return a, b, di


tracks = []
for label, group, seed in (('A1', 'A', 1), ('B1', 'B', 2)):
    clr = toy(root / f'{label}.cool', seed)
    result = run(root / label, 'dihmm_domains.py', {'map': clr.uri}, DIHMM)
    assert list(result['tables'])[0] == 'domains', list(result['tables'])     # a result given whole binds the domains
    track = pd.read_csv(result['tables']['track'], sep='\t', dtype={'chrom': str})
    assert list(track.columns) == ['chrom', 'start', 'end', 'upstream', 'downstream', 'di'], list(track.columns)
    assert len(track) == sum(SIZES.values()) // BIN, len(track)
    for chrom in SIZES:
        part = track[track.chrom == chrom]
        a, b, di = dense_di(clr, chrom)
        assert np.allclose(part.upstream, a) and np.allclose(part.downstream, b), chrom
        assert np.array_equal(np.isnan(part.di), np.isnan(di)) and np.allclose(part.di.dropna(), di[~np.isnan(di)]), chrom
    domains = pd.read_csv(result['tables']['domains'], sep='\t')
    assert len(domains) > 0, 'no DI-HMM domains on the toy map'
    tracks.append({'label': label, 'group': group, 'path': result['tables']['track']})

# the DI track read around the domain starts of the toy, per sample
starts = pd.DataFrame([(c, s, s + BIN) for c, size in SIZES.items() for s in range(DOM * BIN, size - DOM * BIN, DOM * BIN)],
                      columns=['chrom', 'start', 'end'])
starts.to_csv(root / 'starts.bed', sep='\t', header=False, index=False)
profile = run(root / 'profile', 'site_track_profile.py', {'tracks': tracks, 'sites': {'starts': str(root / 'starts.bed')}},
              dict(mode='reference_point', flank=3 * BIN, bin_size=BIN, reference='center', use_strand=False, body_bins=10,
                   column='di', missing='skip', grid='site', support='own', share_threshold=None,
                   reference_condition=None, pool=None, compare_to=None, permutation='circular_shift',
                   bootstrap_blocks='arms', permutations=0, seed=0))
summary = pd.read_csv(profile['tables']['summary'], sep='\t').set_index('sample')
assert list(summary.index) == ['A1', 'B1'] and list(summary.condition) == ['A', 'B'], summary
for t in tracks:
    di = pd.read_csv(t['path'], sep='\t', dtype={'chrom': str}).merge(starts, on=['chrom', 'start', 'end']).di
    assert np.isclose(summary.loc[t['label'], 'center'], di.mean()), (t['label'], summary.loc[t['label'], 'center'], di.mean())
print(f'PASS dihmm_domains track table equals Dixon Eq. 1 on {len(SIZES)} chromosomes x 2 maps; site_track_profile '
      'reads it per sample from a list of tables')


for bin_size, flank in ((30_000, 66), (32_000, 62)):
    clr = toy(root / f'window-{bin_size}.cool', 3, bin_size)
    result = run(root / str(bin_size), 'dihmm_domains.py', {'map': clr.uri},
                 dict(DIHMM, resolution=bin_size, di_window=2_000_000))
    assert result['facts']['di_window_bins'] == flank
    assert result['facts']['di_window_bp'] == flank * bin_size
    track = pd.read_csv(result['tables']['track'], sep='\t')
    for chrom in SIZES:
        part = track[track.chrom == chrom]
        upstream, downstream, di = dense_di(clr, chrom, flank)
        np.testing.assert_allclose(part.upstream, upstream)
        np.testing.assert_allclose(part.downstream, downstream)
        np.testing.assert_allclose(part.di, di)
print('PASS whole-bin DI windows equal dense Dixon Eq. 1 at 30 kb and 32 kb')

try:
    run(root / "sub-bin", "dihmm_domains.py", {"map": clr.uri}, dict(DIHMM, resolution=bin_size, di_window=1000))
except ValueError as error:
    assert '32000' in str(error), error
else:
    raise AssertionError('DI accepted a flank shorter than one bin')
