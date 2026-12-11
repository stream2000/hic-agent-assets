"""ICE weights checked and recovered (_hic.prepare_weights, the map_weights step every measure's map goes through):
- map_weights reads usable converged weights as stored (no file); an unconverged cis-only weight is fitted again once
  (cis-only, converged) into map.cool; scope=cis-only rebalances valid genome-wide weights per chromosome; Juicer
  columns are not checked;
- a missing column, an all-NaN column and a failed fit are each rebalanced in a copy, of a cool and of an mcool layer,
  with the recorded settings; the input file is not changed; a missing column is fitted per chromosome (the weights of
  cooler balance --cis-only), and genome-wide under scope=genome-wide;
- the retries: the recorded settings, then genome-wide with the contigs outside the nuclear chromosomes masked and more
  iterations (the weights of cooler balance --blacklist, no weight on the masked contigs), then cis-only, which is
  marked cis_only;
- a balancing pool of two processes, started after hictkpy and BLAS are loaded, gives the serial weights."""
import hashlib
import sys
from pathlib import Path

import cooler
import hictkpy
import numpy as np
import pandas as pd

from _fixture import BIN, N, job, set_attrs, toy
from _hic import balance_with, weight_attrs

PARAMS = {'resolution': BIN, 'weight': 'weight', 'chroms': 'all', 'scope': 'stored'}


def map_weights(root):
    good = toy(root / 'good.cool', chroms=('chr1', 'chr2'))
    set_attrs(good, converged=True, cis_only=False, ignore_diags=1)
    bad = toy(root / 'bad.cool', chroms=('chr1', 'chr2'))
    set_attrs(bad, converged=np.array([True, False]), cis_only=True, ignore_diags=1, min_nnz=0)

    result = job(root / 'job-good', 'map_weights.py', {'map': good.uri}, PARAMS)
    assert result['facts']['recovered'] is False and not result.get('files'), result['facts']
    assert result['facts']['weight_scope'] == 'genome-wide'

    facts = job(root / 'job-bad', 'map_weights.py', {'map': bad.uri}, PARAMS)
    out = cooler.Cooler(facts['files']['cool'])
    facts = facts['facts']
    assert facts['recovered'] and facts['weight_scope'] == 'cis-only', facts
    attrs = weight_attrs(out)
    assert attrs['cis_only'] and np.all(attrs['converged']), attrs
    assert np.isfinite(out.bins()[:]['weight']).any()
    assert len(facts['recovery']['attempts']) == 1, facts['recovery']['attempts']   # one raised-cap fit, not 200 then 1000

    result = job(root / 'job-forced', 'map_weights.py', {'map': good.uri}, dict(PARAMS, scope='cis-only'))
    assert result['facts']['recovered'] and result['facts']['weight_scope'] == 'cis-only'
    assert weight_attrs(cooler.Cooler(result['files']['cool']))['cis_only']

    result = job(root / 'job-juicer', 'map_weights.py', {'map': good.uri}, dict(PARAMS, weight='juicer_kr_mult'))
    assert result['facts']['checked'] is False and not result.get('files')


def unusable_weights(root):
    maps = {'missing': toy(root / 'missing.cool', weight=None), 'nan': toy(root / 'nan.cool', weight=np.nan),
            'failed': toy(root / 'failed.cool')}
    set_attrs(maps['nan'], ignore_diags=1, max_iters=6, min_nnz=0)
    set_attrs(maps['failed'], converged=False, ignore_diags=1)
    uri = str(root / 'map.mcool') + '::/resolutions/1000'
    cooler.fileops.cp(maps['nan'].uri, uri)
    maps['mcool'] = cooler.Cooler(uri)
    for case, clr in maps.items():
        original = Path(clr.filename)
        before = hashlib.sha256(original.read_bytes()).hexdigest()
        result = job(root / f'job-{case}', 'map_weights.py', {'map': clr.uri}, PARAMS)
        recovery = result['facts']['recovery']
        assert result['facts']['recovered'] and recovery['used'], (case, result['facts'])
        out = cooler.Cooler(result['files']['cool'])
        assert np.isfinite(out.bins()[:]['weight']).any(), case
        assert hashlib.sha256(original.read_bytes()).hexdigest() == before, case
        if case == 'missing':
            assert recovery['scope'] == 'cis-only' and weight_attrs(out).get('cis_only'), recovery
            direct = cooler.balance_cooler(clr, cis_only=True, store=False, max_iters=1000)[0]
            assert np.allclose(out.bins()[:]['weight'].to_numpy(), direct, rtol=1e-6, equal_nan=True), case
        if case in ('nan', 'mcool'):
            assert recovery['settings']['max_iters'] == 6, (case, recovery['settings'])
            assert weight_attrs(out)['ignore_diags'] == 1, case


def retries(root):
    rng = np.random.default_rng(2)
    bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN).assign(weight=np.nan)
    i, j = np.triu_indices(2 * N)
    cis = (i < N) == (j < N)
    count = np.where(cis, 20, rng.integers(1, 40, len(i)))     # flat cis blocks: a cis fit converges at once
    path = root / 'map.cool'
    cooler.create_cooler(str(path), bins, pd.DataFrame({'bin1_id': i, 'bin2_id': j, 'count': count}),
                         dtypes={'count': np.int32})
    with cooler.Cooler(str(path)).open('r+') as h5:
        h5['bins/weight'].attrs.update({'cis_only': False, 'converged': False, 'max_iters': 2, 'ignore_diags': 0,
                                        'min_nnz': 0, 'mad_max': 0, 'tol': 1e-300})   # random trans: no genome-wide fit
    result = job(root / 'job-cis', 'map_weights.py', {'map': str(path)}, dict(PARAMS, chroms=['chr1', 'chr2']))
    facts, bad = result['facts']['recovery'], result['facts']['nonconverged_chromosomes']
    clr, applied = cooler.Cooler(result['files']['cool']), 'weight'
    assert facts['scope'] == 'cis-only' and 'cis_fallback' in facts, facts
    assert [(a['scope'], a['max_iters'], a['converged']) for a in facts['attempts']] == [
        ('genome-wide', 2, False), ('genome-wide', 1000, False), ('cis-only', 1000, True)], facts['attempts']
    assert weight_attrs(clr, applied)['cis_only'] and not bad
    assert np.isfinite(clr.bins()[applied][:].to_numpy()).all()

    # a star-shaped chrY block (one bin in contact with two others, nothing else) cannot be balanced, so no genome-wide
    # fit that includes it converges; with chrY and chrM masked the fit converges
    names = {'chr1': N * BIN, 'chr2': N * BIN, 'chrY': 3 * BIN, 'chrM': BIN}
    bins = cooler.binnify(pd.Series(names), BIN).assign(weight=np.nan)
    y = 2 * N
    pixels = pd.DataFrame({'bin1_id': np.r_[i, y, y], 'bin2_id': np.r_[j, y + 1, y + 2],
                           'count': np.r_[rng.integers(5, 40, len(i)), 30, 30]})
    path = root / 'sex.cool'
    cooler.create_cooler(str(path), bins, pixels, dtypes={'count': np.int32})
    with cooler.Cooler(str(path)).open('r+') as h5:
        h5['bins/weight'].attrs.update({'cis_only': False, 'converged': False, 'max_iters': 200, 'ignore_diags': 0,
                                        'min_nnz': 0, 'mad_max': 0, 'tol': 1e-5})
    result = job(root / 'job-masked', 'map_weights.py', {'map': str(path)}, dict(PARAMS, chroms=['chr1', 'chr2']))
    facts, bad = result['facts']['recovery'], result['facts']['nonconverged_chromosomes']
    clr, applied = cooler.Cooler(result['files']['cool']), 'weight'
    assert facts['scope'] == 'genome-wide' and facts['masked_chromosomes'] == ['chrY', 'chrM'], facts
    assert 'cis_fallback' not in facts and not bad and [(a['masked'], a['converged']) for a in facts['attempts']] == [
        ([], False), (['chrY', 'chrM'], True)]
    w = clr.bins()[:]
    assert np.isfinite(w.loc[w.chrom.isin(['chr1', 'chr2']), applied]).all()
    assert w.loc[w.chrom.isin(['chrY', 'chrM']), applied].isna().all()
    assert not weight_attrs(clr, applied)['cis_only']
    direct = cooler.balance_cooler(cooler.Cooler(str(path)), blacklist=np.flatnonzero(bins.chrom.isin(['chrY', 'chrM'])),
                                   ignore_diags=0, min_nnz=0, mad_max=0, tol=1e-5, max_iters=1000, store=False)[0]
    assert np.allclose(w[applied].to_numpy(), direct, equal_nan=True)   # the same as cooler balance --blacklist


def spawned_pool(root):
    clr = toy(root / 'spawn.cool')
    hictkpy.File(clr.uri).fetch().sum()        # the compiled I/O and BLAS libraries loaded before the workers start
    np.linalg.svd(np.eye(20))
    serial, _ = balance_with(clr, 1, max_iters=3, chunksize=100)
    parallel, _ = balance_with(clr, 2, max_iters=3, chunksize=100)
    np.testing.assert_array_equal(serial, parallel)
    # map_weights recovering a missing column genome-wide with one and with two worker processes: the same weights
    with clr.open('r+') as h5:
        del h5['bins/weight']
    one, two = (cooler.Cooler(job(root / f'job-nproc{n}', 'map_weights.py', {'map': clr.uri},
                                  dict(PARAMS, scope='genome-wide'), nproc=n)['files']['cool'])
                for n in (1, 2))
    np.testing.assert_array_equal(one.bins()['weight'][:].to_numpy(), two.bins()['weight'][:].to_numpy())


if __name__ == '__main__':      # the pool spawns workers that import this file
    root = Path(sys.argv[1])
    for step in (map_weights, unusable_weights, retries, spawned_pool):
        folder = root / step.__name__
        folder.mkdir()
        step(folder)
    print('ok')
