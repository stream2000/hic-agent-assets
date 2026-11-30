"""Weight recovery: genome-wide ICE retries (recorded settings, then non-nuclear contigs masked with more iterations) that
do not converge are followed by a cis-only retry, which is used and named in the facts and notes; the stored weight is
marked cis_only. A retry that converges once chrY and chrM are masked is used instead, with no weight on them. A forced
cis-only scope rebalances valid genome-wide weights per chromosome."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import BIN, N
from _hic import prepare_weights, weight_attrs

root = Path(sys.argv[1])
bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': N * BIN}), BIN).assign(weight=np.nan)
rng = np.random.default_rng(2)
i, j = np.triu_indices(2 * N)
cis = (i < N) == (j < N)
count = np.where(cis, 20, rng.integers(1, 40, len(i)))     # flat cis blocks: a cis fit converges at once
pixels = pd.DataFrame({'bin1_id': i, 'bin2_id': j, 'count': count})
path = root / 'map.cool'
cooler.create_cooler(str(path), bins, pixels, dtypes={'count': np.int32})
with cooler.Cooler(str(path)).open('r+') as h5:
    attrs = h5['bins/weight'].attrs
    attrs.update({'cis_only': False, 'converged': False, 'max_iters': 2, 'ignore_diags': 0, 'min_nnz': 0,
                  'mad_max': 0, 'tol': 1e-300})     # random trans: no genome-wide fit gets there
clr, applied, bad, facts, notes = prepare_weights(cooler.Cooler(str(path)), 'weight', ['chr1', 'chr2'], root / 'work')
assert facts['scope'] == 'cis-only' and 'cis_fallback' in facts, facts
assert [(a['scope'], a['max_iters'], a['converged']) for a in facts['attempts']] == [
    ('genome-wide', 2, False), ('genome-wide', 1000, False), ('cis-only', 1000, True)], facts['attempts']
assert weight_attrs(clr, applied)['cis_only'] and not bad
assert np.isfinite(clr.bins()[applied][:].to_numpy()).all()
assert any('cis-only' in n for n in notes), notes
without, _, bad_without, facts_without, _ = prepare_weights(cooler.Cooler(str(path)), 'weight', ['chr1', 'chr2'],
                                                            root / 'work2', cis_fallback=False)
assert facts_without['scope'] == 'genome-wide' and bad_without == ['chr1', 'chr2']

# masked retry: a star-shaped chrY block (one bin in contact with two others, nothing else) cannot be balanced, so no
# genome-wide fit that includes it converges; with chrY and chrM masked the fit converges
names = {'chr1': N * BIN, 'chr2': N * BIN, 'chrY': 3 * BIN, 'chrM': BIN}
bins = cooler.binnify(pd.Series(names), BIN).assign(weight=np.nan)
i, j = np.triu_indices(2 * N)
y = 2 * N
pixels = pd.DataFrame({'bin1_id': np.r_[i, y, y], 'bin2_id': np.r_[j, y + 1, y + 2],
                       'count': np.r_[rng.integers(5, 40, len(i)), 30, 30]})
path = root / 'sex.cool'
cooler.create_cooler(str(path), bins, pixels, dtypes={'count': np.int32})
with cooler.Cooler(str(path)).open('r+') as h5:
    h5['bins/weight'].attrs.update({'cis_only': False, 'converged': False, 'max_iters': 200, 'ignore_diags': 0,
                                    'min_nnz': 0, 'mad_max': 0, 'tol': 1e-5})
clr, applied, bad, facts, notes = prepare_weights(cooler.Cooler(str(path)), 'weight', ['chr1', 'chr2'], root / 'work3')
assert facts['scope'] == 'genome-wide' and facts['masked_chromosomes'] == ['chrY', 'chrM'], facts
assert 'cis_fallback' not in facts and not bad and [(a['masked'], a['converged']) for a in facts['attempts']] == [
    ([], False), (['chrY', 'chrM'], True)]
w = clr.bins()[:]
assert np.isfinite(w.loc[w.chrom.isin(['chr1', 'chr2']), applied]).all()
assert w.loc[w.chrom.isin(['chrY', 'chrM']), applied].isna().all()
assert not weight_attrs(clr, applied)['cis_only'] and any('chrY, chrM masked' in n for n in notes), notes
direct = cooler.balance_cooler(cooler.Cooler(str(path)), blacklist=np.flatnonzero(bins.chrom.isin(['chrY', 'chrM'])),
                               ignore_diags=0, min_nnz=0, mad_max=0, tol=1e-5, max_iters=1000, store=False)[0]
assert np.allclose(w[applied].to_numpy(), direct, equal_nan=True)   # the same as cooler balance --blacklist

# forced cis-only: valid genome-wide weights rebalanced per chromosome
forced, applied, bad, facts, notes = prepare_weights(clr, applied, ['chr1', 'chr2'], root / 'work4', scope='cis-only')
assert facts['scope'] == 'cis-only' and facts['reason'] == 'every compared map read with cis-only weights', facts
assert weight_attrs(forced, applied)['cis_only'] and 'cis_fallback' not in facts
