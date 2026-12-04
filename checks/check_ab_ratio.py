"""ab_contact_ratio (ab_ratio.py):
- a bin with no contact to one class has no finite A/B score: it is left out and counted, and the sample means stay
  finite (an infinite score made the segregation of the whole sample infinite);
- a chromosome whose stored ICE did not converge is flagged per bin, and the summary gives the readings without it
  beside the readings with it."""
import sys
from pathlib import Path
from unittest.mock import patch

import cooler
import numpy as np
from _fixture import BIN, N, job, parameters, result_table, set_attrs, toy

root = Path(sys.argv[1])
is_a = (np.arange(N) % 6) < 3


def classes(bins, path):
    table = bins[['chrom', 'start', 'end']].copy()
    table['E1'] = np.where((table.start // BIN) % 6 < 3, 1.0, -1.0)
    table.to_csv(path, sep='\t', index=False)
    return path


# one bin with no contact to B
base = toy(root / 'base.cool')
pixels = base.pixels()[:]
drop = ((pixels.bin1_id == 0) & ~is_a[pixels.bin2_id]) | ((pixels.bin2_id == 0) & ~is_a[pixels.bin1_id])
cooler.create_cooler(str(root / 'map.cool'), base.bins()[:], pixels[~drop].reset_index(drop=True))
p = parameters('ab_contact_ratio', chroms='all', resolution=BIN, class_column='E1')
res = job(root / 'one-sided', 'ab_ratio.py', {'map': str(root / 'map.cool'),
                                              'classes': str(classes(base.bins()[:], root / 'classes.tsv'))}, p)
summary = result_table(res, 'summary').iloc[0]
assert summary.n_bins_one_sided == 1, summary
assert np.isfinite(summary.segregation) and np.isfinite(summary.A_mean), summary
scores = result_table(res, 'ab_ratio')
assert scores.one_sided.sum() == 1 and np.isnan(scores.loc[scores.one_sided, 'score']).all(), scores

# chr2's stored ICE did not converge (the toy's own weights kept, so both chromosomes read alike)
clr = toy(root / 'ice.cool', ('chr1', 'chr2'))
set_attrs(clr, cis_only=True, converged=[True, False], max_iters=1)


def same_weights(work, nproc, store=False, store_name='weight', **kwargs):
    with clr.open('r') as source:
        weights, attrs = source['bins/weight'][:], dict(source['bins/weight'].attrs)
    if store:
        with work.open('r+') as dest:
            if store_name in dest['bins']:
                del dest['bins'][store_name]
            dest['bins'].create_dataset(store_name, data=weights).attrs.update(attrs)
    return weights, {'converged': np.array([True, False])}


with patch('_hic.balance_with', same_weights):
    ratio = job(root / 'ice', 'ab_ratio.py', {'map': clr.uri, 'classes': str(classes(clr.bins()[:], root / 'c2.tsv'))},
                parameters('ab_contact_ratio', chroms='all', min_partners=2))
rows = result_table(ratio, 'ab_ratio')
levels = result_table(ratio, 'summary').iloc[0]
assert rows.ice_nonconverged.eq(rows.chrom.eq('chr2')).all()
assert levels.A_bins_excluding_nonconverged > 0 and levels.A_bins == 2 * levels.A_bins_excluding_nonconverged
np.testing.assert_allclose(levels.segregation, levels.segregation_excluding_nonconverged)
print('ok')
