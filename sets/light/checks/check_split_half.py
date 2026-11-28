"""compartment_split_half: the two halves add up to the source's cis counts pixel by pixel and hold about half each;
the same seed gives the same halves; each half is balanced cis-only; the recipe writes the sign agreement, held-out and
in-sample strengths, and the query's switch reading counts only switches that reproduce on both halves."""
import importlib.util
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import LIGHT, gc_table, job, parameters, set_attrs, toy
from _hic import weight_attrs
from _split import sign_agreement, split_cis

root = Path(sys.argv[1])
src = toy(root / 'src.cool', chroms=('chr1', 'chr2'), scale=40)
set_attrs(src, converged=True, cis_only=False, ignore_diags=1, min_nnz=0, mad_max=0)


def pixels(clr, chrom):
    return clr.matrix(balance=False, as_pixels=True).fetch(chrom).set_index(['bin1_id', 'bin2_id'])['count']


counts = split_cis(src, ['chr1', 'chr2'], 7, root / 'a1.cool', root / 'a2.cool')
h1, h2 = cooler.Cooler(str(root / 'a1.cool')), cooler.Cooler(str(root / 'a2.cool'))
for chrom in ('chr1', 'chr2'):
    s = pixels(src, chrom)
    total = pixels(h1, chrom).add(pixels(h2, chrom), fill_value=0).reindex(s.index, fill_value=0)
    assert (total.values == s.values).all(), chrom
    share = counts[chrom]['half1'] / counts[chrom]['source']
    assert 0.45 < share < 0.55, (chrom, share)
assert h1.info['sum'] + h2.info['sum'] == sum(c['source'] for c in counts.values())
again = split_cis(src, ['chr1', 'chr2'], 7, root / 'b1.cool', root / 'b2.cool')
assert again == counts
assert (cooler.Cooler(str(root / 'b1.cool')).pixels()[:]['count'].to_numpy() == h1.pixels()[:]['count'].to_numpy()).all()

assert sign_agreement([1, -1, 2, np.nan, 0], [1, 1, 3, 1, 1]) == (2 / 3, 3)

gc = root / 'gc.parquet'
gc_table(gc, src)
p = parameters('compartment_split_half', chroms='all', resolution=1000, n_groups=4, corner_fraction=0.25)
result = job(root / 'job', 'split_half.py', {'map': src.uri}, p, {'gc': str(gc)})
split = pd.read_csv(result['tables']['split'], sep='\t').iloc[0]
assert split.bins_compared > 0 and 0 <= split.sign_agreement <= 1, split
assert np.isfinite(split.heldout_strength) and np.isfinite(split.insample_strength), split
assert split.contacts_half1 + split.contacts_half2 == sum(c['source'] for c in counts.values())
for name in ('half1', 'half2'):
    attrs = weight_attrs(cooler.Cooler(result['files'][name]))
    assert attrs['cis_only'], attrs
halves = pd.read_csv(result['tables']['halves'], sep='\t')
assert {'E1_half1', 'E1_half2'} <= set(halves.columns)

# the query's split switching: a bin switches only when it switches the same way on both halves
spec = importlib.util.spec_from_file_location('cc', LIGHT / 'queries' / 'compartment_comparison.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
ref = {('c', 0): (1.0, 1.0), ('c', 1): (1.0, 1.0), ('c', 2): (-1.0, -1.0), ('c', 3): (1.0, -1.0)}
cond = {('c', 0): (-1.0, -1.0), ('c', 1): (-1.0, 1.0), ('c', 2): (-1.0, -1.0), ('c', 3): (1.0, -1.0)}
r = cc._split_switch(ref, cond)
assert r['bins'] == 4 and r['switched_half1'] == 0.5 and r['switched_half2'] == 0.25, r
assert r['switched_both_halves'] == 0.25 and abs(r['switch_agreement'] - 0.25 / 0.375) < 1e-12, r
assert r['disagreement_ref'] == 0.25 and r['disagreement_cond'] == 0.5, r
print('split_half ok')
