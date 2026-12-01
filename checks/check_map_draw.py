"""map_draw balances the drawn map with each chromosome's pixels in memory (_split._in_memory_cis): its weights and
convergence are the same bit for bit as cooler 0.9.3's own cis-only fit of the same drawn map, with the source weight
column's settings; the draw itself holds the targets' contacts in expectation."""
import shutil
import sys
from pathlib import Path

import cooler
import numpy as np

from _fixture import job, set_attrs, toy
from _maps import balance_like
from _hic import weight_attrs
import cooler.balance as ice
from _split import _cis_fit

root = Path(sys.argv[1])
src = toy(root / 'src.cool', ('chr1', 'chr2', 'chr3'), sparse_chrom='chr3')
set_attrs(src, cis_only=True, converged=[True, True, True], min_nnz=10, mad_max=5, ignore_diags=2, tol=1e-5)
counts = {c: int(src.matrix(balance=False).fetch(c).sum()) for c in src.chromnames}
targets = {c: n // 3 for c, n in counts.items()}
result = job(root / 'job', 'map_draw.py', {'map': src.uri}, {'targets': targets, 'seed': 0, 'weight': 'weight'})
drawn = cooler.Cooler(result['files']['cool'])
assert ice._balance_cisonly is not _cis_fit                      # restored after the job

# cooler's own fit of a copy of the same drawn map, with the same settings, from disk at every pass
copy = root / 'own.cool'
shutil.copy(result['files']['cool'], copy)
kw, converged = balance_like(copy, weight_attrs(src, 'weight'), 2000, cis_only=True)
own = cooler.Cooler(str(copy)).bins()['weight'][:].to_numpy()
mine = drawn.bins()['weight'][:].to_numpy()
assert np.array_equal(np.isnan(own), np.isnan(mine)) and np.array_equal(own[~np.isnan(own)], mine[~np.isnan(mine)]), \
    'the in-memory fit must give the weights of cooler 0.9.3 bit for bit'
assert result['facts']['converged'] == converged and result['facts']['balance_params'] == kw, (result['facts'], kw)
assert np.isnan(mine).any() and np.isfinite(mine).any()       # the filters ran (sparse chr3 bins masked)
realized = {r['chrom']: r['realized'] for r in __import__('pandas').read_csv(result['tables']['draws'], sep='\t').to_dict('records')}
for c, t in targets.items():
    assert abs(realized[c] - t) < 6 * np.sqrt(t) + 5, (c, realized[c], t)
print('map_draw in-memory balancing checks pass')
