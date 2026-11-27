"""Pooling a cis-balanced map handles an array of per-chromosome flags."""
import sys
from pathlib import Path

import cooler

from _fixture import set_attrs, toy
from _hic import pool_maps, weight_attrs

root = Path(sys.argv[1])
chroms = ('chr1', 'chr2')
a = toy(root / 'a.cool', chroms)
b = toy(root / 'b.cool', chroms)
for clr in (a, b):
    set_attrs(clr, cis_only=True, converged=[True, False], min_nnz=0)
uri, facts, _ = pool_maps([{'label': 'a', 'path': a.uri}, {'label': 'b', 'path': b.uri}],
                          root / 'pool.cool', max_iters=1)

flags = weight_attrs(cooler.Cooler(uri))['converged']
assert len(flags) == 2 and facts['converged'] is all(flags)
assert facts['nonconverged_chromosomes'] == [c for c, ok in zip(chroms, flags) if not ok]
