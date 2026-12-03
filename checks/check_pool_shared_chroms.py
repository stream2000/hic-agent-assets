"""Members whose chromosome lists differ are pooled over the chromosomes they share (and the chosen ones). With
equal_groups, members of two groups of unequal depth are thinned so each group holds the same cis contacts."""
import sys
from pathlib import Path

import cooler
import numpy as np

from _fixture import set_attrs, toy
from _hic import pool_maps, weight_attrs

root = Path(sys.argv[1])
a = toy(root / 'a.cool', ('chr1', 'chr2', 'chrM'))
b = toy(root / 'b.cool', ('chr1', 'chr2', 'chr9'), scale=2)
for clr in (a, b):
    set_attrs(clr, cis_only=True, converged=[True, True, False], min_nnz=0, ignore_diags=0)
members = [{'label': 'a', 'path': a.uri}, {'label': 'b', 'path': b.uri}]


def cis_sum(clr, chrom):
    return int(clr.matrix(balance=False).fetch(chrom).sum() - np.trace(clr.matrix(balance=False).fetch(chrom)))


uri, facts, notes = pool_maps(members, root / 'pool.cool', max_iters=1)
pool = cooler.Cooler(uri)
assert list(pool.chromnames) == ['chr1', 'chr2'], pool.chromnames
for chrom in ('chr1', 'chr2'):
    assert cis_sum(pool, chrom) == cis_sum(a, chrom) + cis_sum(b, chrom)
assert any('(chr9, chrM not in every member' in note for note in notes), notes
assert len(weight_attrs(pool)['converged']) == 2

uri, _, notes = pool_maps(members, root / 'chosen.cool', max_iters=1, chroms=['chr2'])
assert list(cooler.Cooler(uri).chromnames) == ['chr2']
try:
    pool_maps(members, root / 'bad.cool', max_iters=1, chroms=['chr1', 'chrM'])
except ValueError as error:
    assert 'chrM' in str(error)
else:
    raise AssertionError('a chosen chromosome one member lacks must stop the pool')
assert not list(root.glob('pool-*')), 'the restricted copies are removed'

# a member naming the chromosomes without chr ('1' beside 'chr1') is pooled under the first member's names
bare = toy(root / 'bare.cool', ('1', '2', 'M'), scale=3)
set_attrs(bare, cis_only=True, converged=[True, True, False], min_nnz=0, ignore_diags=0)
uri, _, notes = pool_maps([members[0], {'label': 'bare', 'path': bare.uri}], root / 'mixed.cool', max_iters=1)
mixed = cooler.Cooler(uri)
assert list(mixed.chromnames) == ['chr1', 'chr2', 'chrM'], mixed.chromnames
for chrom, own in (('chr1', '1'), ('chr2', '2')):
    assert cis_sum(mixed, chrom) == cis_sum(a, chrom) + cis_sum(bare, own)
assert any('bare name the chromosomes otherwise than a' in note for note in notes), notes
assert not any('different chromosome lists' in note for note in notes), notes
assert not list(root.glob('pool-*')), 'the restricted copies are removed'

# equal_groups: group y is four times deeper; its map is thinned so both groups hold x's cis contacts (within the
# binomial draw), and the pool's settings come from the maps as given
x1, x2 = toy(root / 'x1.cool', ('chr1', 'chr2')), toy(root / 'x2.cool', ('chr1', 'chr2'))
y = toy(root / 'y.cool', ('chr1', 'chr2'), scale=8)
for clr in (x1, x2, y):
    set_attrs(clr, cis_only=True, converged=[True, True], min_nnz=0, ignore_diags=0)
grouped = [{'label': 'x1', 'path': x1.uri, 'group': 'x'}, {'label': 'x2', 'path': x2.uri, 'group': 'x'},
           {'label': 'y', 'path': y.uri, 'group': 'y'}]
uri, facts, notes = pool_maps(grouped, root / 'equal.cool', max_iters=1, equal_groups=True)
eq = facts['equal_groups']
assert np.isclose(eq['groups']['y']['thinning'], 0.25) and eq['groups']['x']['thinning'] == 1, eq
assert np.isclose(eq['groups']['y']['share'], 0.8), eq
after_x = eq['cis_contacts_after']['x1'] + eq['cis_contacts_after']['x2']
assert abs(eq['cis_contacts_after']['y'] - after_x) < 4 * np.sqrt(after_x), eq
pooled = cooler.Cooler(uri)
assert sum(cis_sum(pooled, c) for c in ('chr1', 'chr2')) < sum(cis_sum(c, ch) for c in (x1, x2, y) for ch in ('chr1', 'chr2'))
assert weight_attrs(pooled)['cis_only'], weight_attrs(pooled)
assert not list(root.glob('equal-*')), 'the thinned copies are removed'
print('ok')

