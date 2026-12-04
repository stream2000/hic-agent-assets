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

# Group x has one extra chromosome but the groups have equal cis depth in the common scope.
# Making y deeper tests thinning on that same scope without adding a second pooling fixture.
x = toy(root / 'x.cool', ('chr1', 'chrX'), scale=24)
for scale in (24, 96):
    y = toy(root / f'y{scale}.cool', ('chr1',), scale=scale)
    grouped = [{'label': 'x', 'path': x.uri, 'group': 'x'}, {'label': 'y', 'path': y.uri, 'group': 'y'}]
    uri, facts, _ = pool_maps(grouped, root / f'equal{scale}.cool', max_iters=1, equal_groups=True, chroms='all')
    pooled = cooler.Cooler(uri)
    assert list(pooled.chromnames) == ['chr1']
    eq = facts['equal_groups']
    expected = scale / 24
    assert eq['groups']['x']['thinning'] == 1 and eq['groups']['y']['thinning'] == 1 / expected, eq
    after = eq['cis_contacts_after']
    assert abs(after['y'] - after['x']) < (4 * np.sqrt(after['x']) if scale > 24 else 1), eq
    bins = pooled.matrix(balance=False, as_pixels=True).fetch('chr1')
    assert bins['count'].sum() == sum(after.values()), eq
    assert not list(root.glob('equal-*')) and not list(root.glob('pool-*'))
print('ok')
