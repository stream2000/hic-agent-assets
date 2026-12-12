"""Pair similarity is declared by its measure. Its clustering and means work without drawing a figure."""
import itertools
import os
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[2]
os.environ['HICRUN_ASSETS'] = str(root)

from hicrun import result  # noqa: E402


def definition(name):
    return yaml.safe_load((root / 'measures' / f'{name}.yaml').read_text())


for name, column in [('replicate_scc', 'scc'), ('replicate_reproducibility', 'genomedisco'),
                     ('insulation_track_correlation', 'r')]:
    spec = definition(name)
    result.check_record(spec)
    assert spec['pair_matrix'] is True and spec['readings']['main']['column'] == column
assert not definition('boundary_retention').get('pair_matrix')  # fraction of A retained in B is directional


def item(names, score):
    return {'rows': [((('sample_a', a), ('sample_b', b)), score(a, b)) for a, b in itertools.combinations(names, 2)]}


group = {'a1': 'A', 'b1': 'B', 'a2': 'A', 'b2': 'B'}
small = item(group, lambda a, b: 0.95 if group[a] == group[b] else 0.80)
order, cells = result.pair_matrix_rows(small)
assert order == ['a1', 'a2', 'b1', 'b2']
assert dict(cells)['a1'] == {'a1': '—', 'a2': '0.95', 'b1': '0.8', 'b2': '0.8'}

names = [f'm{i:02d}' for i in range(14)]
many = item(names, lambda a, b: 0.6 if 'm13' in (a, b) else 0.95 if int(a[1:]) % 2 == int(b[1:]) % 2 else 0.85)
line = result.pair_order_text(many)
order = line.split('): ', 1)[1].split('; ')[0].split(', ')
assert sorted(order) == names
evens = [i for i, n in enumerate(order) if n != 'm13' and int(n[1:]) % 2 == 0]
assert evens == list(range(evens[0], evens[0] + 7))
assert line.split('least like the others (mean with them): ')[1].startswith('m13 0.6')

# The farthest distance used for missing scores in clustering is never printed or included in a mean.
partial = item('abcd', lambda a, b: {('a', 'b'): .9, ('b', 'c'): .6}.get((a, b), 'NaN'))
partial['rows'].pop()  # c,d is absent altogether
order, cells = result.pair_matrix_rows(partial)
assert abs(order.index('a') - order.index('b')) == 1
assert dict(cells)['a']['d'] == dict(cells)['d']['c'] == 'no value'
missing = item(names, lambda a, b: '' if 'm13' in (a, b) else .6 if 'm12' in (a, b) else .95)
low = result.pair_order_text(missing).split('least like the others (mean with them): ')[1]
assert low.startswith('m12 0.6') and 'm13' not in low
