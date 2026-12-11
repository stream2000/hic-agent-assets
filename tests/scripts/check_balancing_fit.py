"""A map with stored weights read under each balancing (what hicrun asks map_weights for each: stored -> scope stored;
cis_ice -> scope cis-only with fit; genome_ice -> scope genome-wide with fit), on two maps: one whose stored weight is
genome-wide, one whose stored weight is cis-only (as deposited coolers often are). Against cooler 0.9.3:
- stored reads the stored weights as they are (no file written);
- cis_ice gives cooler.balance_cooler(cis_only=True) on both maps, the cis-only one included (fitted again);
- genome_ice gives cooler.balance_cooler() (genome-wide) on both maps;
- the three differ: cis-only and genome-wide weights are not the same, and neither is the stored arbitrary vector.
Then compartment_eigenvector (e1.py) on each read: E1 under cis_ice and genome_ice differ, and balancing=cis_ice on
genome-wide weights is refused by the reading measure."""
import tempfile
from pathlib import Path

import cooler
import numpy as np

from _fixture import BIN, gc_table, job, parameters, poisson_map, set_attrs

root = Path(tempfile.mkdtemp(prefix='balancing-fit-'))
rng = np.random.default_rng(3)
sizes = {'chr1': 60 * BIN, 'chr2': 48 * BIN}


def rate(i, j, same):
    checker = np.where((i // 6 % 2) == (j // 6 % 2), 2.0, 1.0)
    return 30 * checker * np.where(same, 1.0 / (1.0 + np.abs(i - j)) ** 0.8, 0.05) * (1 + (i % 9) / 9) * (1 + (j % 7) / 7)


maps = {}
for name, cis in (('genome_stored', False), ('cis_stored', True)):
    clr = poisson_map(root / f'{name}.cool', sizes, rate, rng)
    stored = rng.uniform(0.5, 1.5, len(clr.bins()))        # a stored vector that is no ICE fixed point
    with clr.open('r+') as h5:
        h5['bins'].create_dataset('weight', data=stored)
    set_attrs(clr, cis_only=cis, ignore_diags=2, mad_max=5, min_nnz=10, min_count=0, converged=True)
    maps[name] = (cooler.Cooler(str(root / f'{name}.cool')), stored)

READS = {'stored': {'scope': 'stored'}, 'cis_ice': {'scope': 'cis-only', 'fit': True},
         'genome_ice': {'scope': 'genome-wide', 'fit': True}}
for name, (clr, stored) in maps.items():
    weights = {}
    for value, ask in READS.items():
        result = job(root / f'{name}-{value}', 'map_weights.py', {'map': clr.uri},
                     {'resolution': BIN, 'weight': 'weight', 'chroms': 'all', **ask})
        if value == 'stored':
            assert not result.get('files'), (name, result['facts'])
            weights[value] = clr.bins()[:]['weight'].to_numpy()
            continue
        out = cooler.Cooler(result['files']['cool'])
        weights[value] = out.bins()[:]['weight'].to_numpy()
        direct = cooler.balance_cooler(clr, cis_only=value == 'cis_ice', store=False, max_iters=1000, tol=1e-5,
                                       ignore_diags=2, mad_max=5, min_nnz=10)[0]
        assert np.allclose(weights[value], direct, rtol=1e-3, equal_nan=True), (name, value)
        scope = 'cis-only' if value == 'cis_ice' else 'genome-wide'
        assert result['facts']['weight_scope'] == scope and 'asked' in result['facts']['recovery']['reason'], (
            name, value, result['facts'])
    assert np.allclose(weights['stored'], stored)
    ok = np.isfinite(weights['cis_ice']) & np.isfinite(weights['genome_ice'])
    assert not np.allclose(weights['cis_ice'][ok], weights['genome_ice'][ok], rtol=1e-3), name
    assert not np.allclose(weights['cis_ice'][ok], weights['stored'][ok], rtol=1e-3), name

# the reading measure on what each balancing hands it
gc = root / 'gc.parquet'
gc_table(gc, maps['genome_stored'][0])
e1 = {}
for value in ('cis_ice', 'genome_ice'):
    path = root / f'genome_stored-{value}' / 'out' / 'map.cool'
    r = job(root / f'e1-{value}', 'e1.py', {'map': str(path)},
            parameters('compartment_eigenvector', resolution=BIN, chroms='all', balancing=value), {'gc': gc})
    assert r['facts']['weight_scope'] == ('cis-only' if value == 'cis_ice' else 'genome-wide'), r['facts']
    e1[value] = np.loadtxt(r['tables']['e1'], skiprows=1, usecols=3, delimiter='\t')
assert not np.allclose(e1['cis_ice'], e1['genome_ice'], equal_nan=True)
try:
    job(root / 'e1-refused', 'e1.py', {'map': maps['genome_stored'][0].uri},
        parameters('compartment_eigenvector', resolution=BIN, chroms='all', balancing='cis_ice'), {'gc': gc})
    raise AssertionError('cis_ice read genome-wide weights')
except ValueError as exc:
    assert 'balancing=cis_ice reads per-chromosome weights' in str(exc), exc
print('balancing: stored reads the stored weights; cis_ice and genome_ice fit them (cooler balance), the cis-only '
      'stored map included; E1 differs')
