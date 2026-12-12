"""A hand-computed diagonal and two class tracks survive the class_contact_change matrix export."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import job, parameters

root = Path(sys.argv[1])
bins = cooler.binnify(pd.Series({'chr1': 4000, 'chr2': 4000}), 1000)
bins['weight'] = 1.
maps = []
for group in ('Control', 'KO'):
    path = root / f'{group}.cool'
    rows = [(i, j, 3 if group == 'KO' and (i, j) == (4, 5) else 1)
            for i in range(8) for j in range(i, 8) if i // 4 == j // 4]
    cooler.create_cooler(str(path), bins, pd.DataFrame(rows, columns=['bin1_id', 'bin2_id', 'count']))
    maps.append(dict(label=group, group=group, path=str(path)))

classes = {}
for name, signs in [('control', [1, 1, -1, -1]), ('treated', [1, -1, 1, -1])]:
    path = root / f'{name}.tsv'
    bins.assign(E1=signs * 2).to_csv(path, index=False, sep='\t')
    classes[name] = str(path)

p = parameters('class_contact_change', resolution=1000, reference='Control', condition='KO', ignore_diags=1,
               plot_chrom='chr2')
result = job(root / 'contrast', 'class_contacts.py', dict(maps=maps, classes=classes), p)
assert set(result['files']) == {'matrix'}
with np.load(result['files']['matrix'], allow_pickle=False) as saved:
    assert str(saved['chrom']) == 'chr2'
    np.testing.assert_array_equal(saved['starts'], [0, 1000, 2000, 3000])
    np.testing.assert_array_equal(saved['class_names'], ['control', 'treated'])
    np.testing.assert_array_equal(saved['classes'], [[1, 1, -1, -1], [1, -1, 1, -1]])
    # Only KO's first off-diagonal differs from the uniform map. Its mean is 5/3.
    expected = np.zeros((4, 4))
    np.fill_diagonal(expected, np.nan)
    expected[0, 1] = expected[1, 0] = np.log2(9 / 5)
    expected[1, 2] = expected[2, 1] = expected[2, 3] = expected[3, 2] = np.log2(3 / 5)
    np.testing.assert_allclose(saved['log2fc'], expected, rtol=1e-6)
blocks = pd.read_csv(result['tables']['blocks'], sep='\t')
row = blocks[(blocks.scope == 'chr2') & (blocks.classes_from == 'control') & (blocks.block == 'A-A')]
np.testing.assert_allclose(row.mean_log2fc, [expected[0, 1]], rtol=1e-5)
