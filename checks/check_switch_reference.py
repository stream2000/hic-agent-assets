"""expression_change_by_compartment_switch: two references side by side. Where the median of a switched class lies
between the medians of A-to-A and B-to-B genes, the stable genes of its start and all stable genes give opposite signs,
and the row says the direction is not established (between_stable 1, a note); a switched class beyond both is 0.
By hand on a toy track of ten 1 kb bins, one gene per bin."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import job, parameters

root = Path(sys.argv[1])
W = 1000
ref = [1, 1, 1, 1, 1, -1, -1, -1, -1, -1]
cond = [1, 1, 1, -1, -1, 1, 1, -1, -1, -1]          # bins 3-4 A-to-B, 5-6 B-to-A
change = [-0.5, -0.4, -0.6,                          # A-to-A, median -0.5
          -1.0, -1.2,                                # A-to-B, median -1.1: beyond both stable medians
          0.2, 0.3,                                  # B-to-A, median 0.25: between -0.5 and 1.0
          1.0, 1.2, 0.8]                             # B-to-B, median 1.0
tracks = []
for name, e1 in (('ref', ref), ('cond', cond)):
    pd.DataFrame({'chrom': 'chr1', 'start': np.arange(10) * W, 'end': np.arange(1, 11) * W, 'E1': e1}).to_csv(
        root / f'{name}.tsv', sep='\t', index=False)
    tracks.append({'path': str(root / f'{name}.tsv'), 'label': name, 'group': name})
pd.DataFrame([('chr1', i * W + 100, i * W + 600, f'g{i}', 0, '+') for i in range(10)]).to_csv(
    root / 'genes.bed', sep='\t', index=False, header=False)
pd.DataFrame({'gene_id': [f'g{i}' for i in range(10)], 'value': change}).to_csv(root / 'values.tsv', sep='\t',
                                                                                 index=False)
p = parameters('expression_change_by_compartment_switch', reference='ref', condition='cond', permutation='none')
r = job(root / 'switch', 'gene_classes.py', {'tracks': tracks, 'genes': str(root / 'genes.bed'),
                                             'values': str(root / 'values.tsv')}, p)
t = pd.read_csv(r['tables']['tests'], sep='\t').set_index('class_a')
ba, ab = t.loc['B-to-A'], t.loc['A-to-B']
assert np.isclose(ba.median_difference, 0.25 - 1.0) and np.isclose(ba.median_difference_all_stable, 0.25 - 0.2), ba
assert ba.between_stable == 1 and ab.between_stable == 0, t[['between_stable']]
assert r['facts']['stable_medians'] == {'A-to-A': {'median': -0.5, 'genes': 3}, 'B-to-B': {'median': 1.0, 'genes': 3}}
assert any('B-to-A' in n and 'not established' in n for n in r['notes']), r['notes']
assert not any(c.endswith('_abs') or 'abs_' in c for c in t.columns), list(t.columns)
print('ok')
