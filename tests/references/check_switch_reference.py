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
assert r['facts']['genes_naming_several_value_rows'] == r['facts']['genes_naming_no_value_row'] == 0
assert not any('rows of the values table' in n for n in r['notes']), r['notes']
# A values table with g1 on two rows and without g9: g1 names several rows, g9 none; neither has a value, and the two
# are counted apart (g0 keeps its value).
values = pd.read_csv(root / 'values.tsv', sep='\t')
pd.concat([values[values.gene_id != 'g9'], values[values.gene_id == 'g1']]).to_csv(root / 'values_repeated.tsv',
                                                                                   sep='\t', index=False)
r = job(root / 'switch_repeated', 'gene_classes.py', {'tracks': tracks, 'genes': str(root / 'genes.bed'),
                                                      'values': str(root / 'values_repeated.tsv')}, p)
assert (r['facts']['genes_naming_several_value_rows'], r['facts']['genes_naming_no_value_row']) == (1, 1), r['facts']
assert r['facts']['genes_with_value'] == 8, r['facts']
per_gene = pd.read_csv(r['tables']['gene_classes'], sep='\t').set_index('gene_id').value
assert per_gene[['g1', 'g9']].isna().all() and per_gene['g0'] == -0.5, per_gene
# One RNA library gives separate gene and bin spatial readings. Gene-free bins contribute zero to the fixed bin sums.
layout = pd.DataFrame([(f'chr{c}', i * W, (i + 1) * W, 1 if i < 5 else -1)
                       for c in range(1, 4) for i in range(10)], columns=['chrom', 'start', 'end', 'E1'])
layout.to_csv(root / 'layout.tsv', sep='\t', index=False)
gene_rows = [(f'chr{c}', i * W + 10, i * W + 40, f'g{c}_{i}', 0, '+')
             for c in range(1, 4) for i in (0, 1, 3, 5, 8)]
pd.DataFrame(gene_rows).to_csv(root / 'rna.bed', sep='\t', index=False, header=False)
pd.DataFrame({'gene_id': [r[3] for r in gene_rows], 'value': [6, 4, 5, 1, 2] * 3}).to_csv(
    root / 'rna.tsv', sep='\t', index=False)
mark = layout.assign(signal=np.where(layout.E1 == 1, 3, 1))
mark[['chrom', 'start', 'end', 'signal']].to_csv(root / 'mark.bedgraph', sep='\t', index=False, header=False)
for n_chroms in (2, 3):
    layout[layout.chrom.isin(f'chr{c}' for c in range(1, n_chroms + 1))].to_csv(
        root / 'layout.tsv', sep='\t', index=False)
    p = parameters('expression_by_compartment', permutations=29)
    res = job(root / f'rna_{n_chroms}', 'gene_classes.py',
              {'track': str(root / 'layout.tsv'), 'genes': str(root / 'rna.bed'), 'values': str(root / 'rna.tsv')}, p)
    table = pd.read_csv(res['tables']['tests'], sep='\t')
    a = table.iloc[0]
    assert 'bin_p' not in table and 'label_exchange' not in res['tables']
    assert a.bin_n_a == 5 * n_chroms and a.bin_genes_per_bin_a == 3 / 5
    assert a.n_blocks == a.bin_n_blocks == n_chroms and a.perm_draws > 0 and a.bin_perm_draws > 0
    assert np.isfinite(a.md_block_low) == np.isfinite(a.bin_md_block_low) == (n_chroms == 3)
    signal = job(root / f'mark_{n_chroms}', 'signal_classes.py',
                 {'track': str(root / 'layout.tsv'), 'signals': {'mark': str(root / 'mark.bedgraph')}},
                 parameters('signal_by_class', permutations=29))
    mark_test = pd.read_csv(signal['tables']['tests'], sep='\t').iloc[0]
    assert mark_test.n_blocks == n_chroms and np.isfinite(mark_test.md_block_low) == (n_chroms == 3)
    assert np.isclose(a.bin_perm_p_floor, 2 / (a.bin_perm_draws + 1))
    assert np.isclose(mark_test.perm_p_floor, 2 / (mark_test.perm_draws + 1))
print('ok')
