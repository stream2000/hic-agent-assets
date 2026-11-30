"""A gene annotation gives every region the signed gene rho of each vector, under GC orientation too, and axes.tsv
puts it beside the GC rho. Under GC orientation with axis E1 the axis is read against gene density, which the choice
did not use; without an annotation the facts say the check cannot fail. (axis genes: check_axis_genes.py.)"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from _fixture import BIN, N, compartment, gc_table, result_table, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool', ('chr1', 'chr2'))
gc = root / 'gc.parquet'
gc_table(gc, clr)
genes = root / 'genes.tsv'
rows = ['chrom\tstart\tend\tstrand']
for chrom in ('chr1', 'chr2'):
    for i in range(N):
        if i % 6 < 3:     # genes on the bins of one contact class of the toy map
            rows.append(f'{chrom}\t{i * BIN}\t{i * BIN + 5}\t+')
genes.write_text('\n'.join(rows) + '\n')

result = compartment(root / 'gc-with-genes', clr, {'gc': gc}, genes=genes, view='chrom', axis='E1')
track = result_table(result, 'e1')
assert 'genes' in track
for region in result['facts']['regions']:
    assert region['start'] == 0 and region['end'] == N * BIN
    assert set(region['gene_rhos']) == {'E1', 'E2', 'E3'}
    rhos = {k: v for k, v in region['gene_rhos'].items() if v is not None}
    assert region['best_gene_vector'] == max(rhos, key=lambda k: abs(rhos[k]))
    part = track.loc[track.chrom.eq(region['chrom'])]
    rho = region['gene_rhos']['E1']
    assert np.isclose(spearmanr(part.genes, part.E1_raw).statistic, rho)
    assert spearmanr(part.genes, np.sign(rho) * part.E1_raw).statistic > 0

axes = result_table(result, 'axes').set_index('region')
regions = {r['region']: r for r in result['facts']['regions']}
assert set(axes.index) == set(regions)
for name, region in regions.items():
    row = axes.loc[name]
    assert row.chosen == region['chosen'] and row.best_gene_vector == region['best_gene_vector']
    for v in ('E1', 'E2', 'E3'):
        for kind, got, signed in (('gene', region['gene_rhos'][v], True), ('gc', region['rhos'][v], False)):
            want = row[f'{kind}_rho_{v}'] if signed else abs(row[f'gc_rho_{v}'])   # region rhos for GC are |rho|
            assert (got is None and np.isnan(want)) or np.isclose(want, got), (name, kind, v)
off = [n for n, r in regions.items() if r['chosen'] and r['best_gene_vector'] != r['chosen']]
assert result_table(result, 'summary').regions_off_gene_axis.iloc[0] == len(off)
assert ('regions_where_another_vector_follows_genes_better' in result['facts']) and \
    sorted(result['facts']['regions_where_another_vector_follows_genes_better']) == sorted(off)

facts = result['facts']
assert facts['orientation_check_track'] == 'genes per bin (TSS)'
for region in regions.values():
    assert np.isclose(region['check_rho'], region['gene_rhos'][region['chosen']])
want = sorted(n for n, r in regions.items() if r['check_rho'] < 0)
assert want and sorted(facts['regions_opposite_sign_on_check_track']) == want     # genes on the B bins of the toy
assert result_table(result, 'summary').regions_opposite_on_check_track.iloc[0] == len(want)
assert any('runs the other way' in n for n in result['notes'])

plain = compartment(root / 'gc-only', clr, {'gc': gc}, view='chrom', axis='E1')
assert all('gene_rhos' not in r for r in plain['facts']['regions'])
assert result_table(plain, 'e1').E1.equals(track.E1)
assert not any(c.startswith('gene_rho') or c == 'best_gene_vector' for c in result_table(plain, 'axes'))
assert 'regions_where_another_vector_follows_genes_better' not in plain['facts']
assert plain['facts']['orientation_check_track'] is None and 'cannot fail' in plain['facts']['orientation_check']
assert 'regions_opposite_sign_on_check_track' not in plain['facts']
assert any('cannot fail' in n for n in plain['notes'])
