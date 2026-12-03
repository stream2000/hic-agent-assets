"""axis genes: per region the leading vector with the largest |Spearman rho| with genes per bin, signed so that it
rises with gene density, which is what cooltools eigs_cis gives as E1 with genes per bin as the phasing track and
sort_metric='spearmanr'. The default stays E1: with a gene table it counts the regions where another vector follows
genes better and the lead in rho (regions_off_gene_axis, off_gene_axis_gap_min/max; a declared problem), and keeps
E1 there. axis=genes without a gene table is refused."""
import sys
from pathlib import Path

import cooltools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _fixture import BIN, N, compartment, gc_table, result_table, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool', ('chr1', 'chr2'))
gc = root / 'gc.parquet'
gc_table(gc, clr)
base = result_table(compartment(root / 'e1', clr, {'gc': gc}, view='chrom', axis='E1'), 'e1')

# genes placed where E3 is high on chr1 and where E1 is high on chr2: auto must pick E3 on chr1, E1 on chr2 (E2 has a
# negative eigenvalue on the toy map and is never a candidate)
genes = root / 'genes.tsv'
rows = ['chrom\tstart\tend\tstrand']
for chrom, vec in (('chr1', 'E3_raw'), ('chr2', 'E1_raw')):
    part = base.loc[base.chrom.eq(chrom)].reset_index(drop=True)
    order = part[vec].rank(method='first')
    for i, rank in enumerate(order):
        for _ in range(int(rank) // 4):
            rows.append(f'{chrom}\t{i * BIN + 10}\t{i * BIN + 20}\t+')
genes.write_text('\n'.join(rows) + '\n')

auto = compartment(root / 'auto', clr, {'gc': gc}, genes=genes, view='chrom', axis='genes')
track = result_table(auto, 'e1')
regions = {r['region']: r for r in auto['facts']['regions']}
assert regions['chr1']['chosen'] == 'E3' and regions['chr2']['chosen'] == 'E1', {k: r['chosen'] for k, r in regions.items()}
for name, r in regions.items():
    assert r['axis_from'] == 'genes' and r['chosen'] == r['best_gene_vector']
    part = track.loc[track.chrom.eq(name)]
    assert spearmanr(part.genes, part.E1).statistic > 0          # A = gene-rich
    assert np.allclose(np.abs(part.E1), np.abs(part[f'{r["chosen"]}_raw']), equal_nan=True)
assert 'choices' not in auto['facts']
assert auto['facts']['orientation_check_track'] == 'GC'
assert result_table(auto, 'summary').regions_off_gene_axis.iloc[0] == 0

# the standard tool: cooltools eigs_cis with genes per bin as the phasing track, sorted by Spearman
bins = track[['chrom', 'start', 'end', 'genes']].rename(columns={'genes': 'phase'})
view = pd.DataFrame({'chrom': ['chr1', 'chr2'], 'start': 0, 'end': N * BIN, 'name': ['chr1', 'chr2']})
np.random.seed(42)
_, ref = cooltools.eigs_cis(clr, phasing_track=bins, view_df=view, n_eigs=3, clr_weight_name='weight',
                            ignore_diags=2, clip_percentile=99.9, sort_metric='spearmanr')
merged = track.merge(ref[['chrom', 'start', 'E1']].rename(columns={'E1': 'ref'}), on=['chrom', 'start'])
ok = merged.E1.notna() & merged.ref.notna()
assert ok.sum() > 30 and np.allclose(merged.E1[ok], merged.ref[ok], atol=1e-8), (merged.E1 - merged.ref).abs().max()

# the default E1 with a gene table: E1 kept everywhere; chr1, where E3 follows genes, is counted with the lead in rho
plain = compartment(root / 'plain', clr, {'gc': gc}, genes=genes, view='chrom')
regions = {r['region']: r for r in plain['facts']['regions']}
assert all(r['chosen'] == 'E1' for r in regions.values()), {k: r['chosen'] for k, r in regions.items()}
np.testing.assert_allclose(result_table(plain, 'e1').E1, base.E1)
summary = result_table(plain, 'summary').iloc[0]
lead = abs(regions['chr1']['gene_rhos']['E3']) - abs(regions['chr1']['gene_rhos']['E1'])
assert summary.regions_off_gene_axis == 1 and lead > 0.3, (summary.regions_off_gene_axis, lead)
assert np.isclose(summary.off_gene_axis_gap_min, lead) and np.isclose(summary.off_gene_axis_gap_max, lead)
axes = result_table(plain, 'axes').set_index('region')
assert axes.loc['chr1', 'best_gene_vector'] == 'E3' and 0 <= axes.loc['chr1', 'A_fraction'] <= 1
# no gene table: no gene columns, and axis=genes is refused
nogenes = compartment(root / 'nogenes', clr, {'gc': gc}, view='chrom')
assert np.isnan(result_table(nogenes, 'summary').iloc[0].regions_off_gene_axis)
try:
    compartment(root / 'refused', clr, {'gc': gc}, view='chrom', axis='genes')
except Exception as exc:
    assert 'axis=genes' in str(exc), exc
else:
    raise AssertionError('axis=genes without a gene table ran')
print('ok')
