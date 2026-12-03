"""Phased names use a length-checked alias, while exact phased gene names work without GC."""
import sys
from pathlib import Path

import numpy as np

from _fixture import BIN, N, compartment, gc_table, result_table, toy
from _hic import reference_contig

root = Path(sys.argv[1])
chroms = ('chr1_maternal', 'chr1pat')
clr = toy(root / 'phased.cool', chroms)
ref = toy(root / 'ref.cool')
gc = root / 'gc.parquet'
gc_table(gc, ref)
result = compartment(root / 'alias', clr, {'gc': gc}, chroms='autosomes', view='chrom')
assert result['facts']['gc_sources'] == {chrom: {'source': 'table', 'contig': 'chr1'} for chrom in chroms}
assert result_table(result, 'e1').groupby('chrom').E1.count().eq(N).all()
assert reference_contig('chr1_maternal', 100, {'chr1': 101}) is None
assert reference_contig('chr1_maternal', 100, {'chr1': 100, '1': 100}) is None

genes = root / 'genes.tsv'
rows = ['chrom\tstart\tend\tstrand']
for chrom in chroms:
    for i in range(0, N, 3):
        rows.append(f'{chrom}\t{i * BIN}\t{i * BIN + 5}\t+')
genes.write_text('\n'.join(rows) + '\n')
result = compartment(root / 'genes', clr, genes=genes, orientation='gene_density', view='chrom')
track = result_table(result, 'e1')
assert track.GC.isna().all()
assert track.orientation_phased.all()
assert set(track.genes) == {0., 1.}

# Selecting phased X copies alongside autosomes leaves the main saddle and its denominator on the autosomes.
# Both copies get their own row and are still available for a query that asks for X.
from _fixture import job, parameters

mixed = toy(root / 'mixed.cool', ('chr1', 'chrXmat', 'chrXpat'))
classes = mixed.bins()[:][['chrom', 'start', 'end']]
classes['E1'] = (classes.start // BIN % 6) - 2.5
path = root / 'classes.tsv'
classes.loc[classes.chrom == 'chrXpat', 'E1'] = float('nan')
classes.to_csv(path, sep='\t', index=False)
inputs = {'map': mixed.uri, 'track': str(path)}
p = parameters('compartment_strength', classes='sign', chroms='all')
all_parts = job(root / 'mixed-saddle', 'saddle.py', inputs, p)
auto = job(root / 'auto-saddle', 'saddle.py', inputs, dict(p, chroms='autosomes'))
parts = result_table(all_parts, 'parts').set_index('part')
assert set(parts.index) == {'autosomes', 'chrXmat', 'chrXpat'}
assert (parts.loc[['autosomes', 'chrXmat'], 'corner_pixels'] > 0).all()
empty = parts.loc['chrXpat']
assert empty.corner_pixels == 0 and empty.regions_without_track == 'chrXpat'
assert np.isnan(empty.strength_product)
assert parts.loc['autosomes', 'strength_product'] == result_table(auto, 'strength').iloc[0].strength_product
