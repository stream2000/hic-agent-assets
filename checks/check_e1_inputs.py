"""compartment_eigenvector (e1.py) on inputs that recur: GC, arms, phased names and ICE flags.
- an indexed FASTA supplies GC on the exact map bins where the GC table is missing or lacks a contig;
- with view=arms (whole chromosomes are the default, which ignores the arms table) a chromosome missing from the arm
  table, or every chromosome when the table is missing, is read whole; an arm with no GC sequence has no E1, the covered arm keeps its E1;
- phased contig names take GC from the unphased contig through a length-checked alias; gene-density orientation works
  on phased names without GC;
- a chromosome whose stored ICE did not converge is flagged per bin and in the facts, and the summary gives the counts
  without it beside the counts with it."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyfaidx import Fasta

from _fixture import BIN, N, compartment, gc_table, result_table, set_attrs, toy
from _hic import reference_contig

root = Path(sys.argv[1])

# GC from an indexed FASTA: the table missing, or the table lacking contig_7
clr = toy(root / 'map.cool', ('chr1', 'contig_7'))
fasta_path = root / 'ref.fa'
expected = np.array([i % 5 / 5. for i in range(N)])
with fasta_path.open('w') as handle:
    handle.write('>chr1\n' + ('A' * BIN + '\n') * N + '>contig_7\n')
    for v in expected:
        num_gc = round(v * (BIN - 10))
        handle.write('G' * num_gc + 'A' * (BIN - 10 - num_gc) + 'N' * 10 + '\n')
Fasta(str(fasta_path)).close()
gc_table(root / 'gc.parquet', toy(root / 'partial.cool'))
for case, refs in [('missing-table', {'fasta': fasta_path}), ('missing-contig', {'fasta': fasta_path, 'gc': root / 'gc.parquet'})]:
    result = compartment(root / case, clr, refs, view='chrom')
    track = result_table(result, 'e1')
    np.testing.assert_allclose(track.loc[track.chrom == 'contig_7', 'GC'], expected)
    assert result['facts']['gc_sources']['contig_7']['source'] == 'fasta'
    assert result['facts']['gc_sources']['chr1']['source'] == ('table' if 'gc' in refs else 'fasta')

# arms: chr1 split in two arms, chr2 not in the arm table; no GC on chr1_p
clr = toy(root / 'arms.cool', ('chr1', 'chr2'))
gc = root / 'gc-arms.parquet'
reference = gc_table(gc, clr)
arms = root / 'arms.tsv'
arms.write_text('chrom\tstart\tend\tname\nchr1\t0\t12000\tchr1_p\nchr1\t12000\t24000\tchr1_q\n')
result = compartment(root / 'arms', clr, {'gc': gc, 'arms': arms}, view='arms')
assert [r['region'] for r in result['facts']['regions']] == ['chr1_p', 'chr1_q', 'chr2']
assert result_table(result, 'e1').query('chrom == "chr2"').E1.count() == N
result = compartment(root / 'no-arms', clr, {'gc': gc, 'arms': root / 'missing.tsv'}, view='arms')   # no arm table
assert [r['region'] for r in result['facts']['regions']] == ['chr1', 'chr2']
result = compartment(root / 'default', clr, {'gc': gc, 'arms': arms})
assert [r['region'] for r in result['facts']['regions']] == ['chr1', 'chr2'] and result['facts']['view'] == 'chrom'
reference.loc[(reference.chrom == 'chr1') & (reference.start < 12 * BIN), 'GC'] = np.nan
reference.to_parquet(gc, index=False)
result = compartment(root / 'arm-no-gc', clr, {'gc': gc, 'arms': arms}, view='arms')
track = result_table(result, 'e1').query('chrom == "chr1"')
assert result['facts']['regions_without_gc'] == ['chr1_p']
assert track.loc[track.start < 12000, 'E1'].isna().all() and track.loc[track.start >= 12000, 'E1'].notna().any()

# phased names
chroms = ('chr1_maternal', 'chr1pat')
clr = toy(root / 'phased.cool', chroms)
gc_table(root / 'gc-phased.parquet', toy(root / 'ref.cool'))
result = compartment(root / 'alias', clr, {'gc': root / 'gc-phased.parquet'}, chroms='autosomes', view='chrom')
assert result['facts']['gc_sources'] == {chrom: {'source': 'table', 'contig': 'chr1'} for chrom in chroms}
assert result_table(result, 'e1').groupby('chrom').E1.count().eq(N).all()
assert reference_contig('chr1_maternal', 100, {'chr1': 101}) is None
assert reference_contig('chr1_maternal', 100, {'chr1': 100, '1': 100}) is None
genes = root / 'genes.tsv'
genes.write_text('chrom\tstart\tend\tstrand\n' + ''.join(f'{chrom}\t{i * BIN}\t{i * BIN + 5}\t+\n'
                                                          for chrom in chroms for i in range(0, N, 3)))
track = result_table(compartment(root / 'genes', clr, genes=genes, orientation='gene_density', view='chrom'), 'e1')
assert track.GC.isna().all() and track.oriented.all() and set(track.genes) == {0., 1.}

# a chromosome whose stored ICE did not converge: the toy's own weights kept (cooler balance's store, isolated from the
# fit's tolerance), flags [True, False]
clr = toy(root / 'ice.cool', ('chr1', 'chr2'))
set_attrs(clr, cis_only=True, converged=[True, False], max_iters=1)


def same_weights(work, nproc, store=False, store_name='weight', **kwargs):
    with clr.open('r') as source:
        weights, attrs = source['bins/weight'][:], dict(source['bins/weight'].attrs)
    if store:
        with work.open('r+') as dest:
            if store_name in dest['bins']:
                del dest['bins'][store_name]
            dest['bins'].create_dataset(store_name, data=weights).attrs.update(attrs)
    return weights, {'converged': np.array([True, False])}


with patch('_hic.balance_with', same_weights):
    gc_table(root / 'gc-ice.parquet', clr)
    result = compartment(root / 'ice', clr, refs={'gc': str(root / 'gc-ice.parquet')}, view='chrom')
track = result_table(result, 'e1')
summary = result_table(result, 'summary').iloc[0]
assert result['facts']['ice_nonconverged_chromosomes'] == ['chr2']
assert track.ice_nonconverged.eq(track.chrom.eq('chr2')).all()
assert summary.bins_with_E1 == 2 * N and summary.bins_with_E1_excluding_nonconverged == N
print('ok')
