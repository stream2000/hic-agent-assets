"""With view=arms (whole chromosomes are the default), the whole-chromosome fallback preserves chromosomes missing
from a complete or partial arm table; the default ignores the arms table."""
import sys
from pathlib import Path

from _fixture import N, compartment, gc_table, result_table, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool', ('chr1', 'chr2'))
gc = root / 'gc.parquet'
gc_table(gc, clr)
arms = root / 'arms.tsv'
arms.write_text('chrom\tstart\tend\tname\nchr1\t0\t12000\tchr1_p\nchr1\t12000\t24000\tchr1_q\n')
for path, regions in [(root / 'missing.tsv', ['chr1', 'chr2']), (arms, ['chr1_p', 'chr1_q', 'chr2'])]:
    result = compartment(root / path.stem, clr, {'gc': gc, 'arms': path}, view='arms')
    assert [r['region'] for r in result['facts']['regions']] == regions
    assert result_table(result, 'e1').query('chrom == "chr2"').E1.count() == N
    assert any('Whole chromosomes' in note and 'chr2' in note for note in result['notes'])
result = compartment(root / 'default', clr, {'gc': gc, 'arms': arms})
assert [r['region'] for r in result['facts']['regions']] == ['chr1', 'chr2'] and result['facts']['view'] == 'chrom'
