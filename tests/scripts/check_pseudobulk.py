"""Keep complete feature rows from a truncated matrix and report what the comparison lost."""
import sys
from pathlib import Path

from _fixture import job, parameters, result_table

root = Path(sys.argv[1])
header = '%%MatrixMarket matrix coordinate integer general\n'
genes = 'gene1\ngene2\ngene3\ngene4\n'
damaged_tail = '3 1 broken\n\0' + header + '% restarted\n4 2 6\n1 1 2\n1 2 3\n'
for name, matrix in (
    ('early', header + '4 2 6\n1 1 2\n1 2 3\n2 1 7\n' + damaged_tail),
    ('late', header + '4 2 4\n1 1 11\n2 2 13\n3 1 17\n4 2 19\n'),
):
    folder = root / name
    folder.mkdir()
    (folder / 'genes.tsv').write_text(genes)
    (folder / 'matrix.mtx').write_text(matrix)

annotation = root / 'genes.bed'
annotation.write_text('chr1\t0\t20\tgene1\t0\t+\nchr1\t30\t50\tgene2\t0\t+\n'
                      'chr1\t70\t90\tgene3\t0\t+\nchr12\t0\t20\tgene4\t0\t+\n')
res = job(root / 'recovered', 'pseudobulk.py',
          {'counts': {name: str(root / name) for name in ('early', 'late')}, 'genes': str(annotation)},
          parameters('pseudobulk_expression', reference='early', condition='late'))
table = result_table(res, 'logcpm')
assert table[['gene_id', 'reference_count', 'condition_count']].values.tolist() == [
    ['gene1', 5, 11], ['gene2', 7, 13],
], table
dropped = result_table(res, 'dropped_genes').set_index('chrom')
assert dropped.n_dropped.to_dict() == {'chr1': 1, 'chr12': 1}, dropped
assert dropped.n_recovered.to_dict() == {'chr1': 2, 'chr12': 0}, dropped
audit = res['facts']['matrix_recovery']['early']
assert audit['first_bad_line'] == 6, audit
assert audit['discarded_bytes'] == len(damaged_tail.encode()) and audit['repeated_tail'], audit

# Interior corruption must fail even if the prefix would be useful on its own.
matrix = root / 'early' / 'matrix.mtx'
matrix.write_text(header + '4 2 6\n1 1 2\n1 2 3\n2 1 7\n3 1 broken\n4 2 19\n')
try:
    job(root / 'corrupt', 'pseudobulk.py',
        {'counts': {name: str(root / name) for name in ('early', 'late')}},
        parameters('pseudobulk_expression', reference='early', condition='late'))
except ValueError as error:
    assert 'line 6' in str(error), error
else:
    raise AssertionError('an interior invalid record was treated as a truncated tail')
