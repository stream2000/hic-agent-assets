"""An indexed FASTA supplies missing GC using the exact map bins."""
import sys
from pathlib import Path

import numpy as np
from pyfaidx import Fasta
from _fixture import BIN, N, compartment, gc_table, result_table, toy

root = Path(sys.argv[1])
clr = toy(root / 'map.cool', ('chr1', 'contig_7'))
fasta_path = root / 'ref.fa'
expected = np.array([i % 5 / 5. for i in range(N)])
with fasta_path.open('w') as handle:
    handle.write('>chr1\n')
    for i in range(N):
        handle.write('A' * BIN + '\n')
    handle.write('>contig_7\n')
    for v in expected:
        num_gc = round(v * (BIN - 10))
        handle.write('G' * num_gc + 'A' * (BIN - 10 - num_gc) + 'N' * 10 + '\n')
Fasta(str(fasta_path)).close()
for case, refs in [('missing-table', {'fasta': fasta_path}), ('missing-contig', {'fasta': fasta_path, 'gc': root / 'gc.parquet'})]:
    gc_table(root / 'gc.parquet', toy(root / 'partial.cool'))
    result = compartment(root / case, clr, refs, view='chrom')
    track = result_table(result, 'e1')
    np.testing.assert_allclose(track.loc[track.chrom == 'contig_7', 'GC'], expected)
    assert result['facts']['gc_sources']['contig_7']['source'] == 'fasta'
    assert result['facts']['gc_sources']['chr1']['source'] == ('table' if 'gc' in refs else 'fasta')
    assert any('indexed FASTA' in note and 'contig_7' in note for note in result['notes'])
