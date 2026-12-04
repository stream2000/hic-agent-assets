"""The gene reader (recipes/_genes.py read_genes) reads the formats a `genes` input names: GTF, a tab-separated table
with a header, a headerless BED6 and BED12, each also gzipped; the TSS comes from the strand (a + gene's start, a - gene's
end - 1, 0-based)."""
import gzip
import sys
from pathlib import Path

import _fixture  # noqa: F401  (puts the recipes on the path)
from _genes import read_genes

work = Path(sys.argv[1])
gtf = ('chr1\tx\tgene\t101\t200\t.\t+\t.\tgene_id "g1"; gene_name "A";\n'
       'chr1\tx\tgene\t301\t400\t.\t-\t.\tgene_id "g2"; gene_name "B";\n')
bed6 = 'chr1\t100\t200\tg1\t0\t+\nchr1\t300\t400\tg2\t0\t-\n'
files = {'genes.gtf': gtf,
         'genes.tsv': 'chrom\tstart\tend\tstrand\tgene_id\nchr1\t100\t200\t+\tg1\nchr1\t300\t400\t-\tg2\n',
         'genes.bed': bed6,
         'genes12.bed': ''.join(line + '\t100\t200\t0\t1\t100,\t0,\n' for line in bed6.splitlines())}
for name, text in files.items():
    (work / name).write_text(text)
    with gzip.open(work / (name + '.gz'), 'wt') as h:
        h.write(text)
    for path in (work / name, work / (name + '.gz')):
        g = read_genes(path)
        assert g.tss.tolist() == [100, 399] and g.strand.tolist() == ['+', '-'], (path.name, g.to_dict('list'))
print('ok: GTF, headed TSV, BED6 and BED12 (and gzipped) give the TSS by strand')
