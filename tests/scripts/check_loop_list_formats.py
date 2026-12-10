"""The loop lists a CustardPy sample folder already holds read as BEDPE (_loops.read_bedpe, read_calls), so
reference_loops calls= and loop_strength loops= take them as given: Juicer HiCCUPS merged_loops.bedpe (a '#chr1 x1 ...'
header and a juicer_tools version line), Mustache's table (BIN1_CHR BIN1_START BIN1_END BIN2_CHROMOSOME BIN2_START
BIN2_END FDR DETECTION_SCALE) and Fit-Hi-C's merge-filter output (gzip; chr1 mid1 chr2 mid2 ..., the bin's middle).
The Fit-Hi-C list is made here by Fit-Hi-C's own merge-filter.sh (as CustardPy run_fithic.sh:81-85 calls it) from a
small significances file: every row read is a significant bin pair of the input, on the 25 kb grid; a list of one
single-bin component still reads its bin (the size from the component's span)."""
import gzip
import subprocess
import sys
from pathlib import Path

import _fixture  # noqa: F401  (puts recipes/ on the path)
import _loops

root = Path(sys.argv[1])
MERGE = '/opt/fithic/fithic/utils/merge-filter.sh'
SIZE = 25_000


def significances(path, rows):
    """A Fit-Hi-C significances file: header, then chr1 mid1 chr2 mid2 count p q bias1 bias2 expected."""
    with gzip.open(path, 'wt') as fh:
        fh.write('chr1\tfragmentMid1\tchr2\tfragmentMid2\tcontactCount\tp-value\tq-value\tbias1\tbias2\tExpCC\n')
        for chrom, a, b, count, p, q in rows:
            fh.write(f'{chrom}\t{a * SIZE + SIZE // 2}\t{chrom}\t{b * SIZE + SIZE // 2}\t{count}\t{p}\t{q}\t1.0\t1.0\t2.0\n')


def merged(name, rows):
    source = root / f'{name}.significances.txt.gz'
    significances(source, rows)
    out = root / name / f'{name}_{SIZE}.merged.gz'
    out.parent.mkdir()
    done = subprocess.run(['bash', MERGE, str(source), str(SIZE), str(out), '0.01'], capture_output=True, text=True)
    assert done.returncode == 0 and out.is_file(), done.stdout + done.stderr
    return out


# bins (index k: [k * SIZE, (k + 1) * SIZE)); a component of two neighbours, one of one, one not significant
rows = [('chr1', 4, 20, 80, 1e-12, 1e-10), ('chr1', 5, 20, 60, 1e-9, 1e-7), ('chr1', 40, 50, 30, 1e-6, 1e-4),
        ('chr2', 8, 30, 12, 0.2, 0.5)]
significant = {(c, a * SIZE, b * SIZE) for c, a, b, _, _, q in rows if q <= 0.01}
calls = _loops.read_calls(merged('two', rows))
assert len(calls) >= 2, calls
for r in calls.itertuples():
    assert r.end1 - r.start1 == SIZE and r.end2 - r.start2 == SIZE, r
    assert (r.chrom1, r.start1, r.start2) in significant, (r, significant)
one = _loops.read_bedpe(merged('one', [('chr3', 7, 11, 9, 1e-8, 1e-6)]))
assert one.values.tolist() == [['chr3', 7 * SIZE, 8 * SIZE, 'chr3', 11 * SIZE, 12 * SIZE]], one

mustache = root / 'loop.cool.5kb.tsv'
mustache.write_text('BIN1_CHR\tBIN1_START\tBIN1_END\tBIN2_CHROMOSOME\tBIN2_START\tBIN2_END\tFDR\tDETECTION_SCALE\n'
                    'chr1\t27100000\t27105000\tchr1\t27280000\t27285000\t3.18e-05\t2.11\n'
                    'chr1\t27610000\t27615000\tchr1\t27660000\t27665000\t0.0156\t2.11\n')
assert _loops.read_calls(mustache).values.tolist() == [['chr1', 27100000, 27105000, 'chr1', 27280000, 27285000],
                                                       ['chr1', 27610000, 27615000, 'chr1', 27660000, 27665000]]
hiccups = root / 'merged_loops.bedpe'
hiccups.write_text('#chr1\tx1\tx2\tchr2\ty1\ty2\tname\tscore\tstrand1\tstrand2\tcolor\tobserved\n'
                   '# juicer_tools version 1.22.01\n'
                   'chr10\t72350000\t72375000\tchr10\t73050000\t73075000\t.\t.\t.\t.\t0,255,255\t55.0\n')
assert _loops.read_calls(hiccups).values.tolist() == [['chr10', 72350000, 72375000, 'chr10', 73050000, 73075000]]
print('HiCCUPS, Mustache and Fit-Hi-C merged lists read as BEDPE; Fit-Hi-C rows are its significant bins')
