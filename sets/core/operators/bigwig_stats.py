"""Runs inside the registered hicexplorer-3.7.2 image (pyBigWig 0.3.18; called by bin_signal): for each interval of a
TSV (chrom as the bigWig spells it, start, end; no header), the mean of the signal over the covered bases and the
number of covered bases, both exact (pyBigWig stats(type='mean' / 'coverage', exact=True): from the stored intervals,
not the zoom levels). Writes mean (repr of the double pyBigWig returns; nan when no base is covered or the chromosome
is not in the file) and covered_bp, one line per interval in input order. Not imported by the engine."""
import sys

import pyBigWig

bigwig, bins, out = sys.argv[1:4]
handle = pyBigWig.open(bigwig)
if handle is None or not handle.isBigWig():
    raise SystemExit(f'{bigwig} is not a bigWig')
lengths = handle.chroms()
with open(bins) as source, open(out, 'w') as sink:
    for line in source:
        chrom, start, end = line.rstrip('\n').split('\t')[:3]
        start, end = int(start), int(end)
        if chrom not in lengths or start >= lengths[chrom] or end <= start:
            sink.write('nan\t0\n')
            continue
        end = min(end, lengths[chrom])
        mean = handle.stats(chrom, start, end, type='mean', exact=True)[0]
        coverage = handle.stats(chrom, start, end, type='coverage', exact=True)[0]
        covered = round((coverage or 0.0) * (end - start))
        sink.write(f"{'nan' if mean is None or not covered else repr(mean)}\t{covered}\n")
