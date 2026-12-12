"""Matrix coordinates independent of the presence of a pixel at either edge."""
import csv

import cooler


def write_axes(out, maps, *, regions=None, chroms=None):
    """Both region spans in row/column order, or whole chromosomes in each cooler's own bin order."""
    path = out / 'axes.tsv'
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(('map', 'chrom', 'start', 'end', 'bin_size'))
        for m in maps:
            clr = cooler.Cooler(m['uri'])
            spans = regions or [(c, 0, size) for c, size in clr.chromsizes.items() if c in chroms]
            for chrom, start, end in spans:
                writer.writerow((m['label'], chrom, start, end, clr.binsize))
    return path
