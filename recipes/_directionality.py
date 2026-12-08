"""Directionality index (Dixon et al. 2012, Nature 485:376) of every bin of one sample's contact map, as DI-HMM reads it.

For a bin i of a chromosome of n bins and d = window / bin_size, A is the sum of the map's raw counts from i to the d
bins upstream of it (bins i-d .. i-1), B the sum to the d bins downstream (i+1 .. i+d), the bin itself left out;
E = (A + B) / 2 and

    DI = ((B - A) / |B - A|) * ((A - E)^2 / E + (B - E)^2 / E)

(a positive DI = a downstream contact bias). Near a chromosome end each flank uses the bins available there, as in
Dixon's DI_from_matrix.pl:48-63. DI is empty when A + B = 0 and 0 when A = B > 0.

A and B are formed from the pixel table, not a dense matrix (O(nnz) in memory)."""
import cooler
import numpy as np
import pandas as pd

from _hic import select_chroms


def window_sums(bin1, bin2, value, n, d):
    """(A, B) of the n bins of one chromosome from its upper-triangle pixels (bin ids relative to the chromosome)."""
    gap = bin2 - bin1
    keep = (gap > 0) & (gap <= d) & np.isfinite(value)
    i, j, v = bin1[keep], bin2[keep], value[keep]
    return (np.bincount(j, weights=v, minlength=n), np.bincount(i, weights=v, minlength=n))   # j has i upstream of it; i has j downstream


def directionality_index(upstream, downstream):
    """DI from A and B, empty where a bin has no contact within the window on either side."""
    a, b = upstream.astype(float), downstream.astype(float)
    e = (a + b) / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        chi = (a - e) ** 2 / e + (b - e) ** 2 / e
    di = np.where(b == a, 0.0, np.sign(b - a) * chi)
    di[e == 0] = np.nan
    return di


def read_track(uri, params):
    """The per-bin table chrom start end upstream downstream di of the selected chromosomes, the bin size and the realized flank in bins."""
    clr = cooler.Cooler(uri)
    bin_size = clr.binsize
    window = params['di_window']
    if not bin_size or window <= 0:
        raise ValueError('directionality index needs fixed bins and a positive di_window')
    # The whole bins that fit in the window, as CustardPy's DirectionalityIndex.py floors it.
    d = window // bin_size
    if not d:
        raise ValueError(f'di_window must span at least one bin ({bin_size} bp)')
    chroms = select_chroms(clr, params['chroms'])
    if not chroms:
        raise ValueError('no chromosomes selected')
    matrix = clr.matrix(balance=False, as_pixels=True, join=False)
    frames = []
    for chrom in chroms:
        bins = clr.bins().fetch(chrom)
        offset, end = clr.extent(chrom)
        pixels = matrix[offset:end, offset:end]
        upstream, downstream = window_sums(pixels.bin1_id.to_numpy('int64') - offset,
                                           pixels.bin2_id.to_numpy('int64') - offset,
                                           pixels['count'].to_numpy(float), len(bins), d)
        frame = bins[['chrom', 'start', 'end']].copy()
        frame['chrom'] = frame.chrom.astype(str)
        frame['upstream'], frame['downstream'] = upstream, downstream
        frame['di'] = directionality_index(upstream, downstream)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), bin_size, d
