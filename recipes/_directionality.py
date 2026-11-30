"""Directionality index (Dixon et al. 2012, Nature 485:376) of every bin of one sample's contact map.

For a bin i of a chromosome of n bins and d = window / bin_size, A is the sum of the map's values from i to the d bins
upstream of it (bins i-d .. i-1), B the sum to the d bins downstream (i+1 .. i+d), the bin itself left out; E = (A + B) / 2 and

    DI = ((B - A) / |B - A|) * ((A - E)^2 / E + (B - E)^2 / E)

(a positive DI = a downstream contact bias). With ends='none', h1d 0.2.10's rule leaves bins within d bins of either
chromosome end empty. With ends='cut_window', each flank uses the bins available at the end, as in Dixon's
DI_from_matrix.pl:48–63. Either setting leaves DI empty when A + B = 0 and gives 0 when A = B > 0.

A and B are formed from the pixel table, not a dense matrix (O(nnz) in memory). With weight NONE the values are the raw
counts; with a balancing column the balanced values, where the contacts of a masked bin (weight NaN) are absent and the
DI of a masked bin is empty."""
import cooler
import numpy as np
import pandas as pd

from _hic import select_chroms

RAW = 'NONE'


def window_sums(bin1, bin2, value, n, d):
    """(A, B) of the n bins of one chromosome from its upper-triangle pixels (bin ids relative to the chromosome)."""
    gap = bin2 - bin1
    keep = (gap > 0) & (gap <= d) & np.isfinite(value)
    i, j, v = bin1[keep], bin2[keep], value[keep]
    return (np.bincount(j, weights=v, minlength=n), np.bincount(i, weights=v, minlength=n))   # j has i upstream of it; i has j downstream


def directionality_index(upstream, downstream, d, valid=None, *, ends='none'):
    """Compute DI from A and B, leaving bins with no in-window contacts empty."""
    n = len(upstream)
    a, b = upstream.astype(float).copy(), downstream.astype(float).copy()
    cut = np.zeros(n, dtype=bool)
    if ends == 'none':
        cut[:d] = cut[n - d:] = True
    if valid is not None:
        cut |= ~valid
    a[cut], b[cut] = np.nan, np.nan
    e = (a + b) / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        chi = (a - e) ** 2 / e + (b - e) ** 2 / e
    di = np.where(b == a, 0.0, np.sign(b - a) * chi)
    di[~np.isfinite(a + b) | (e == 0)] = np.nan
    return a, b, di


def read_track(uri, params):
    clr = cooler.Cooler(uri)
    bin_size = clr.binsize
    window = params['di_window']
    if not bin_size or window < bin_size or window % bin_size:
        raise ValueError(f'di_window {window} bp must be a positive multiple of the fixed bin size ({bin_size} bp)')
    d = window // bin_size
    ends = params['ends']
    if ends not in ('none', 'cut_window'):
        raise ValueError(f"ends must be 'none' or 'cut_window', got {ends!r}")
    weight = params['weight']
    if weight != RAW and weight not in clr.bins().columns:
        raise ValueError(f'no {weight!r} bin column in {uri}; give a balancing column or weight="NONE"')
    chroms = select_chroms(clr, params['chroms'])
    if not chroms:
        raise ValueError('no chromosomes selected')
    matrix = clr.matrix(balance=False if weight == RAW else weight, as_pixels=True, join=False)
    column = 'count' if weight == RAW else 'balanced'
    frames = []
    for chrom in chroms:
        bins = clr.bins().fetch(chrom)
        offset, end = clr.extent(chrom)
        pixels = matrix[offset:end, offset:end]
        upstream, downstream = window_sums(pixels.bin1_id.to_numpy('int64') - offset,
                                           pixels.bin2_id.to_numpy('int64') - offset,
                                           pixels[column].to_numpy(float), len(bins), d)
        valid = None if weight == RAW else np.isfinite(bins[weight].to_numpy(float))
        a, b, di = directionality_index(upstream, downstream, d, valid, ends=ends)
        frame = bins[['chrom', 'start', 'end']].copy()
        frame['chrom'] = frame.chrom.astype(str)
        frame['upstream'], frame['downstream'], frame['di'] = a, b, di
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), bin_size
