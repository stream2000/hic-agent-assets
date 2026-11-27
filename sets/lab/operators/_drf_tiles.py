"""CustardPy two-stage median filtering on bounded cis tiles."""
import numpy as np
from scipy.ndimage import median_filter


def validate_range(resolution, drf_range, smooth):
    lo, hi = drf_range
    first, last = int(lo / resolution) + 1, int(hi / resolution)
    if lo < 0 or lo >= hi or first > last:
        raise ValueError('drf_range must contain at least one positive bin offset')
    if smooth < 1 or smooth % 2 != 1:
        raise ValueError('median_size must be a positive odd integer')
    return first, last


def relative_tile(sample, reference, rows, cols, smooth):
    """Two-stage filtering. Caller supplies >=2 radii of halo around needed pixels."""
    ref = median_filter(np.log1p(reference[rows, cols].toarray()), size=smooth, mode='reflect')
    return median_filter(np.log1p(sample[rows, cols].toarray()) - ref, size=smooth, mode='reflect')


def drf_values(sample, reference, resolution, drf_range, median_size=3, chunk_bins=128):
    first, last = validate_range(resolution, drf_range, median_size)
    n = sample.shape[0]
    if reference.shape != sample.shape:
        raise ValueError('sample and reference cis matrices must share the same bins')
    if chunk_bins < 1:
        raise ValueError('chunk_bins must be positive')
    downstream, upstream = np.zeros(n), np.zeros(n)
    halo = 2 * (median_size // 2)
    for start in range(last, n - last, chunk_bins):
        end = min(start + chunk_bins, n - last)
        r0, r1 = max(0, start - halo), min(n, end + halo)
        c0, c1 = max(0, start - last - halo), min(n, end + last + halo)
        # Source downstream uses M[i+k,i], upstream M[i,i-k]. Symmetric inputs
        # and symmetric filtering permit reading both from one row-oriented tile.
        tile = relative_tile(sample, reference, slice(r0, r1), slice(c0, c1), median_size)
        for i in range(start, end):
            downstream[i] = tile[i-r0, i+first-c0:i+last+1-c0].mean()
            upstream[i] = tile[i-r0, i-last-c0:i-first+1-c0].mean()
    inside = (np.arange(n) >= last) & (np.arange(n) < n-last)
    return downstream, upstream, inside
