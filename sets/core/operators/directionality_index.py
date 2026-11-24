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

from . import _chromnames
from ._common import balance_scope, output, write_table
from ._juicer import require_cooler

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


def run(ctx, inputs, params):
    items = inputs['matrix']
    obj = items[0]
    require_cooler(obj, 'directionality_index')
    clr = cooler.Cooler(obj.uri)
    bin_size = int(clr.binsize)
    window = int(params['di_window'])
    if window < bin_size or window % bin_size:
        raise ValueError(f'di_window {window} is not a multiple of the bin size {bin_size}: the window is whole bins')
    d = window // bin_size
    ends = params.get('ends', 'none')
    if ends not in ('none', 'cut_window'):
        raise ValueError(f"ends must be 'none' or 'cut_window', got {ends!r}")
    weight = params.get('weight') or RAW
    if weight != RAW and weight not in clr.bins().columns:
        raise ValueError(f"the matrix of {obj.facts.get('sample')} has no balancing column {weight!r} "
                         f"(it holds {[c for c in clr.bins().columns if c not in ('chrom', 'start', 'end')]}); weight NONE reads the raw counts")
    names = list(clr.chromnames)
    asked = params.get('chroms') or []
    if asked:
        renamed = _chromnames.rename(asked, names, {c: int(s) for c, s in clr.chromsizes.items()})
        scope = [renamed.get(c, c) for c in asked]
        missing = [c for c in scope if c not in names]
        if missing:
            raise ValueError(f"chroms {missing} are not in the matrix (it has {_chromnames.show(names, 30)})")
    else:
        scope = names
    matrix = clr.matrix(balance=False if weight == RAW else weight, as_pixels=True, join=False)
    column = 'count' if weight == RAW else 'balanced'
    frames = []
    for chrom in scope:
        bins = clr.bins().fetch(chrom)[['chrom', 'start', 'end'] + ([] if weight == RAW else [weight])].reset_index(drop=True)
        offset = int(clr.offset(chrom))
        px = matrix.fetch(chrom)
        n = len(bins)
        up, down = window_sums(px['bin1_id'].to_numpy('int64') - offset, px['bin2_id'].to_numpy('int64') - offset,
                               px[column].to_numpy(float), n, d)
        valid = None if weight == RAW else np.isfinite(bins[weight].to_numpy(float))
        a, b, di = directionality_index(up, down, d, valid, ends=ends)
        frame = bins[['chrom', 'start', 'end']].copy()
        frame['chrom'] = frame.chrom.astype(str)
        frame['upstream'], frame['downstream'], frame['di'] = a, b, di
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    facts = dict(method='Dixon 2012 directionality index (sum form)', window=window, bin_size=bin_size, weight=weight,
                 matrix=obj.object_id, chroms=scope, ends=ends)
    if 'sampling' in obj.facts:
        facts['depth_seed'] = obj.facts['sampling']['seed']
    settings = {'balance_scope': balance_scope(clr, obj, weight)} if weight != RAW else {'values': 'raw counts'}
    return output('track', write_table(ctx, 'directionality_index.parquet', table, facts),
                  facts=facts, stats={'n_bins': len(table), 'n_defined': int(table.di.notna().sum()), 'settings': settings})
