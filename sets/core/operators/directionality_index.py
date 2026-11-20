"""Directionality index (Dixon et al. 2012, Nature 485:376) of every bin of one sample's contact map.

For a bin i of a chromosome of n bins and d = window / bin_size, A is the sum of the map's values from i to the d bins
upstream of it (bins i-d .. i-1), B the sum to the d bins downstream (i+1 .. i+d), the bin itself left out; E = (A + B) / 2 and

    DI = ((B - A) / |B - A|) * ((A - E)^2 / E + (B - E)^2 / E)

(a positive DI = a downstream contact bias). The window rule is h1d 0.2.10's (calculateMetrics.py DirectionalityIndex.getDI):
no value for a bin within d bins of a chromosome end, whose window would be cut. The statistic is Dixon's raw one: h1d
returns sign * log1p of it, and leaves a bin with an empty side (min(A, B) == 0) without a value; here that bin has its
value (the formula is defined whenever A + B > 0), and A == B gives 0.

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


def directionality_index(upstream, downstream, d, valid=None):
    """The DI of every bin from its A and B (see the module text); NaN within d bins of the ends and where A + B == 0."""
    n = len(upstream)
    a, b = upstream.astype(float).copy(), downstream.astype(float).copy()
    edge = np.arange(n)
    cut = (edge - d < 0) | (edge + d >= n)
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
        a, b, di = directionality_index(up, down, d, valid)
        frame = bins[['chrom', 'start', 'end']].copy()
        frame['chrom'] = frame.chrom.astype(str)
        frame['upstream'], frame['downstream'], frame['di'] = a, b, di
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    facts = dict(method='Dixon 2012 directionality index (sum form)', window=window, bin_size=bin_size, weight=weight,
                 matrix=obj.object_id, chroms=scope)
    for name in ('sample', 'condition', 'replicate'):
        # kept on the track itself: the engine copies them from the matrix only when the step's matrix is the one the dataset
        # registers, and not when the map was converted from a .hic at compile (executor._prepare looks the parent up by the
        # registered id), and the profile and the delivered table need them
        if obj.facts.get(name) is not None:
            facts[name] = obj.facts[name]
    if 'sampling' in obj.facts:
        facts['depth_seed'] = obj.facts['sampling']['seed']
    settings = {'balance_scope': balance_scope(clr, obj, weight)} if weight != RAW else {'values': 'raw counts'}
    return output('track', write_table(ctx, 'directionality_index.parquet', table, facts),
                  facts=facts, stats={'n_bins': len(table), 'n_defined': int(table.di.notna().sum()), 'settings': settings})
