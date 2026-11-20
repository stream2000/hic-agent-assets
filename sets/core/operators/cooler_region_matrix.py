"""cooler_region_matrix: the contacts of one region pair of a cooler/mcool matrix as a pixel table, the cooler
counterpart of hic_region_matrix (same columns, params and facts, so a step reading the table cannot tell the format).

Pixels are cooler's own `Cooler.matrix(balance=..., as_pixels=True, join=True).fetch(region, region2)`: the stored
upper triangle, one row per non-empty pixel. observed + NONE is the raw count, observed + <weight> the balanced value
(count x weight1 x weight2), oe divides by the cis expected of the same matrix (cooltools expected_cis: count.avg for
NONE, balanced.avg for a weight), per view region and diagonal, as Juicer's oe divides by its expected.

pearson is the correlation map of Lieberman-Aiden et al. 2009 (Fig. 3): the O/E of the whole view region that holds the
region (one chromosome with the expected of view=chrom), and the Pearson correlation between row i and row j of it. The
requested region(s) only choose which entries of that matrix are written; every row is correlated over all columns of
the view region. Bins the balancing masked have no row (their O/E is NaN) and the entries the expected masks near the
diagonal are missing: two rows are correlated over the columns where both are present."""
import cooler
import numpy as np
import pandas as pd

from . import _chromnames
from ._common import one, read_table, outputs

COLUMNS = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2', 'value']
# values=pearson holds about fifteen dense float64 arrays of the view region's bins squared: measured peak 0.12 GB at 1000
# bins, 1.9 GB at 4000, 4.4 GB at 6000, 7.8 GB at 8000 (bins squared; chr1 at 10 kb, 25k bins, would need about 76 GB);
# the same cap as hic_region_matrix's MAX_PEARSON_BINS, so the two recipes of one measure refuse at the same size
# (post-release/cleanup/size-guard/measure2.txt, 11-20). It is the default of the parameter max_pearson_bins (D110, 11-20:
# a published 10 or 25 kb correlation map of a large chromosome is a choice the caller can make, at that memory cost)
MAX_PEARSON_BINS = 6000


def pearson_gb(bins):
    """Measured peak memory of values=pearson for a view region of this many bins (bins squared)."""
    return 0.12 * (bins / 1000) ** 2
FILE = 'result/cooler_region_matrix.tsv'


def region(text, sizes):
    """chrom:start-end (bp, 0-based half-open; commas allowed), or a whole chromosome, as hic_region_matrix reads it.
    The chromosome may be spelled with or without chr (chr21 / 21: _chromnames, the library's alias rule); the
    matrix's own spelling is returned."""
    chrom, _, span = str(text).replace(',', '').partition(':')
    chrom = _chromnames.rename([chrom], sizes).get(chrom, chrom)
    if chrom not in sizes:
        raise ValueError(f'region {text!r}: {chrom} is not a chromosome of the matrix ({", ".join(sizes)})')
    start, _, end = span.partition('-')
    start, end = (int(start), int(end)) if span else (0, sizes[chrom])
    if not 0 <= start < end <= sizes[chrom]:
        raise ValueError(f'region {text!r}: need 0 <= start < end <= {sizes[chrom]} (the length of {chrom})')
    return chrom, start, end


def expected_of(inputs, obj, norm, first, second):
    """The expected column per (view region, diagonal) of the bound expected table, checked to belong to this matrix
    and normalization; refused for a pair on two chromosomes (a cis expected has no value there)."""
    items = inputs.get('expected') or []
    if len(items) != 1:
        raise ValueError('values=oe needs the cis expected table of the same matrix bound to expected (the expected operator)')
    exp = items[0]
    frame, meta = read_table(exp.path)
    facts = {**meta, **(exp.facts or {})}
    if facts.get('contact_type', 'cis') != 'cis':
        raise ValueError('values=oe divides by a cis expected; the bound expected table is ' + str(facts.get('contact_type')))
    if facts.get('source_matrix') not in (None, obj.object_id):
        raise ValueError(f"the bound expected table was computed on {facts.get('source_matrix')}, not on this matrix {obj.object_id}")
    if norm != 'NONE' and facts.get('weight_column') not in (None, norm):
        raise ValueError(f"the bound expected table is balanced with {facts.get('weight_column')!r}, not {norm!r}")
    if first[0] != second[0]:
        raise ValueError(f'values=oe needs both regions on one chromosome (cis expected); got {first[0]} and {second[0]}')
    column = 'count.avg' if norm == 'NONE' else 'balanced.avg'
    view = pd.DataFrame(facts['view_regions'], columns=['chrom', 'start', 'end', 'name'])
    table = frame.loc[frame.region1 == frame.region2].set_index(['region1', 'dist'])[column]
    return view, table, column


def pearson_block(oe, rows, cols):
    """Pearson correlation of rows `rows` of the square matrix `oe` with rows `cols` (index arrays), over the columns where
    both rows are finite (pairwise complete). NaN for a pair with fewer than 3 shared columns or a constant row part.
    Sums over the shared columns, as matrix products: n = shared columns, then the covariance and variances."""
    a, b = oe[rows], oe[cols]
    ma, mb = np.isfinite(a), np.isfinite(b)
    xa, xb = np.where(ma, a, 0.0), np.where(mb, b, 0.0)
    n = ma.astype('float64') @ mb.astype('float64').T
    sa, sb = xa @ mb.T.astype('float64'), ma.astype('float64') @ xb.T
    saa, sbb = (xa * xa) @ mb.T.astype('float64'), ma.astype('float64') @ (xb * xb).T
    sab = xa @ xb.T
    with np.errstate(invalid='ignore', divide='ignore'):
        cov = sab - sa * sb / n
        r = cov / np.sqrt((saa - sa * sa / n) * (sbb - sb * sb / n))
    r[n < 3] = np.nan
    return np.clip(r, -1.0, 1.0)


def held_resolutions(clr):
    """The bin sizes of the file the bound cooler is in (an .mcool's resolutions; a single .cool its own)."""
    path, _, group = clr.uri.partition('::')
    try:
        return [int(cooler.Cooler(f'{path}::{g}').binsize) for g in cooler.fileops.list_coolers(path)]
    except Exception:   # the file cannot be listed: the bound matrix's own bin size
        return [int(clr.binsize)]


def pearson_pixels(clr, norm, first, second, view, table, resolution, max_bins=MAX_PEARSON_BINS):
    """The Pearson map's entries of region x region2 as the stored upper triangle (bin1 <= bin2); only finite entries."""
    inside = view.loc[(view.chrom == first[0]) & (view.start <= first[1]) & (view.end >= first[2])
                      & (view.start <= second[1]) & (view.end >= second[2])]
    if len(inside) != 1:
        raise ValueError(f'values=pearson correlates the rows of the O/E of one view region: both regions must lie inside one '
                         f'region of the bound expected\'s view ({view.name.tolist()}); {first[0]}:{first[1]}-{first[2]} and '
                         f'{second[0]}:{second[1]}-{second[2]} do not (give a whole chromosome view, or one region per arm)')
    window = inside.iloc[0]
    lo, hi = clr.extent(f'{window.chrom}:{window.start}-{window.end}')
    if hi - lo > max_bins:
        size = int(window.end) - int(window.start)
        least = -(-size // max_bins)
        held = sorted(r for r in held_resolutions(clr) if r >= least)
        advice = (f'the smallest bin size this file holds that is allowed is {held[0]} bp' if held else
                  f'this file holds no bin size of {least} bp or more')
        raise ValueError(f"values=pearson correlates the whole view region {window['name']} ({hi - lo} bins at {resolution} bp) "
                         f'in memory, about {pearson_gb(hi - lo):.0f} GB; max_pearson_bins is {max_bins} (the cap of the '
                         f'Juicer recipe too): a bin size of at least {least} bp is needed for this region, and {advice}; '
                         f'or give max_pearson_bins={hi - lo} when the host has that memory')
    balance = False if norm == 'NONE' else norm
    a = np.asarray(clr.matrix(balance=balance)[lo:hi, lo:hi], dtype='float64')
    n = a.shape[0]
    expected = np.full(n, np.nan)
    pairs = table.loc[window['name']]
    expected[pairs.index.to_numpy(dtype=int)[pairs.index.to_numpy(dtype=int) < n]] = pairs.to_numpy(dtype='float64')[pairs.index.to_numpy(dtype=int) < n]
    index = np.arange(n)
    oe = a / expected[np.abs(index[:, None] - index[None, :])]
    b1, b2 = clr.extent(f'{first[0]}:{first[1]}-{first[2]}'), clr.extent(f'{second[0]}:{second[1]}-{second[2]}')
    rows, cols = np.arange(b1[0], b1[1]) - lo, np.arange(b2[0], b2[1]) - lo
    r = pearson_block(oe, rows, cols)
    i, j = np.indices(r.shape)
    keep = np.isfinite(r) & (rows[i] <= cols[j])
    bins = clr.bins()[:]
    start, end, chrom = bins['start'].to_numpy(), bins['end'].to_numpy(), bins['chrom'].astype(str).to_numpy()
    s1, s2 = rows[i[keep]] + lo, cols[j[keep]] + lo
    frame = pd.DataFrame({'chrom1': chrom[s1], 'start1': start[s1], 'end1': end[s1],
                          'chrom2': chrom[s2], 'start2': start[s2], 'end2': end[s2], 'value': r[keep]})
    return frame, int(np.isfinite(oe).any(axis=1).sum()), window


def run(ctx, inputs, params):
    obj = one(inputs, 'matrix')
    clr = cooler.Cooler(obj.uri)
    resolution, norm, kind = int(params['resolution']), str(params['normalization']), params['values']
    if resolution != int(clr.binsize):
        raise ValueError(f"resolution {resolution} is not the bin size of the bound matrix of {obj.facts.get('sample')} "
                         f"({clr.binsize}); bind the matrix of that resolution")
    if kind not in ('observed', 'oe', 'pearson'):
        raise ValueError(f'values must be observed, oe or pearson, not {kind!r}')
    if norm != 'NONE' and norm not in clr.bins().columns:
        raise ValueError(f"the matrix of {obj.facts.get('sample')} has no weight column {norm!r} "
                         f"(it has {[c for c in clr.bins().columns if c not in ('chrom', 'start', 'end')]}, or NONE)")
    sizes = {str(c): int(n) for c, n in clr.chromsizes.items()}
    first = region(params['region'], sizes)
    second = region(params.get('region2') or params['region'], sizes)
    name1, name2 = f'{first[0]}:{first[1]}-{first[2]}', f'{second[0]}:{second[1]}-{second[2]}'
    balance = False if norm == 'NONE' else norm
    if kind == 'pearson':
        view, table, column = expected_of(inputs, obj, norm, first, second)
        frame, n_rows, window = pearson_pixels(clr, norm, first, second, view, table, resolution,
                                               int(params.get('max_pearson_bins') or MAX_PEARSON_BINS))
        if frame.empty:
            raise ValueError(f"the O/E of {window['name']} in the matrix of {obj.facts.get('sample')} gives no finite Pearson "
                             f"correlation for {params['region']} x {params.get('region2') or params['region']} at {resolution} bp")
        path = ctx.staging / FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, sep='\t', index=False, na_rep='NaN', float_format='%.17g')
        facts = {'region': params['region'], 'region2': params.get('region2') or params['region'],
                 'bin_size': resolution, 'normalization': norm, 'values': kind}
        return outputs({'pixels': path}, facts={'pixels': facts},
                       stats={'n_pixels': int(len(frame)), 'expected_column': column, 'correlated_rows': n_rows,
                              'correlation_window': f"{window['chrom']}:{window['start']}-{window['end']}", 'n_nonfinite': 0})
    pixels = clr.matrix(balance=balance, as_pixels=True, join=True).fetch(name1, name2)
    value = pixels['count'].astype('float64') if norm == 'NONE' else pixels['balanced']
    stats = {'n_pixels': int(len(pixels))}
    if kind == 'oe':
        view, table, column = expected_of(inputs, obj, norm, first, second)
        where = view.loc[view.chrom == first[0]]
        bin1 = pixels.start1.to_numpy()
        names = np.full(len(pixels), None, dtype=object)
        for row in where.itertuples():   # a pixel's view region: both bins inside it (else no cis expected: NaN)
            inside = (bin1 >= row.start) & (bin1 < row.end) & (pixels.start2.to_numpy() >= row.start) & (pixels.start2.to_numpy() < row.end)
            names[inside] = row.name
        dist = ((pixels.start2 - pixels.start1) // resolution).abs().to_numpy()
        keys = pd.MultiIndex.from_arrays([names, dist])
        denominator = table.reindex(keys).to_numpy(dtype='float64')
        value = value.to_numpy() / denominator
        stats['expected_column'] = column
        stats['n_pixels_without_expected'] = int(np.isnan(denominator).sum())
    frame = pixels[COLUMNS[:-1]].copy()
    frame['value'] = np.asarray(value, dtype='float64')
    if frame.empty:
        raise ValueError(f"the matrix of {obj.facts.get('sample')} has no contacts in {params['region']} x "
                         f"{params.get('region2') or params['region']} at {resolution} bp")
    path = ctx.staging / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep='\t', index=False, na_rep='NaN', float_format='%.17g')
    stats['n_nonfinite'] = int((~np.isfinite(frame['value'])).sum())
    facts = {'region': params['region'], 'region2': params.get('region2') or params['region'],
             'bin_size': resolution, 'normalization': norm, 'values': kind}
    return outputs({'pixels': path}, facts={'pixels': facts}, stats=stats)
