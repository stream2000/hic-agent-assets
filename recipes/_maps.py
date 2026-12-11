"""Map family helpers (contact_map, contact_map_ratio, contact_correlation_map, and the equal-depth draw of
replicate_scc). Runs inside the registered compute image (cooler 0.9.3, cooltools 0.7.0).

Functions:
- a region's matrix: region, pixel table (observed / oe), pearson_block, pearson_pixels, MAX_PEARSON_BINS
- condition maps: _chrom_total, _dense (RPM or O/E dense matrix), ratio_table (PER = 1e7, CustardPy RPM)
- _merged and rebalancing: a condition's replicates merged raw and rebalanced like them
- downsampling (scope chromosome_cis / genome): cooltools.api.sample.sample, exact=False, numpy legacy seed
Plain functions."""
import shutil
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
from cooltools.api.sample import sample
from scipy import ndimage

from _hic import balance_copy, name_map, pool_balance_scope, weight_attrs

COLUMNS = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2', 'value']
PER = 1e7                 # CustardPy JuicerMatrix("RPM"): the chromosome matrix scaled to 10 million contacts
MAX_PEARSON_BINS = 6000   # measured peak 4.4 GB at 6000 bins (0.12 GB x (bins / 1000)^2)
BALANCE_KEYS = ('mad_max', 'min_nnz', 'min_count', 'ignore_diags', 'cis_only', 'trans_only', 'tol')
CHUNK = 10_000_000


# ------------------------------------------------------------------------------------------------------- regions
def region(text, sizes):
    """(chrom, start, end) of chrom:start-end (bp, 0-based half-open, commas allowed) or a whole chromosome, in the
    map's own spelling (chr21 / 21 matched)."""
    chrom, _, span = str(text).replace(',', '').partition(':')
    chrom = name_map([chrom], list(sizes)).get(chrom, chrom)
    if chrom not in sizes:
        raise ValueError(f'region {text!r}: {chrom} is not a chromosome of the map ({", ".join(list(sizes)[:30])})')
    start, _, end = span.partition('-')
    start, end = (int(start), int(end)) if span else (0, sizes[chrom])
    if not 0 <= start < end <= sizes[chrom]:
        raise ValueError(f'region {text!r}: need 0 <= start < end <= {sizes[chrom]} (the length of {chrom})')
    return chrom, start, end


def sizes_of(clr):
    return {str(c): int(n) for c, n in clr.chromsizes.items()}


def check_weight(clr, norm, label):
    if norm != 'NONE' and norm not in clr.bins().columns:
        raise ValueError(f"the map of {label} has no weight column {norm!r} (it has "
                         f"{[c for c in clr.bins().columns if c not in ('chrom', 'start', 'end')]}, or NONE)")


# --------------------------------------------------------------------------------------- merge, draw, rebalance
def balance_like(path, attrs, max_iters=2000, cis_only=None, rescale_marginals=True, nproc=1):
    """cooler.balance_cooler stored into `weight` with the filter and convergence settings recorded on the source
    weight column (mad_max, min_nnz, min_count, ignore_diags, cis_only, tol), as `cooler balance` would; fitted on an
    uncompressed working copy (_hic.balance_copy, the same weights). A genome-wide fit runs its passes on `nproc`
    processes (the same chunks, reduced in order: the same weights); a cis-only fit on one (balance_copy cuts its chunks
    by nproc, which changes the order its sums are added in)."""
    kw = {k: attrs[k] for k in BALANCE_KEYS if k in attrs and attrs[k] is not None}
    if cis_only is not None:
        kw['cis_only'] = cis_only
        kw.pop('trans_only', None)
    stats = balance_copy(cooler.Cooler(str(path)), 1 if kw.get('cis_only') else int(nproc), 'weight',
                         max_iters=int(max_iters), rescale_marginals=rescale_marginals, **kw)
    converged = np.asarray(stats['converged']).tolist() if isinstance(stats, dict) else None
    return kw, converged


def count_dtype(clr):
    """numpy dtype of the stored pixel counts (int for read counts, float for a map registered as a corrected signal)."""
    with clr.open('r') as h5:
        return np.dtype(h5['pixels/count'].dtype)


def merged_map(members, path, weight='weight', max_iters=2000, balance=True, nproc=1):
    """(uri, how, balance facts) of a condition's map: one member is its own map; two or more have their raw counts
    summed (cooler.merge_coolers, int64 counts) and the sum balanced like the first member. balance=False leaves the
    sum unbalanced for a caller that draws and rebalances it anyway (equal_depth_maps): the facts then carry the
    settings to balance it like the first member (`like`), and the genome-wide fit, the longest step at fine bins
    (about 4 min a map at 25 kb on 70 million pixels), is not made only to be thrown away. Kept, the fit is the
    region's values (a genome-wide ICE weight of a bin depends on every chromosome): it runs on the job's `nproc`."""
    if len(members) == 1:
        return members[0]['path'], 'the sample itself', {}
    first = cooler.Cooler(members[0]['path'])
    for m in members[1:]:
        other = cooler.Cooler(m['path'])
        if other.binsize != first.binsize or list(other.chromnames) != list(first.chromnames):
            raise ValueError(f'{m["label"]} has other bins than {members[0]["label"]}; the replicates of a merged map '
                             'need one bin table')
    # sum in the members' own count type: int64 for read counts, float64 when any member stores fractional counts
    kind = 'float64' if any(count_dtype(cooler.Cooler(m['path'])).kind == 'f' for m in members) else 'int64'
    cooler.merge_coolers(str(path), [m['path'] for m in members], 1_000_000, columns=['count'],
                         dtypes={'count': kind})
    attrs = weight_attrs(first, weight)
    cis_only, scope_note = pool_balance_scope(members, weight)
    if not balance:
        return str(path), f'merged from {len(members)} replicates', {
            'like': attrs, **({'balance_scope_note': scope_note} if scope_note else {})}
    kw, converged = balance_like(path, attrs, max_iters, cis_only=cis_only, nproc=nproc)
    return str(path), f'merged from {len(members)} replicates, rebalanced like them', {
        'balance_params': kw, 'converged': converged, 'max_iters': int(max_iters),
        **({'balance_scope_note': scope_note} if scope_note else {})}


def cis_contacts(clr, chroms):
    """{chrom: raw cis contacts} (upper-triangle pixels of the chromosome block, main diagonal included)."""
    cast = float if count_dtype(clr).kind == 'f' else int
    return {c: cast(clr.matrix(balance=False, as_pixels=True, join=False).fetch(c)['count'].sum()) for c in chroms}


def _reject_fractional(clr):
    if count_dtype(clr).kind == 'f':
        raise ValueError(f'{clr.store}: the map stores fractional counts (a corrected signal, not read pairs); binomial '
                         'thinning to equal depth needs integer read counts. Run without equal_depth, or register the '
                         'raw-count map.')


def draw_cis(clr, chroms, targets, seed, path, tmp):
    """The map drawn per chromosome (cis block only) to targets[chrom] contacts in expectation (cooltools sample,
    exact=False: binomial thinning with frac = target / source, capped at 1), one numpy legacy random stream seeded
    once, chromosomes in the map's order; trans and the chromosomes not drawn are empty. Returns {chrom: counts}."""
    _reject_fractional(clr)
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    state = np.random.get_state()
    np.random.seed(int(seed))
    counts, sampled = {}, []
    try:
        for index, chrom in enumerate(clr.chromnames):
            if chrom not in targets:
                continue
            lo, hi = clr.extent(chrom)
            pixels = clr.matrix(balance=False, as_pixels=True, join=False).fetch(chrom).copy()
            source = int(pixels['count'].sum())
            target = int(targets[chrom])
            block, draw = tmp / f'block-{index}.cool', tmp / f'draw-{index}.cool'
            pixels[['bin1_id', 'bin2_id']] -= lo
            cooler.create_cooler(str(block), bins.iloc[lo:hi].reset_index(drop=True), pixels, ordered=True)
            sample(cooler.Cooler(str(block)), str(draw), frac=min(target / source, 1) if source else 0, exact=False,
                   chunksize=CHUNK, nproc=1)
            counts[chrom] = dict(source=source, target=target, realized=int(cooler.Cooler(str(draw)).info['sum']))
            print(f'Drew {chrom}: {source:,} cis contacts to {counts[chrom]["realized"]:,} (target {target:,}).', flush=True)
            sampled.append((draw, lo))

        def chunks():
            for draw, offset in sampled:
                part = cooler.Cooler(str(draw))
                for lo in range(0, part.info['nnz'], CHUNK):
                    pixels = part.pixels()[lo:lo + CHUNK]
                    pixels[['bin1_id', 'bin2_id']] += offset
                    yield pixels
        cooler.create_cooler(str(path), bins, chunks(), ordered=True)
    finally:
        np.random.set_state(state)
        for p in tmp.glob('block-*.cool'):
            p.unlink()
        for p in tmp.glob('draw-*.cool'):
            p.unlink()
    return counts


def draw_genome(clr, target, seed, path):
    """The whole map drawn to `target` contacts in expectation (cooltools sample, exact=False, frac = target / source
    capped at 1, numpy legacy seed). Returns {source, target, realized}."""
    _reject_fractional(clr)
    state = np.random.get_state()
    np.random.seed(int(seed))
    try:
        source = int(clr.info['sum'])
        sample(clr, str(path), frac=min(target / source, 1) if source else 0, exact=False, chunksize=CHUNK, nproc=1)
    finally:
        np.random.set_state(state)
    return dict(source=source, target=int(target), realized=int(cooler.Cooler(str(path)).info['sum']))


def draw_balanced(task):
    """(uri, target, seed, path, attrs): the map drawn whole to `target` (draw_genome) and rebalanced genome-wide like
    its source (balance_like, cis_only false, max_iters 2000): (counts, balance settings, converged). One map, so a
    process pool can draw several side by side."""
    uri, target, seed, path, attrs = task
    counts = draw_genome(cooler.Cooler(uri), target, seed, path)
    kw, converged = balance_like(path, attrs, 2000, cis_only=False)
    return counts, kw, converged


def equal_depth_maps(maps, chroms, seed, tmp, weight='weight'):
    """maps: [{label, uri, ...}]. Every map drawn per chromosome to the lowest cis contacts among the maps on `chroms`,
    then rebalanced cis (max_iters 2000) like the map it came from. Returns (new maps, draw rows)."""
    cis = {m['label']: cis_contacts(cooler.Cooler(m['uri']), chroms) for m in maps}
    target = {c: min(cis[m['label']][c] for m in maps) for c in chroms}
    out, rows = [], []
    for k, m in enumerate(maps):
        clr = cooler.Cooler(m['uri'])
        path = Path(tmp) / f'depth-{k}.cool'
        counts = draw_cis(clr, chroms, target, seed, path, Path(tmp) / f'depth-{k}')
        like = m['balance'].pop('like', None)       # a merged map left unbalanced: its first member's settings
        kw, converged = balance_like(path, weight_attrs(clr, weight) if like is None else like, 2000, cis_only=True)
        if like is not None:
            m['balance'].update(balance_params=kw, converged=converged, max_iters=2000)
        out.append(dict(m, uri=str(path), how=m['how'] + '; drawn per chromosome to the lowest cis contacts among the '
                        'maps, rebalanced cis', weight='weight' if m['weight'] != 'NONE' else 'NONE'))
        rows += [dict(map=m['label'], chrom=c, depth_seed=int(seed), **v) for c, v in counts.items()]
    return out, rows


# ----------------------------------------------------------------------------------------- expected, pixels
def map_expected(clr, chroms, norm, nproc=1):
    """cooltools expected_cis of the map on whole chromosomes, smooth off; balanced values masked below the ignore_diags
    the balancing recorded, raw counts unmasked."""
    weight = None if norm == 'NONE' else norm
    ignore = 0 if weight is None else int(weight_attrs(clr, weight).get('ignore_diags', 2) or 0)
    view = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(clr.chromsizes[c]) for c in chroms], 'name': chroms})
    exp = cooltools.expected_cis(clr, view_df=view, clr_weight_name=weight, ignore_diags=ignore, smooth=False,
                                 aggregate_smoothed=False, nproc=nproc)
    column = 'count.avg' if weight is None else 'balanced.avg'
    table = exp.loc[exp.region1 == exp.region2].set_index(['region1', 'dist'])[column]
    return table, column, ignore


def region_pixels(clr, norm, values, first, second, table=None):
    """The region pair's stored upper-triangle pixels (cooler matrix fetch, as_pixels, join): raw count (NONE),
    balanced value, or that over the map's own cis expected (values oe; both regions on one chromosome)."""
    balance = False if norm == 'NONE' else norm
    name1, name2 = f'{first[0]}:{first[1]}-{first[2]}', f'{second[0]}:{second[1]}-{second[2]}'
    pixels = clr.matrix(balance=balance, as_pixels=True, join=True).fetch(name1, name2)
    value = pixels['count'].astype('float64').to_numpy() if norm == 'NONE' else pixels['balanced'].to_numpy()
    if values == 'oe':
        if first[0] != second[0]:
            raise ValueError(f'values=oe needs both regions on one chromosome (cis expected); got {first[0]} and {second[0]}')
        dist = ((pixels.start2 - pixels.start1) // clr.binsize).abs().to_numpy()
        keys = pd.MultiIndex.from_arrays([np.full(len(pixels), first[0], dtype=object), dist])
        value = value / table.reindex(keys).to_numpy(dtype='float64')
    frame = pixels[COLUMNS[:-1]].copy()
    frame['value'] = np.asarray(value, dtype='float64')
    return frame


def chrom_total(clr, chrom, balance):
    """The chromosome matrix sum as CustardPy's np.nansum of the dense matrix takes it (an off-diagonal pixel twice)."""
    pixels = clr.matrix(balance=balance, as_pixels=True, join=False)
    lo, hi = clr.extent(chrom)
    column = 'balanced' if balance else 'count'
    total = 0.0
    for i in range(lo, hi, 2000):
        part = pixels[i:min(i + 2000, hi), lo:hi]
        v = part[column].to_numpy(dtype=float)
        diagonal = (part['bin1_id'] == part['bin2_id']).to_numpy()
        total += 2 * np.nansum(v) - np.nansum(v[diagonal])
    return total


def dense(clr, norm, first, second, table=None):
    """Dense region matrix (0 where no contact, NaN at a masked bin): observed scaled to contacts per 10 million on the
    first region's chromosome (table None), or O/E over the map's own cis expected."""
    balance = False if norm == 'NONE' else norm
    mat = np.asarray(clr.matrix(balance=balance).fetch(first, second), dtype='float64')
    if table is None:
        return mat * (PER / chrom_total(clr, first[0], balance))
    lo1, hi1 = clr.extent(first)
    lo2, hi2 = clr.extent(second)
    dist = np.abs(np.arange(lo1, hi1)[:, None] - np.arange(lo2, hi2))
    means = table.loc[first[0]].reindex(np.arange(dist.max() + 1)).to_numpy(dtype='float64')
    denominator = means[dist]
    return np.divide(mat, denominator, out=np.full_like(mat, np.nan), where=np.isfinite(denominator) & (denominator > 0))


def ratio_table(a, b, first, second, binsize, sizes, pseudocount, median_filter=1):
    """log2((a + p) / (b + p)) of two dense region matrices, as the stored upper triangle (i <= j within one region),
    NaN where either map is NaN; median_filter > 1 smooths it (CustardPy drawSquareRatioPair uses 3)."""
    ratio = np.log2((a + pseudocount) / (b + pseudocount))
    if int(median_filter) > 1:
        bad = ~np.isfinite(ratio)
        ratio = ndimage.median_filter(np.where(bad, 0.0, ratio), int(median_filter))
        ratio[bad] = np.nan
    i, j = np.indices(ratio.shape)
    s1 = first[1] // binsize * binsize + i * binsize
    s2 = second[1] // binsize * binsize + j * binsize
    keep = (s1 <= s2) if first[0] == second[0] else np.ones_like(ratio, dtype=bool)
    keep &= np.isfinite(a) | np.isfinite(b)
    return pd.DataFrame({'chrom1': first[0], 'start1': s1[keep], 'end1': np.minimum(s1[keep] + binsize, sizes[first[0]]),
                         'chrom2': second[0], 'start2': s2[keep], 'end2': np.minimum(s2[keep] + binsize, sizes[second[0]]),
                         'value': ratio[keep], 'value_a': a[keep], 'value_b': b[keep]})


# ----------------------------------------------------------------------------------------------------- pearson
def pearson_block(oe, rows, cols):
    """Pearson correlation of rows `rows` of `oe` with rows `cols` over the columns where both are finite (pairwise
    complete); NaN with fewer than 3 shared columns or a constant row part."""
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


def pearson_pixels(clr, norm, first, second, table, max_bins=MAX_PEARSON_BINS):
    """The correlation map's entries of region x region2 (stored upper triangle, finite only): O/E of the whole
    chromosome (its own cis expected), Pearson correlation between its rows (Lieberman-Aiden et al. 2009 Fig. 3)."""
    if first[0] != second[0]:
        raise ValueError('a correlation map correlates the rows of one chromosome; region and region2 are on '
                         f'{first[0]} and {second[0]}')
    lo, hi = clr.extent(first[0])
    if hi - lo > max_bins:
        least = -(-int(clr.chromsizes[first[0]]) // max_bins)
        raise ValueError(f'the correlation map holds the whole chromosome {first[0]} ({hi - lo} bins at {clr.binsize} bp) '
                         f'in memory, about {0.12 * ((hi - lo) / 1000) ** 2:.0f} GB; max_pearson_bins is {max_bins}: give a '
                         f'resolution of at least {least} bp, or max_pearson_bins={hi - lo} when the host has that memory')
    balance = False if norm == 'NONE' else norm
    a = np.asarray(clr.matrix(balance=balance)[lo:hi, lo:hi], dtype='float64')
    n = a.shape[0]
    expected = np.full(n, np.nan)
    pairs = table.loc[first[0]]
    d = pairs.index.to_numpy(dtype=int)
    expected[d[d < n]] = pairs.to_numpy(dtype='float64')[d < n]
    index = np.arange(n)
    oe = a / expected[np.abs(index[:, None] - index[None, :])]
    b1, b2 = clr.extent(first), clr.extent(second)
    rows, cols = np.arange(b1[0], b1[1]) - lo, np.arange(b2[0], b2[1]) - lo
    r = pearson_block(oe, rows, cols)
    i, j = np.indices(r.shape)
    keep = np.isfinite(r) & (rows[i] <= cols[j])
    bins = clr.bins()[:]
    start, end, chrom = bins['start'].to_numpy(), bins['end'].to_numpy(), bins['chrom'].astype(str).to_numpy()
    s1, s2 = rows[i[keep]] + lo, cols[j[keep]] + lo
    frame = pd.DataFrame({'chrom1': chrom[s1], 'start1': start[s1], 'end1': end[s1],
                          'chrom2': chrom[s2], 'start2': start[s2], 'end2': end[s2], 'value': r[keep]})
    return frame, int(np.isfinite(oe).any(axis=1).sum())


# ------------------------------------------------------------------------------------------------ the maps of a job
LIBRARY_UNITS = 'library (units=samples)'      # the unit_basis hicrun gives a map of a call with units='samples'


def condition_maps(job, out, p, libraries=False):
    """[{label, condition, members, uri, how, weight, balance}] one map per condition (registry order): its replicates
    merged and rebalanced (two or more) or the sample itself; with equal_depth every map drawn per chromosome to the
    lowest cis contacts among them on the region's chromosomes and rebalanced cis. `libraries`: a caller that draws
    maps side by side (contact_map, contact_correlation_map) gives each library its own map when the call said
    units='samples' (every library its own unit), so replicates are drawn beside each other. Returns (maps, draw
    rows, chroms, sizes, first, second)."""
    members = job['inputs']['maps']
    if not p.get('region'):
        raise ValueError('give region= (chrom:start-end in bp, or a whole chromosome)')
    if not members:
        raise ValueError('give samples= (the maps of the conditions to draw)')
    by_condition = {}
    apart = libraries and all(m.get('unit_basis') == LIBRARY_UNITS for m in members)
    for m in members:
        by_condition.setdefault(m['label'] if apart else (m['group'] or m['label']), []).append(m)
    first_clr = cooler.Cooler(members[0]['path'])
    if p['resolution'] is not None and int(first_clr.binsize) != int(p['resolution']):
        raise ValueError(f'{members[0]["path"]} has {first_clr.binsize} bp bins but resolution={p["resolution"]}; '
                         f'give resolution={first_clr.binsize}')
    sizes = sizes_of(first_clr)
    first = region(p['region'], sizes)
    second = region(p.get('region2') or p['region'], sizes)
    chroms = sorted({first[0], second[0]}, key=list(sizes).index)
    tmp = Path(job.get('tmp', out))
    redraw = bool(p.get('equal_depth')) and len(by_condition) > 1     # every map is drawn and rebalanced below
    maps = []
    for k, (condition, group) in enumerate(by_condition.items()):
        uri, how, balance = merged_map(group, tmp / f'merged-{k}.cool', p['normalization'] if p['normalization'] != 'NONE'
                                       else 'weight', balance=not redraw, nproc=int(job.get('nproc', 1)))
        weight = p['normalization']
        if len(group) > 1 and weight not in ('NONE', 'weight'):
            how += f'; read with the ICE weight (the stored vector {weight} does not survive merging)'
            weight = 'weight'
        if balance.get('balance_scope_note'):
            how += '; ' + balance['balance_scope_note']
        label = group[0]['label'] if len(group) == 1 else f'merged_{condition}'
        condition = group[0]['group'] or condition          # a library's own map keeps its condition
        maps.append(dict(label=label, condition=condition, members=', '.join(m['label'] for m in group),
                         n_replicates=len(group), uri=uri, how=how, weight=weight, balance=balance))
    for m in maps:
        if 'like' not in m['balance']:
            check_weight(cooler.Cooler(m['uri']), m['weight'], m['label'])
    draws = []
    if redraw:
        maps, draws = equal_depth_maps(maps, chroms, int(p['depth_seed']), tmp, 'weight')
    for m in maps:
        m['cis_contacts'] = sum(cis_contacts(cooler.Cooler(m['uri']), chroms).values())   # float for fractional maps
    return maps, draws, chroms, sizes, first, second


def clean(tmp):
    for p in Path(tmp).glob('merged-*.cool'):
        p.unlink()
    for p in Path(tmp).glob('depth-*'):
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()


def maps_table(maps, extra=None):
    rows = [dict(map=m['label'], condition=m['condition'], n_replicates=m['n_replicates'], members=m['members'],
                 how=m['how'], weight=m['weight'], cis_contacts_region_chroms=m['cis_contacts'],
                 **({'balance': str(m['balance'])} if m['balance'] else {}), **((extra or {}).get(m['label'], {})))
            for m in maps]
    return pd.DataFrame(rows)
