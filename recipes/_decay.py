"""Decay family helpers (decay_curve, decay_slope, decay_ratio). Runs inside the registered compute image (cooltools 0.7.0).

Functions:
- slopes over ranges, log-binned P(s) and band fractions: range_slopes, logbin_probability, band_fractions
- the balanced curve, its derivative and its peaks: balanced_curve, derivative_peak
- derivative maxima (maxima_table and the reliability rule), the vertex, and a local maximum of P(s) itself (binned_ps,
  local_noise, ps_maxima, ps_peak)."""
import numpy as np
import pandas as pd
import cooltools
from cooltools.api.expected import combine_binned_expected, logbin_expected
from cooltools.lib.numutils import robust_gauss_filter
from scipy.signal import peak_prominences

from _hic import weight_ignore_diags  # noqa: F401  (re-exported for the decay recipes)

RELIABILITY_FACTOR = 3.0
MIN_POINTS = 3                      # a strict interior maximum needs a point on each side
RATIO = 1.12                        # P(s)-peak bin ratio (Gibcus et al. 2018, as registered in the core set)
MIN_NVALID = 200                    # cooltools 0.7.0 logbin_expected min_nvalid default
NOISE_WINDOW = 15
CORE = 5
FLANK_MIN = 4
STEP_SHARE = 0.01
NO_PEAK = 'no reliable P(s) peak at this depth'
MAXIMA_COLUMNS = ['peak_bp', 'peak_slope', 'observed_bp', 'prominence', 'noise', 'prominence_over_noise', 'reliable',
                  'reliable_rank', 'selected']
RELIABILITY_COLUMNS = ['prominence', 'noise', 'prominence_over_noise', 'reliable']
PS_COLUMNS = ['dist_bin_id', 'distance_bp', 'low_bp', 'high_bp', 'n_valid', 'ps', 'step_share']
PEAK_COLUMNS = ['peak_bp', 'peak_ps', 'search_low_bp', 'search_high_bp', 'n_points', 'not_evaluable', 'n', 'min_n']


# ----------------------------------------------------------------------------------------------------------- views
def tail_start(sizes):
    """Half the N50 of the chromosome lengths `sizes` (bp): the distance past which the pooled P(s) reads the
    chromosome-length tail. Past half a chromosome's length L, every pair at distance s joins a locus within L - s of
    one end to a locus within L - s of the other, so a curve read past it reads contacts between chromosome ends."""
    lengths = np.sort(np.asarray(sizes, float))[::-1]
    return float(lengths[np.searchsorted(np.cumsum(lengths), lengths.sum() / 2)]) / 2


def chrom_view(clr, chroms):
    """One cooltools view region per chromosome (whole chromosomes)."""
    sizes = clr.chromsizes
    return pd.DataFrame({'chrom': list(chroms), 'start': 0, 'end': [int(sizes[c]) for c in chroms], 'name': list(chroms)})


def short_of(n, minimum, unit, needed_for):
    n = int(n)
    if n >= minimum:
        return None
    given = f'{n} given' if n else 'none given'
    return dict(n=n, min_n=int(minimum), not_evaluable=f'{minimum} {unit} needed for {needed_for}, {given}')


# ------------------------------------------------------------------------------------------- reliability of maxima
def empty_maxima():
    return pd.DataFrame({'peak_bp': pd.Series(dtype=float), 'peak_slope': pd.Series(dtype=float),
                         'observed_bp': pd.Series(dtype=float), 'prominence': pd.Series(dtype=float),
                         'noise': pd.Series(dtype=float), 'prominence_over_noise': pd.Series(dtype=float),
                         'reliable': pd.Series(dtype=bool), 'reliable_rank': pd.Series(dtype='Int64'),
                         'selected': pd.Series(dtype=bool)})[MAXIMA_COLUMNS]


def interior_maxima(y):
    return np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])) + 1 if len(y) > 2 else np.array([], dtype=int)


def noise_of(y, order=1):
    steps = np.diff(np.asarray(y, dtype=float), n=order)
    return float(np.median(np.abs(steps - np.median(steps)))) if len(steps) else 0.0


def maxima_table(distance_bp, slope, place, factor=RELIABILITY_FACTOR, select='highest', noise_at=None,
                 rank_by='height', veto=None):
    """Every strict interior local maximum of `slope` with its prominence (scipy.signal.peak_prominences), the noise and
    `reliable` (prominence >= factor x noise and not vetoed). select: 'highest', 'reliable', 'reliable_only' or 'none'
    (core set derivative_maxima.maxima_table, unchanged)."""
    y = np.asarray(slope, dtype=float)
    x = np.asarray(distance_bp, dtype=float)
    maxima = interior_maxima(y)
    if not len(maxima):
        return empty_maxima()
    whole = noise_of(y)
    prominence = peak_prominences(y, maxima)[0]
    rows = []
    for k, height in zip(maxima, prominence):
        noise = noise_at(y, int(k)) if noise_at else whole
        bp, top = place(int(k))
        rows.append(dict(peak_bp=bp, peak_slope=top, observed_bp=float(x[k]), prominence=float(height), noise=noise,
                         prominence_over_noise=float(height / noise) if noise > 0 else np.nan,
                         reliable=bool(height >= factor * noise) and not (veto is not None and veto[k]),
                         selected=False, height=float(y[k])))
    frame = pd.DataFrame(rows).sort_values('observed_bp', kind='stable').reset_index(drop=True)
    frame['reliable_rank'] = pd.array(frame.reliable.cumsum().where(frame.reliable), dtype='Int64')
    pool = frame.loc[frame.reliable] if select in ('reliable', 'reliable_only') and frame.reliable.any() else frame
    if select != 'none' and (select != 'reliable_only' or frame.reliable.any()):
        frame.loc[pool['prominence' if rank_by == 'prominence' else 'height'].idxmax(), 'selected'] = True
    return frame[MAXIMA_COLUMNS]


def reliability_of_selected(maxima):
    chosen = maxima.loc[maxima.selected]
    if chosen.empty:
        return dict(prominence=np.nan, noise=np.nan, prominence_over_noise=np.nan, reliable=False)
    row = chosen.iloc[0]
    return {name: row[name] for name in RELIABILITY_COLUMNS}


def vertex(inside, top):
    """The maximum between log bins: a parabola through bin `top` and its two neighbours in log10 distance
    (core set loop_size_from_decay.vertex)."""
    x = np.log10(inside.mid.to_numpy()[top - 1:top + 2])
    y = inside.slope.to_numpy()[top - 1:top + 2]
    a, b, c = np.polyfit(x, y, 2)
    at = -b / (2 * a) if a < 0 else x[1]
    at = min(max(at, x[0]), x[2])
    return float(10 ** at), float(np.polyval([a, b, c], at))


# ---------------------------------------------------------------------------------------------- balanced P(s) curve
def balanced_curve(clr, view, weight, ignore_diags, bins_per_decade, sigma, nproc=1):
    """(expected table, combined curve, derivative): cooltools expected_cis on the balanced map, logbin_expected (fixed
    layout) and combine_binned_expected (chromosomes combined weighted by n_valid; derivative of smoothed log P on log s,
    robust_gauss_filter sigma, 0 = no smoothing). Distances in bp (dist.avg x bin size). weight None (a map without
    balancing weights): the curve is P(s) of the stored pixel values over possible pairs (count.avg; core set after the
    tag, 200f8c25)."""
    summary, average = ('balanced.sum', 'balanced.avg') if weight is not None else ('count.sum', 'count.avg')
    expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name=weight, ignore_diags=ignore_diags, nproc=nproc)
    try:
        binned, _, _ = logbin_expected(expected, summary_name=summary, bins_per_order_magnitude=bins_per_decade)
    except ValueError as error:
        if str(error) != 'No objects to concatenate':
            raise
        binned = pd.DataFrame()
    curve = pd.DataFrame(columns=['dist_bin_id', 'distance_bp', 'low_bp', 'high_bp', 'n_valid', 'balanced_ps'], dtype=float)
    derivative = pd.DataFrame(columns=['dist_bin_id', 'distance_bp', 'n_valid', 'slope'], dtype=float)
    if not binned.empty:
        smoother = (lambda values: robust_gauss_filter(values, sigma)) if sigma else np.copy
        combined, slope = combine_binned_expected(binned, Pc_name=average, der_smooth_function_combined=smoother)
        curve = combined.rename(columns={average: 'balanced_ps'})
        derivative = slope.copy()
        for frame in (curve, derivative):
            frame['distance_bp'] = frame.pop('dist.avg') * clr.binsize
        curve['low_bp'] = curve.pop('dist_bin_start') * clr.binsize
        curve['high_bp'] = curve.pop('dist_bin_end') * clr.binsize
        curve = curve[['dist_bin_id', 'distance_bp', 'low_bp', 'high_bp', 'n_valid', 'balanced_ps']]
        derivative = derivative[['dist_bin_id', 'distance_bp', 'slope', 'n_valid']]
    return expected, curve, derivative


def local_maxima(derivative, lo, hi, factor=RELIABILITY_FACTOR, select='reliable'):
    inside = derivative.loc[derivative.distance_bp.between(lo, hi)].reset_index(drop=True)

    def place(k):
        top = inside.iloc[k - 1:k + 2].assign(mid=lambda f: f.distance_bp)
        return vertex(top.reset_index(drop=True), 1)
    return maxima_table(inside.distance_bp.to_numpy(), inside.slope.to_numpy(), place, factor, select=select)


def derivative_peak(derivative, lo, hi, factor, selection, mode):
    """(peak row, maxima) of the derivative reading: the selected local maximum (peak_selection reliable or highest) or,
    with peak_mode global, the highest finite bin (endpoints and ties included)."""
    inside = derivative.loc[derivative.distance_bp.between(lo, hi)]
    y = inside.slope.to_numpy()
    is_global = mode == 'global'
    maxima = local_maxima(derivative, lo, hi, factor, 'highest' if is_global else selection)
    bp = height = np.nan
    reason = ''
    if is_global:
        if inside.empty:
            reason = short_of(0, MIN_POINTS, 'log bins', 'a peak of the P(s) derivative')['not_evaluable']
        else:
            top = int(y.argmax())
            if 0 < top < len(y) - 1 and y[top - 1] < y[top] > y[top + 1] and maxima.selected.any():
                chosen = maxima.loc[maxima.selected].iloc[0]
                bp, height = chosen.peak_bp, chosen.peak_slope
            else:
                bp, height = float(inside.distance_bp.iloc[top]), float(y[top])
                maxima['selected'] = False
    else:
        short = short_of(len(y), MIN_POINTS, 'log bins', 'a peak of the P(s) derivative')
        if short:
            reason = short['not_evaluable']
        elif maxima.empty:
            reason = 'no interior local maximum with two neighbours in the search range'
        else:
            chosen = maxima.loc[maxima.selected].iloc[0]
            bp, height = chosen.peak_bp, chosen.peak_slope
    beside = reliability_of_selected(maxima)
    status = 'no_peak' if not np.isfinite(bp) else ('reliable' if beside['reliable'] else 'not_reliable')
    selected_by = ('the highest finite bin (peak_mode global)' if is_global else
                   'the highest local maximum (peak_selection highest)' if selection == 'highest' else
                   'the highest reliable local maximum' if beside['reliable'] else
                   'the highest local maximum: none is reliable' if len(maxima) else '')
    row = dict(peak_bp=bp, peak_slope=height, search_low_bp=lo, search_high_bp=hi, n_points=len(y), not_evaluable=reason,
               n=len(y), min_n=1 if is_global else MIN_POINTS, **beside, selected_reliability=status, selected_by=selected_by)
    return row, maxima


# ------------------------------------------------------------------------------------ P(s) itself (second diagonal)
def edges(first, last, ratio):
    if ratio <= 1:
        raise ValueError('ps_bin_ratio must be above 1')
    out, k = [], 0
    while True:
        e = int(np.floor(first * ratio ** k))
        if not out or e > out[-1]:
            out.append(e)
        if e > last:
            return np.asarray(out)
        k += 1


def step_share(by_region, start_diag, end_diag):
    begin, end = by_region.loc[start_diag], by_region.loc[end_diag]
    total = float(begin.sum())
    return float(begin[(begin > 0) & (end == 0)].sum() / total) if total else 0.0


def binned_ps(expected, binsize, ignore_diags, ratio=RATIO, counts='balanced', min_nvalid=MIN_NVALID):
    """P(s) in geometric distance bins of ratio `ratio` pooled over the view regions: sum of balanced (or raw) contacts
    over the sum of valid (or possible) pairs of every diagonal in the bin (core set ps_peak.binned_ps)."""
    column = 'balanced.sum' if counts == 'balanced' else 'count.sum'
    table = expected.loc[expected.region1.eq(expected.region2) & expected.dist.ge(max(int(ignore_diags), 1))
                         & expected[column].notna() & expected.n_valid.gt(0)]
    if table.empty:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in PS_COLUMNS})
    per_diag = table.groupby('dist').agg(total=(column, 'sum'), n_valid=('n_valid', 'sum')).reset_index()
    bounds = edges(int(per_diag.dist.min()), int(per_diag.dist.max()), ratio)
    per_diag['bin'] = np.searchsorted(bounds, per_diag.dist.to_numpy(), side='right') - 1
    by_region = table.groupby(['dist', 'region1']).n_valid.sum().unstack(fill_value=0)
    first = per_diag.groupby('bin').dist.min()
    last = per_diag.groupby('bin').dist.max()
    ids = list(first.index)
    rows = []
    for at, k in enumerate(ids):
        part = per_diag.loc[per_diag.bin.eq(k)]
        n = float(part.n_valid.sum())
        if n < min_nvalid:
            continue
        before, after = ids[max(at - 1, 0)], ids[min(at + 1, len(ids) - 1)]
        rows.append(dict(dist_bin_id=int(k), distance_bp=float((part.dist * part.n_valid).sum() / n * binsize),
                         low_bp=float(part.dist.min() * binsize), high_bp=float((part.dist.max() + 1) * binsize), n_valid=n,
                         ps=float(part.total.sum() / n), step_share=step_share(by_region, first[before], last[after])))
    return pd.DataFrame(rows, columns=PS_COLUMNS)


def local_noise(y, k, window=NOISE_WINDOW):
    y = np.asarray(y, dtype=float)
    steps = [np.diff(part, n=3) for part in (y[max(0, k - window):max(0, k - CORE + 1)], y[k + CORE:k + window + 1])
             if len(part) > 3]
    steps = np.concatenate(steps) if steps else np.array([])
    if len(steps) < FLANK_MIN:
        steps = np.diff(y, n=3)
    return float(np.median(np.abs(steps - np.median(steps))) / (0.6745 * np.sqrt(20))) if len(steps) else 0.0


def ps_maxima(curve, lo, hi, factor=RELIABILITY_FACTOR, window=NOISE_WINDOW, step=STEP_SHARE, select_peak=True):
    """(maxima in [lo, hi], number of curve points in [lo, hi]). Each maximum is found, and its prominence and local
    noise are measured, on the whole curve given (the distance_range), so they are properties of the maximum, not of the
    search range: [lo, hi] only chooses which maxima are listed and selected. (The curve is not cut to [lo, hi]
    first: then the noise flanks, the prominence bases and the strict-interior test would stop at the range ends and
    the same maximum could pass or fail with the range.)"""
    full = curve.loc[curve.ps.gt(0) & np.isfinite(curve.ps)].sort_values('distance_bp').reset_index(drop=True)
    n = int(full.distance_bp.between(lo, hi).sum()) if len(full) else 0
    shape = pd.DataFrame({'mid': full.distance_bp, 'slope': np.log10(full.ps)})
    share = full.step_share.fillna(0).to_numpy() if 'step_share' in full else np.zeros(len(full))
    table = maxima_table(full.distance_bp.to_numpy(), shape.slope.to_numpy(), lambda k: vertex(shape, k), factor,
                         select='none', noise_at=lambda y, k: local_noise(y, k, window), rank_by='prominence',
                         veto=share >= step)
    table = table.loc[table.observed_bp.between(lo, hi)].reset_index(drop=True)
    table['reliable_rank'] = pd.array(table.reliable.cumsum().where(table.reliable), dtype='Int64')
    if select_peak and table.reliable.any():
        table.loc[table.loc[table.reliable, 'prominence'].idxmax(), 'selected'] = True
    table['peak_slope'] = 10 ** table.peak_slope
    table = table.rename(columns={'peak_slope': 'peak_ps'})
    table['step_share'] = [float(share[int(np.flatnonzero(full.distance_bp.to_numpy() == d)[0])]) for d in table.observed_bp]
    return table, n


def ps_peak(curve, lo, hi, factor=RELIABILITY_FACTOR, window=NOISE_WINDOW, step=STEP_SHARE):
    maxima, n = ps_maxima(curve, lo, hi, factor, window, step)
    row = dict(peak_bp=np.nan, peak_ps=np.nan, search_low_bp=lo, search_high_bp=hi, n_points=n, not_evaluable='', n=n,
               min_n=MIN_POINTS)
    short = short_of(n, MIN_POINTS, 'log bins', 'a local peak of P(s)')
    if short:
        return {**row, **short}, maxima
    chosen = maxima.loc[maxima.selected]
    if chosen.empty:
        why = (f'{NO_PEAK} (no interior local maximum of P(s) in the search range)' if maxima.empty else
               f'{NO_PEAK} ({len(maxima)} local maxim' + ('um' if len(maxima) == 1 else 'a')
               + f' of P(s) found, none with prominence at least {factor:g} times its local noise'
               + (f', {int(maxima.step_share.ge(step).sum())} of them on a chromosome step of the pool'
                  if maxima.step_share.ge(step).any() else '') + ')')
        return {**row, 'not_evaluable': why}, maxima
    row.update(peak_bp=float(chosen.peak_bp.iloc[0]), peak_ps=float(chosen.peak_ps.iloc[0]))
    return row, maxima


# ------------------------------------------------------------------------------- slopes, log-bin P(s), band shares
def band_ratio(balanced_expected, binsize, near, far, ignore_diags=0):
    """Far/near contact ratio per chromosome and for the chromosomes combined: P(band) = balanced contacts over valid
    pixels of the diagonals whose distance d x binsize lies in [low, high) (diagonals below ignore_diags left out), and
    far_near_ratio = P(far) / P(near). A distal-to-local ratio as HOMER's DLR (Heinz et al. 2018), here on balanced
    P(s) per valid pixel with two separated bands."""
    table = balanced_expected.loc[balanced_expected.region1.eq(balanced_expected.region2)
                                  & balanced_expected.dist.ge(ignore_diags)]
    s = table.dist.to_numpy() * binsize
    groups = [('combined', np.ones(len(table), bool))] + [(r, (table.region1 == r).to_numpy())
                                                          for r in table.region1.unique()]
    rows = []
    for region, mine in groups:
        row = {'region': region, 'near_low_bp': float(near[0]), 'near_high_bp': float(near[1]),
               'far_low_bp': float(far[0]), 'far_high_bp': float(far[1])}
        for name, (lo, hi) in (('near', near), ('far', far)):
            band = mine & (s >= lo) & (s < hi)
            pixels = float(table['n_valid'].to_numpy()[band].sum())
            contacts = float(np.nansum(table['balanced.sum'].to_numpy()[band]))
            row[f'p_{name}'] = contacts / pixels if pixels else np.nan
            row[f'n_{name}_diagonals'] = int(band.sum())
        row['far_near_ratio'] = row['p_far'] / row['p_near'] if row['p_near'] else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def range_slopes(balanced_expected, binsize, ranges, bins_per_decade=10, ignore_diags=0, trans=np.nan):
    """Least-squares slope of log10 P on log10 s over the cooltools log bins whose weighted mean distance lies in
    [lo, hi] (>= 3 bins), for the n_valid-weighted combined curve (region 'combined') and each chromosome's own curve;
    and the local slope (combine_binned_expected derivative) of the combined curve (core set contact_decay.slopes)."""
    table = balanced_expected.loc[balanced_expected.region1.eq(balanced_expected.region2)
                                  & balanced_expected.dist.ge(ignore_diags)]
    try:
        binned, _, _ = logbin_expected(table, summary_name='balanced.sum', bins_per_order_magnitude=bins_per_decade)
    except ValueError as error:
        if str(error) != 'No objects to concatenate':
            raise
        return pd.DataFrame(columns=['region', 'low_bp', 'high_bp', 'slope', 'n_points', 'cis_far_over_trans']), pd.DataFrame()
    combined, combined_der = combine_binned_expected(binned)
    curves = [('combined', combined.sort_values('dist_bin_id'))] + [
        (r, f.sort_values('dist_bin_id')) for r, f in binned.groupby('region1', sort=False)]
    rows = []
    for lo, hi in ranges:
        for region, curve in curves:
            s = curve['dist.avg'].to_numpy() * binsize
            keep = (s >= lo) & (s <= hi)
            ps = curve['balanced.avg'].to_numpy()[keep]
            slope = float(np.polyfit(np.log10(s[keep]), np.log10(ps), 1)[0]) if len(ps) >= 3 else np.nan
            far_over_trans = ps[-1] / trans if region == 'combined' and len(ps) else np.nan
            rows.append(dict(region=region, low_bp=float(lo), high_bp=float(hi), slope=slope, n_points=len(ps),
                             cis_far_over_trans=far_over_trans))
    s = combined.sort_values('dist_bin_id')['dist.avg'].to_numpy() * binsize
    der = combined_der.sort_values('dist_bin_id').slope.to_numpy()
    local = pd.DataFrame({'low_bp': s[:-1], 'high_bp': s[1:], 'slope': der[:len(s) - 1]})
    return pd.DataFrame(rows), local


def trans_mean(clr, view, weight, nproc):
    """Pooled mean over trans pixels in the same count space as the cis curve."""
    if len(view) < 2:
        return np.nan
    trans = cooltools.expected_trans(clr, view_df=view, clr_weight_name=weight, nproc=nproc)
    contacts = trans['balanced.sum' if weight else 'count.sum'].sum()
    pixels = trans.n_valid.sum()
    return float(contacts / pixels) if pixels and contacts > 0 else np.nan


def cis_per_mb(expected, sizes):
    """Raw cis coverage per Mb using the expected table's diagonal and weight mask."""
    return expected['count.sum'].sum() / (sizes.sum() / 1e6)


# ------------------------------------------------------------------------------- slopes, log-bin P(s), band shares
def raw_expected(clr, view, weight, nproc=1):
    """cooltools expected_cis with ignore_diags=0, unsmoothed: count.sum per diagonal (pixels of bins without a weight left
    out) and n_total, the raw counts the log-bin P(s) and the band shares read."""
    raw = cooltools.expected_cis(clr, view_df=view, smooth=False, aggregate_smoothed=False, ignore_diags=0,
                                 clr_weight_name=weight, nproc=nproc)
    return raw.loc[raw.region1.eq(raw.region2)].assign(distance_bp=lambda t: t.dist * clr.binsize)


def logbin_probability(raw, density, lo, hi):
    """Pooled and per-chromosome depth-normalized raw P(s), and chromosomes without cis contacts.

    The pool divides its contact fraction by valid pixels (possible pixels when no weights are used).
    The per-chromosome table retains its possible-pixel denominator.
    """
    keys = ['logbin', 'low_bp', 'high_bp']
    per, without = [], []
    depth = float(raw['count.sum'].sum())
    for chrom, part in raw.groupby('region1', sort=False):
        total = float(part['count.sum'].sum())
        if total == 0:
            without.append(chrom)
        part = part.loc[part.dist.gt(0)].copy()
        part['logbin'] = np.floor(density * np.log10(part.distance_bp.to_numpy())).astype(int)
        for k, b in part.groupby('logbin'):
            contacts = float(b['count.sum'].sum())
            per.append(dict(chrom=chrom, logbin=int(k), low_bp=10 ** (k / density), high_bp=10 ** ((k + 1) / density),
                            probability=contacts / total / float(b.n_total.sum()) if total else np.nan,
                            contacts=contacts, n_valid=b.n_valid.sum()))
    per = pd.DataFrame(per, columns=['chrom', *keys, 'probability', 'contacts', 'n_valid'])
    mid = np.sqrt(per.low_bp.astype(float) * per.high_bp.astype(float))
    per = per.loc[mid.ge(lo) & mid.le(hi)]
    pooled = per.groupby(keys, as_index=False)[['contacts', 'n_valid']].sum()
    pooled = pooled.loc[pooled.n_valid.gt(0) & (depth > 0)].copy()
    pooled['probability'] = pooled.contacts / depth / pooled.n_valid
    return pooled[keys + ['probability']], per.loc[per.probability.notna(), ['chrom', *keys, 'probability']], without


def band_fractions(raw, ranges):
    """(genome rows, per-chromosome rows): raw contacts at distances in [lo, hi] (ends included) over the raw cis total
    (main diagonal included), chromosomes summed, and within each chromosome (core set decay_band_fraction)."""
    total = float(raw['count.sum'].sum())
    rows, chroms = [], []
    for lo, hi in ranges:
        inside = raw.loc[raw.distance_bp.ge(lo) & raw.distance_bp.le(hi)]
        rows.append(dict(low_bp=float(lo), high_bp=float(hi), fraction=float(inside['count.sum'].sum()) / total if total else np.nan,
                         n_distances=int(inside.distance_bp.nunique())))
        for chrom, part in raw.groupby('region1', sort=False):
            ins = part.loc[part.distance_bp.ge(lo) & part.distance_bp.le(hi)]
            t = float(part['count.sum'].sum())
            chroms.append(dict(chrom=chrom, low_bp=float(lo), high_bp=float(hi),
                               fraction=float(ins['count.sum'].sum()) / t if t else np.nan,
                               n_distances=int(ins.distance_bp.nunique())))
    return pd.DataFrame(rows), pd.DataFrame(chroms)


def balanced_band_fractions(raw, ranges):
    """The same band fractions on balanced contact values."""
    balanced = raw.assign(**{'count.sum': raw['balanced.sum'].fillna(0.0)})
    return band_fractions(balanced, ranges)


def distance_quantiles(raw, qs):
    """{q: distance_bp}: the distance within which a share q of the raw cis contacts between different bins lie
    (diagonals 1 and up, chromosomes summed), linear between the distances of neighbouring diagonals; with the same
    per chromosome as [{chrom, q: distance}]. The quantiles of the cumulative contact-distance curve."""
    def one(part):
        part = part.loc[part.dist.gt(0)].groupby('distance_bp')['count.sum'].sum().sort_index()
        total = float(part.sum())
        if total <= 0:
            return {q: np.nan for q in qs}
        d = part.index.to_numpy(dtype=float)
        cum = np.cumsum(part.to_numpy(dtype=float)) / total
        out = {}
        for q in qs:
            k = int(np.searchsorted(cum, q))
            if k == 0:
                out[q] = float(d[0])
            else:
                f0, f1 = cum[k - 1], cum[k]
                out[q] = float(d[k - 1] + (d[k] - d[k - 1]) * ((q - f0) / (f1 - f0) if f1 > f0 else 0.0))
        return out
    per = [{'chrom': c, **one(part)} for c, part in raw.groupby('region1', sort=False)]
    return one(raw), per


def check_ranges(ranges, name):
    out = []
    for r in ranges:
        if len(r) != 2 or not 0 <= float(r[0]) < float(r[1]):
            raise ValueError(f'{name}: each range is [low_bp, high_bp] with 0 <= low < high, got {r!r}')
        out.append((float(r[0]), float(r[1])))
    return out


def open_map(uri, resolution, cooler_module):
    """The map at `uri`; refuses a single-resolution .cool whose bin size is not the requested resolution."""
    clr = cooler_module.Cooler(uri)
    if resolution is not None and int(clr.binsize) != int(resolution):
        raise ValueError(f'{uri} has {clr.binsize} bp bins but resolution={resolution} was asked; give '
                         f'resolution={clr.binsize} (a single-resolution .cool has one layer)')
    return clr


def pick_chroms(clr, spec, select_chroms):
    """'all' = every chromosome of the map; otherwise _hic.select_chroms."""
    return list(clr.chromnames) if spec == 'all' else select_chroms(clr, spec)
