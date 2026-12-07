"""Open chromatin index family helpers (open_chromatin_index, region_contact_counts, oci_feature_association).

Functions:
- the contact ratio track (open chromatin index, distal percentage): per-bin raw local and distal counts, distal percentage,
  chromosome-median and 20 Mb smoothing subtraction (Chandra et al. 2015; SeqMonk HiCCisTransQuantitation and
  SmoothingSubtractionQuantitation);
- region_contact_counts: raw internal / external cis / external trans contacts of a region (Chandra et al. 2015 TAD as
  a probe);
- the condition difference, one association row (Spearman, Pearson, object bootstrap) and the track Spearman null with
  a circular shift (regioneR circular shift)."""
import cooler
import numpy as np
import pandas as pd
from scipy import stats

ROW_CHUNK = 256
PIXEL_CHUNK = 1_000_000
COORDS = ['chrom', 'start', 'end']
COUNTS = ['internal', 'external_cis', 'external_trans']
RATES = [f'{name}_per_million' for name in COUNTS]
RATIO = 'internal_over_external'
VALUES = COUNTS + ['total'] + RATES + [RATIO]
SHIFTS = {'midpoint': 0, 'plus1': 1, 'minus1': -1}
BOOT_CELLS = 2_000_000


# ---------------------------------------------------------------------------------------------- open chromatin index

def subtract_smooth(values, starts, ends, width):
    """Subtract the mean over finite bins meeting each bin's ends expanded by width // 2 (SeqMonk)."""
    finite = np.isfinite(values)
    starts, ends = starts[finite], ends[finite]
    values_finite = values[finite]
    # Positive overlap on the cooler grid matches inclusive overlap of SeqMonk's one-based probes.
    left = np.searchsorted(ends, starts - width // 2, side='right')
    right = np.searchsorted(starts, ends + width // 2, side='left')
    prefix_sum = np.r_[0.0, np.cumsum(values_finite)]
    values[finite] -= (prefix_sum[right] - prefix_sum[left]) / (right - left)


def oci_track(clr, chrom, scope, local_distance_bp, max_count, center_chrom, smoothing_bp):
    """One chromosome's OCI: raw counts of each focal bin against the whole genome (rows of the upper-triangle store read
    against every column; a diagonal contact contributes two local ends). Local = cis and distal = trans (scope genome),
    or local = cis closer than local_distance_bp and distal = cis at least that far (scope cis). The cap uses raw ditags
    touching the bin, including trans in both scopes and counting a diagonal ditag once. Kept bins have at least one
    local or distal end. Raw = 100 x distal / (local + distal), then subtract the chromosome median and smoothing mean."""
    bins = clr.bins().fetch(chrom)
    begin, end = clr.extent(chrom)
    genome = scope == 'genome'
    if scope not in ('genome', 'cis'):
        raise ValueError('distal_scope must be genome or cis')
    if genome and local_distance_bp is not None:
        raise ValueError('distal_scope=genome uses all cis contacts as local; set local_distance_bp to null')
    if not genome and (local_distance_bp is None or local_distance_bp <= 0):
        raise ValueError('distal_scope=cis needs a positive local_distance_bp (20000000 for Chandra et al. 2015 Fig. S1E-F)')
    # float accumulators: a map registered with fractional counts (a corrected signal) would be truncated to 0 by
    # int64 np.add.at; integer counts sum exactly in float64 below 2**53
    local, distal, total = np.zeros((3, len(bins)), dtype=np.float64)
    selector = clr.matrix(balance=False, sparse=True)
    for lo in range(begin, end, ROW_CHUNK):
        hi = min(lo + ROW_CHUNK, end)
        block = selector[lo:hi, :].tocoo()
        cis = (block.col >= begin) & (block.col < end)
        if genome:
            local_pixels, distal_pixels = cis, ~cis
        else:
            separation = np.abs(block.row + lo - block.col) * clr.binsize
            local_pixels = cis & (separation < local_distance_bp)
            distal_pixels = cis & (separation >= local_distance_bp)
        rows = block.row + lo - begin
        np.add.at(total, rows, block.data)
        np.add.at(local, rows[local_pixels], block.data[local_pixels])
        np.add.at(distal, rows[distal_pixels], block.data[distal_pixels])
        diagonal = block.row + lo == block.col
        np.add.at(local, rows[diagonal], block.data[diagonal])
    keep = (local + distal) > 0
    if max_count is not None:
        keep &= total <= max_count
    raw = np.divide(100.0 * distal, local + distal, where=keep, out=np.full(len(bins), np.nan))
    ratio = raw.copy()
    if center_chrom and keep.any():
        ratio -= np.median(ratio[keep])
    if smoothing_bp:
        subtract_smooth(ratio, bins.start.to_numpy(), bins.end.to_numpy(), smoothing_bp)
    with clr.open('r') as h5:
        integer_counts = np.dtype(h5['pixels/count'].dtype).kind in 'iu'
    if integer_counts:   # read counts stay integers in the table
        local, distal, total = (x.astype(np.int64) for x in (local, distal, total))
    return bins[COORDS].reset_index(drop=True).assign(local_count=local, distal_count=distal, total_count=total,
                                                      raw_ratio=raw, ratio=ratio)


# ------------------------------------------------------------------------------------------ region contact counts

def parse_region(text, clr):
    """(name as given, chrom as the map spells it, start, end) of 'chrom:start-end' (commas and underscores allowed) or
    a [chrom, start, end] triple."""
    from _hic import name_map
    if isinstance(text, (list, tuple)):
        name, start, end = str(text[0]), int(text[1]), int(text[2])
    else:
        name, _, interval = str(text).strip().partition(':')
        a, _, b = interval.replace(',', '').replace('_', '').partition('-')
        start, end = int(a), int(b)
    chrom = name_map([name], clr.chromnames).get(name)
    if chrom is None:
        raise ValueError(f'region {text!r}: chromosome {name} is not in the map ({list(clr.chromnames)[:25]})')
    size = int(clr.chromsizes[chrom])
    if not 0 <= start < end <= size:
        raise ValueError(f'region {text!r}: need 0 <= start < end <= {size} (the chromosome length)')
    return name, chrom, start, end


def region_bins(clr, bins, regions, membership, shift=0):
    """{key: (chrom, start, end as given, lo, hi, member bin indexes, used start, used end)}; `shift` moves both edges by
    that many bins outwards (negative: inwards) before membership (midpoint: 2 start <= bin start + bin end < 2 end;
    any_overlap: the bin overlaps the region)."""
    selected = {}
    for key, (name, chrom, start, end) in regions.items():
        given = (start, end)
        if shift:
            start = max(0, start - shift * clr.binsize)
            end = min(int(clr.chromsizes[chrom]), end + shift * clr.binsize)
        lo, hi = clr.extent(chrom)
        axis = bins.iloc[lo:hi]
        if membership == 'midpoint':
            twice_midpoint = axis.start.astype('int64') + axis.end
            belongs = (2 * start <= twice_midpoint) & (twice_midpoint < 2 * end)
        elif membership == 'any_overlap':
            belongs = (axis.start < end) & (axis.end > start)
        else:
            raise ValueError(f'membership is midpoint or any_overlap, got {membership!r}')
        indexes = np.flatnonzero(belongs.to_numpy()) + lo
        selected[key] = (name, given[0], given[1], lo, hi, indexes, start, end)
    return selected


def region_counts(clr, regions, membership, shift=0):
    """[(key, row)]: raw internal, external cis, external trans contacts of each region (one pass over the stored pixels,
    each contact once, the diagonal included), per million of all map contacts, internal / (external cis + trans)."""
    bins = clr.bins()[['start', 'end']][:]
    selected = region_bins(clr, bins, regions, membership, shift)
    sums = {key: [0, 0, 0] for key in selected}
    total = 0
    with clr.open('r') as group:
        pixels = group['pixels']
        size = len(pixels['count'])
        for start in range(0, size, PIXEL_CHUNK):
            chunk = slice(start, start + PIXEL_CHUNK)
            first = pixels['bin1_id'][chunk]
            second = pixels['bin2_id'][chunk]
            count = pixels['count'][chunk]
            if clr.storage_mode == 'square':
                upper = first <= second
                first, second, count = first[upper], second[upper], count[upper]
            total += count.sum().item()
            for key, (_, _, _, lo, hi, indexes, _, _) in selected.items():
                if not len(indexes):
                    continue
                left, right = indexes[0], indexes[-1]
                inside1 = (left <= first) & (first <= right)
                inside2 = (left <= second) & (second <= right)
                internal = inside1 & inside2
                external = inside1 ^ inside2
                cis = (lo <= first) & (first < hi) & (lo <= second) & (second < hi)
                for i, mask in enumerate((internal, external & cis, external & ~cis)):
                    sums[key][i] += count[mask].sum().item()
    out = []
    for key, (internal, cis, trans) in sums.items():
        name, s, e, _, _, indexes, used_s, used_e = selected[key]
        row = dict(chrom=name, start=s, end=e, used_start=used_s, used_end=used_e, n_bins=int(len(indexes)))
        if shift and not len(indexes):          # a shifted window with no bin left reads as missing
            row.update({v: np.nan for v in VALUES})
            out.append((key, row))
            continue
        rates = [value * 1_000_000 / total if total else np.nan for value in (internal, cis, trans)]
        ratio = internal / (cis + trans) if cis + trans else np.nan
        row.update(dict(zip(VALUES, (internal, cis, trans, total, *rates, ratio))))
        out.append((key, row))
    return out


# --------------------------------------------------------------------------------------------------- association

def condition_delta(table, reference, comparison, value='ratio', keys=COORDS):
    """Comparison mean minus reference mean of `value` per object, equal weight per sample, only where every sample of a
    condition is finite (complete support)."""
    table = table.loc[table.condition.isin([reference, comparison])]
    result = table[keys].drop_duplicates().set_index(keys)
    for side, condition in (('reference', reference), ('comparison', comparison)):
        selected = table.loc[table.condition.eq(condition)]
        samples = selected['sample'].nunique()
        v = selected.set_index(keys)[value]
        groups = v[np.isfinite(v)].groupby(level=keys, observed=True)
        count = groups.count().reindex(result.index, fill_value=0)
        result[f'n_{side}'] = count
        result[f'{side}_mean'] = groups.mean().where(count.eq(samples))
    result['delta'] = result['comparison_mean'] - result['reference_mean']
    return result.assign(reference_condition=reference, condition=comparison).reset_index()


def _pearson(a, b):
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (a * b).sum(axis=-1) / np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1))
    return np.clip(r, -1.0, 1.0)


def correlations(x, y):
    flat = (np.ptp(x, axis=-1) == 0) | (np.ptp(y, axis=-1) == 0)
    spearman = _pearson(stats.rankdata(x, axis=-1), stats.rankdata(y, axis=-1))
    pearson = _pearson(x, y)
    spearman[flat], pearson[flat] = np.nan, np.nan
    return spearman, pearson


def p_value(r, n):
    df = n - 2
    if not np.isfinite(r) or df < 1:
        return np.nan
    if abs(r) >= 1:
        return 0.0
    return float(2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r * r)), df))


def association(x, y, reps, seed, tail):
    """One association row without strata: Spearman and Pearson over the finite objects, t-distribution p
    (objects taken as independent), percentile object-bootstrap interval (reps resamples; default_rng(seed); draws in
    chunks of 2,000,000 // n)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    row = dict(n=n, n_missing=int((~ok).sum()), spearman=np.nan, spearman_low=np.nan, spearman_high=np.nan,
               spearman_p=np.nan, pearson=np.nan, pearson_low=np.nan, pearson_high=np.nan, pearson_p=np.nan,
               bootstrap_valid=0, not_evaluable='')
    if n - 2 < 1:
        row['not_evaluable'] = f'too few objects ({n}) for a correlation'
        return row
    s, p = correlations(x[None, :], y[None, :])
    if not np.isfinite(s[0]):
        row['not_evaluable'] = 'one of the two quantities is constant over these objects'
        return row
    row.update(spearman=float(s[0]), pearson=float(p[0]), spearman_p=p_value(float(s[0]), n),
               pearson_p=p_value(float(p[0]), n))
    if reps <= 0:
        return row
    rng = np.random.default_rng(seed)
    chunk = max(1, BOOT_CELLS // n)
    boot_s, boot_p = [], []
    for start in range(0, reps, chunk):
        idx = rng.integers(0, n, size=(min(chunk, reps - start), n))
        bs, bp = correlations(x[idx], y[idx])
        boot_s.append(bs)
        boot_p.append(bp)
    boot_s, boot_p = np.concatenate(boot_s), np.concatenate(boot_p)
    good = np.isfinite(boot_s) & np.isfinite(boot_p)
    if good.any():
        row.update(spearman_low=float(np.quantile(boot_s[good], tail)),
                   spearman_high=float(np.quantile(boot_s[good], 1 - tail)),
                   pearson_low=float(np.quantile(boot_p[good], tail)),
                   pearson_high=float(np.quantile(boot_p[good], 1 - tail)))
    row['bootstrap_valid'] = int(good.sum())
    return row


def _rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra, rb = stats.rankdata(a[ok]), stats.rankdata(b[ok])
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def circular_null(frame, B, seed, alternative):
    """The track Spearman null: Spearman rho of x and y over the bins of `frame` (chrom, start, end, _x, _y,
    sorted), and B draws in which y is rotated along each chromosome by one uniform offset in [0, length) (length = the
    chromosome's last bin end; default_rng(seed); chromosomes in sorted order), each x bin reading the rotated y bin that
    covers its start. p = (1 + b) / (1 + B) per side, two-sided = 2 x the smaller (at most 1)."""
    x = {c: g for c, g in frame.groupby(frame.chrom.astype(str), sort=True)}
    xs = {c: g.start.to_numpy(np.int64) for c, g in x.items()}
    xv = {c: g._x.to_numpy(float) for c, g in x.items()}
    yv = {c: g._y.to_numpy(float) for c, g in x.items()}
    width = {c: g.end.to_numpy(np.int64) - g.start.to_numpy(np.int64) for c, g in x.items()}
    regions = {c: np.stack([xs[c], xs[c] + width[c]], axis=1) for c in x}
    sizes = {c: int(a[:, 1].max()) for c, a in regions.items()}

    def statistic(shifted):
        a, b = [], []
        for chrom, moved in shifted.items():
            order = np.argsort(moved[:, 0], kind='stable')
            at = moved[order, 0]
            i = np.searchsorted(at, xs[chrom], side='right') - 1
            i[i < 0] = len(at) - 1
            a.append(xv[chrom])
            b.append(yv[chrom][order[i]])
        return _rho(np.concatenate(a), np.concatenate(b))

    rng = np.random.default_rng(seed)
    observed = statistic(regions)
    null = np.empty(B)
    for k in range(B):
        shifted = {}
        for chrom, a in regions.items():
            length = sizes[chrom]
            offset = int(rng.integers(0, length))
            w = a[:, 1] - a[:, 0]
            start = (a[:, 0] + offset) % length
            shifted[chrom] = np.stack([start, start + w], axis=1)
        null[k] = statistic(shifted)
    ok = np.isfinite(observed) and np.isfinite(null).all()
    tol = 1e-9 * max(float(np.abs(null).max()) if null.size else 0.0, abs(observed) if np.isfinite(observed) else 0.0, 1e-300)
    ge = int((null >= observed - tol).sum())
    le = int((null <= observed + tol).sum())
    p_ge, p_le = (1 + ge) / (1 + B), (1 + le) / (1 + B)
    p = {'greater': p_ge, 'less': p_le, 'two-sided': min(1.0, 2.0 * min(p_ge, p_le))}[alternative]
    mean = float(null.mean())
    low, high = (float(v) for v in np.quantile(null, [0.025, 0.975]))
    return dict(observed=observed, null_mean=mean, null_low=low, null_high=high, difference=observed - mean,
                p=p if ok else np.nan, p_above=p_ge if ok else np.nan, p_below=p_le if ok else np.nan,
                p_floor=(1.0 if alternative != 'two-sided' else 2.0) / (1 + B), B=int(B), seed=int(seed),
                alternative=alternative, not_evaluable='' if ok else 'observed_or_null_not_finite')
