"""Loop family helpers: fixed loop sets and their O/E pileups on several maps (loop_strength, loop_anchor_pair_contacts).

Functions:

- expected: cooltools 0.7.0 expected_cis per chromosome (view = whole chromosomes, or arms), unsmoothed balanced.avg,
  values below the weight's ignore_diags set missing;
- pileup: cooltools.pileup of each map's balanced O/E at the loops (BEDPE windows, +-flank), the near-diagonal mask the
  weight's ignore_diags (2 when it records none), view names aliased (cooltools 0.7.0 reads a two-character name as
  a pair of regions); cooltools.pileup is called once per chromosome and map (cutting the windows from per-tile
  O/E gives the same bytes);
- common support 'center': a loop counts only where its center_window^2 centre is finite in every map, equal weight
  per loop; the aggregate pileup uses the pixels finite in every map at those loops; per map the loops only it cannot
  read (n_unreadable_here_only) and, with none readable everywhere, why (center_oe_why_empty: the anchor bin without
  a balancing weight on that map, else O/E not finite there);
- coverage: the lowest relative coverage of the anchor bins read (lowest_coverage, from the balancing weights: a
  weight is about 1 / coverage), a fact, no threshold;
- Juicer APA's loop set (apa_apart: anchor midpoints at least 30 bins apart, rounded) and its P2LL; equal-total scaled
  contacts (GENOVA scaling) and the expected at the same pixels scaled the same way (expected_scaled: on one map
  scaled_contacts = center_oe x expected_scaled);
- the local background (local_ring, masked_oe_sums): the HiCCUPS donut around a centre (loops, site pairs) or the
  four corner blocks around a box (region pairs), summed O and E over its finite pixels;
- shifted controls (coolpup.py 1.1.0 _control_regions; site_pair_contacts): each pair copied n times, both anchors
  moved by one random distance in [min_shift, max_shift) with a random sign (numpy RandomState draws, as coolpup.py);
- loop-anchor pairs (van Ruiten et al. 2022 extended loops)."""
import hashlib
import logging
import warnings
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from multiprocessing import get_context

import cooler
import cooltools
import numpy as np
import pandas as pd

_DIST = 'dist'      # cooltools 0.7.0 api.expected._DIST (the diagonal column of the chunk sums)

# cooltools pileup logs 'fallback to serial implementation' and pandas FutureWarnings once per chromosome and map
# (about 900 lines per call), which hid the job's own lines in log.txt; the pileup itself is unchanged
logging.getLogger().setLevel(logging.WARNING)
warnings.filterwarnings('ignore', category=FutureWarning)

from _hic import balanced_total, name_map, select_chroms

BEDPE = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
LINEAGE = ['primary_loop_id', 'primary_start2', 'primary_end2', 'distance_bp', 'target_rank']

# cooltools 0.7.0 api/dotfinder.py recommend_kernels: (largest bin size, w, p); above 28 kb no kernel
DONUT_SIZES = ((8000 - 1, 7, 4), (18000 - 1, 5, 2), (28000, 3, 1))
# Juicer APA (juicebox tools/clt/juicer/APA.java): window 10, minimum peak distance 30, corner 6 (3 at 5 kb)
APA_WINDOW, APA_MIN_DISTANCE, APA_CORNER = 10, 30, {5000: 3}


# ------------------------------------------------------------------------------------------------------ loop sets

def chroms_of(clr, spec):
    """'all' = every chromosome of the map; otherwise _hic.select_chroms."""
    if spec in (None, 'all', []):
        return list(clr.chromnames)
    return select_chroms(clr, spec)


def read_bedpe(path):
    """The first six columns of a BEDPE file as chrom1..end2. Lines starting with '#' and header lines (a second field
    that is not an integer) are skipped, so Juicer's merged_loops.bedpe, a headed table or a plain BEDPE all read."""
    rows, lines = [], 0
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith('#'):
                continue
            lines += 1
            f = line.rstrip('\n').split('\t')
            if len(f) < 6:
                f = line.split()
            try:
                rows.append((f[0], int(float(f[1])), int(float(f[2])), f[3], int(float(f[4])), int(float(f[5]))))
            except (ValueError, IndexError):
                continue
    if not rows and lines <= 1:
        # a header or nothing: a list with no loop (loop_calls writes its header only when the caller called none)
        raise ValueError(f'{path} holds no loop (0 rows), so there is nothing to measure: a loop_calls result that '
                         'called none at this depth and thresholds is a real 0 of calls, not an absence of loops. Give '
                         'loops= a list that has loops: a registered loop set, or loop_calls on another map, at a '
                         'coarser resolution= or at full depth')
    if not rows:
        raise ValueError(f'{path}: no BEDPE rows (six tab-separated columns chrom1 start1 end1 chrom2 start2 end2)')
    return pd.DataFrame(rows, columns=BEDPE)


def spelled(frame, clr, columns=('chrom1', 'chrom2')):
    """frame with its chromosome names spelled as the map spells them ('1' ~ 'chr1'); rows on chromosomes the map lacks
    are dropped. Returns (frame, n_dropped, mapping)."""
    names = pd.unique(frame[list(columns)].astype(str).to_numpy().ravel())
    mapping = name_map(names, clr.chromnames)
    out = frame.copy()
    for c in columns:
        out[c] = out[c].astype(str).map(mapping)
    keep = out[list(columns)].notna().all(axis=1)
    return out.loc[keep].reset_index(drop=True), int((~keep).sum()), mapping


def feature_ids(frame):
    """Coordinate identities (sha256 of the six BEDPE fields, 24 hex digits)."""
    return [hashlib.sha256('\t'.join(map(str, row)).encode()).hexdigest()[:24]
            for row in frame[BEDPE].itertuples(index=False, name=None)]


def apa_apart(anchors, size):
    """Per loop: its anchor midpoints are at least 30 bins apart, the separation rounded to bins (Juicer APA -n 30, the
    loops its APA reads): apa_p2ll and center_oe_ge30bins read these loops."""
    mid1 = (anchors.start1 + anchors.end1) // 2
    mid2 = (anchors.start2 + anchors.end2) // 2
    return (((mid2 - mid1).abs() / size).round() >= APA_MIN_DISTANCE).to_numpy()


def distance_filter(anchors, size, chroms, min_bp, max_bp):
    """(kept loops, filter facts): cis loops on the analysed chromosomes whose anchor-midpoint separation is in range.
    min_bp None = no lower limit (a loop too near the diagonal has no finite centre and leaves through the common
    support); max_bp None = no limit."""
    distance = ((anchors.start2 + anchors.end2 - anchors.start1 - anchors.end1) / 2).abs()
    cis = anchors.chrom1.eq(anchors.chrom2)
    analysed = anchors.chrom1.isin(chroms)
    shorter = (distance < min_bp) if min_bp is not None else pd.Series(False, index=anchors.index)
    longer = (distance > max_bp) if max_bp is not None else pd.Series(False, index=anchors.index)
    eligible = cis & analysed
    low = 'no lower limit' if min_bp is None else f'{int(min_bp):,} bp'
    high = 'no upper limit' if max_bp is None else f'{int(max_bp):,} bp'
    facts = {'n_given': int(len(anchors)), 'removed_trans': int((~cis).sum()),
             'removed_not_analysed_chromosome': int((cis & ~analysed).sum()),
             'removed_shorter_than_min': int((eligible & shorter).sum()),
             'removed_longer_than_max': int((eligible & ~shorter & longer).sum()),
             'distance_range': f'{low} to {high}'}
    kept = anchors.loc[eligible & ~shorter & ~longer].reset_index(drop=True)
    facts['n_measured'] = int(len(kept))
    return kept, facts


def loop_anchor_pairs(loops, min_distance, max_distance, direction):
    """Extended loops (van Ruiten et al. 2022): each primary loop's 5' anchor paired with the other 3' anchors of the
    set on its chromosome, beyond its partner (beyond_partner) or beyond the 5' anchor (downstream), the target midpoint
    min_distance..max_distance from the 5' anchor's (closed); pairs already in the primary set are left out. One row per
    primary-to-target link with its lineage."""
    pairs = []
    for chrom, group in loops.groupby('chrom1', sort=False):
        called = set()
        for start1, end1, start2, end2 in group[['start1', 'end1', 'start2', 'end2']].itertuples(index=False, name=None):
            left, right = sorted(((start1, end1), (start2, end2)), key=lambda anchor: (sum(anchor), anchor))
            called.add((left, right))
        targets = sorted({right for _, right in called}, key=lambda anchor: (sum(anchor), anchor))
        mids = [sum(anchor) for anchor in targets]
        primaries = sorted(called)
        primary_ids = feature_ids(pd.DataFrame([(chrom, *left, chrom, *right) for left, right in primaries], columns=BEDPE))
        for (left, partner), primary_id in zip(primaries, primary_ids):
            midpoint = sum(left)
            downstream_of = sum(partner) if direction == 'beyond_partner' else midpoint
            first = max(bisect_right(mids, downstream_of), bisect_left(mids, midpoint + 2 * min_distance))
            last = bisect_right(mids, midpoint + 2 * max_distance)
            hits = (target for target in targets[first:last] if (left, target) not in called)
            for rank, target in enumerate(hits, 1):
                distance = (sum(target) - midpoint) / 2
                pairs.append((chrom, *left, chrom, *target, primary_id, *partner, distance, rank))
    return pd.DataFrame(pairs, columns=BEDPE + LINEAGE)


# ------------------------------------------------------------------------------------------------- per-map pieces

def view_of(clr, chroms, arms_view=None):
    if arms_view is not None:
        return arms_view.reset_index(drop=True)
    sizes = clr.chromsizes
    return pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(sizes[c]) for c in chroms], 'name': chroms})


def weight_mask(clr, weight, explicit=None):
    """(near-diagonal mask, its source): as given, else the weight's recorded ignore_diags, else 2 (cooltools default)."""
    if explicit is not None:
        return int(explicit), f'caller min_diag={int(explicit)}'
    grp = clr.open('r')['bins']
    if weight not in grp:
        raise ValueError(f'the map has no weight column {weight!r} (columns: {list(clr.bins().columns)}); balance it first')
    value = grp[weight].attrs.get('ignore_diags')
    if value is None:
        return 2, f'ignore_diags not recorded on bins/{weight}; cooltools default 2'
    return int(value), f'bins/{weight}.ignore_diags={int(value)}'


def _diagsum_symm(clr, fields, transforms, clr_weight_name, regions, span):
    """cooltools 0.7.0 api.expected._diagsum_symm on arrays: the same chunk of pixels, the same cis pixels, regions
    (assign_supports: the last region of the bin's chromosome that the bin overlaps), weights, transforms and pandas
    groupby sums in the same row order, without cooler.annotate's merge and a scan of every region per chunk (a
    quarter of the time on a 25 kb map; the tables equal bit for bit, tests/references/check_site_pair_sets.py)."""
    lo, hi = span
    bins = clr.bins()[:]
    chrom = bins['chrom'].astype(str).to_numpy()
    start, end = bins['start'].to_numpy(), bins['end'].to_numpy()
    region = np.full(len(bins), np.nan)
    for i, r in enumerate(regions):
        sel = (chrom == r[0]) & (end > r[1])
        if r[2] is not None:
            sel &= start < r[2]
        region[sel] = i
    code = pd.factorize(chrom)[0]
    pixels = clr.pixels()[lo:hi]
    b1, b2 = pixels['bin1_id'].to_numpy(), pixels['bin2_id'].to_numpy()
    cis = code[b1] == code[b2]
    pixels, b1, b2 = pixels.loc[cis].copy(), b1[cis], b2[cis]
    pixels['r1'], pixels['r2'] = region[b1], region[b2]
    keep = ~(np.isnan(region[b1]) | np.isnan(region[b2]))
    if clr_weight_name is not None:
        w = bins[clr_weight_name].to_numpy()
        pixels[clr_weight_name + '1'], pixels[clr_weight_name + '2'] = w[b1], w[b2]
        keep &= ~(np.isnan(w[b1]) | np.isnan(w[b2]))
    pixels = pixels.loc[keep]
    pixels = pixels[pixels['r1'] == pixels['r2']]
    pixels[_DIST] = pixels['bin2_id'] - pixels['bin1_id']
    for field, t in transforms.items():
        pixels[field] = t(pixels)
    return {int(i): block.groupby(_DIST)[fields].sum() for i, block in pixels.groupby('r1')}


def _pileup(features, data_select, data_snip, map=map):
    """cooltools 0.7.0 api.snipping._pileup with the windows of ObsExpSnipper (O/E at BEDPE features) cut on arrays:
    per region the same select (the region's balanced sparse matrix, bins without a weight, expected, near-diagonal
    indicator), then every window's values taken at once instead of a sparse slice and a Toeplitz slice per window;
    out of bounds all NaN, rows and columns of bins without a weight NaN, diagonals below min_diag NaN, divided by the
    expected of each pixel's diagonal, as ObsExpSnipper.snip does pixel by pixel (the stacks equal bit for bit,
    tests/references/check_site_pair_sets.py). Other snippers and features go through cooltools' own."""
    import cooltools.api.snipping as cs
    if features['region'].isnull().any():
        warnings.warn('Some features do not have view regions assigned! Some snips will be empty.')
    features = features.copy()
    features['region'] = features['region'].fillna('')
    features['_rank'] = range(len(features))
    snipper = getattr(data_snip, '__self__', None)
    arrays = type(snipper) is cs.ObsExpSnipper and 'start1' in features
    stacks, ranks = [], []
    for support, group in features.groupby('region', sort=False):
        if arrays and isinstance(support, str) and len(support) not in (0, 2):     # one region (as cooltools reads it)
            matrix = data_select(support, support)
            stacks.append(_windows(snipper, matrix, support, group) if matrix.has_canonical_format else
                          np.stack([data_snip(matrix, support, support, t) for t in
                                    zip(*(group[c].values for c in ('start1', 'end1', 'start2', 'end2')))]))
            ranks.append(group['_rank'].values)
        else:
            stack, rank = cs._extract_stack(data_select, data_snip, (support, group))
            stacks.append(stack)
            ranks.append(rank)
    stack, rank = np.concatenate(stacks, axis=0), np.concatenate(ranks)
    return stack[np.argsort(rank), :, :]


def _windows(snipper, matrix, region, group, block=4_000_000):
    """ObsExpSnipper.snip of every feature of `group` in one region, on arrays (`block` pixels at a time)."""
    size, offset = snipper.binsize, snipper.offsets[region]
    lo1 = group['start1'].to_numpy() // size - offset
    hi1 = group['end1'].to_numpy() // size - offset
    lo2 = group['start2'].to_numpy() // size - offset
    hi2 = group['end2'].to_numpy() // size - offset
    dm, dn = hi1 - lo1, hi2 - lo2
    assert len(set(dm)) == 1 and len(set(dn)) == 1, 'Pileup accepts only windows of the same size'
    dm, dn = int(dm[0]), int(dn[0])
    m, n = matrix.shape
    out = np.full((len(group), dm, dn), np.nan)
    inside = np.flatnonzero((lo1 >= 0) & (lo2 >= 0) & (hi1 <= m) & (hi2 <= n))
    expected = snipper._expected._c
    step = max(1, block // (dm * dn))
    for s in range(0, len(inside), step):
        k = inside[s:s + step]
        rows = lo1[k][:, None, None] + np.arange(dm)[None, :, None]
        cols = lo2[k][:, None, None] + np.arange(dn)[None, None, :]
        rows, cols = np.broadcast_arrays(rows, cols)
        values = np.asarray(matrix[rows.ravel(), cols.ravel()]).reshape(rows.shape).astype('float')
        values[snipper._isnan1[rows] | snipper._isnan2[cols]] = np.nan
        if snipper.min_diag is not None:
            values[(cols - rows) < snipper.min_diag] = np.nan
        out[k] = values / expected[np.abs(cols - rows)]
    return out


@contextmanager
def _arrays():
    """Inside: cooltools 0.7.0's expected chunk sums (_diagsum_symm) and O/E pileup windows (_pileup) done on arrays;
    another cooltools version runs its own."""
    import cooltools.api.expected as cx
    import cooltools.api.snipping as cs
    if cooltools.__version__ != '0.7.0':
        yield
        return
    saved = cx._diagsum_symm, cs._pileup
    cx._diagsum_symm, cs._pileup = _diagsum_symm, _pileup
    try:
        yield
    finally:
        cx._diagsum_symm, cs._pileup = saved


def cis_expected(clr, view, weight, nproc=1):
    """cooltools expected_cis (unsmoothed balanced.avg), the values below the weight's ignore_diags set missing; the
    chunk sums by _diagsum_symm above (cooltools 0.7.0 only; another version runs its own)."""
    with _arrays():
        table = cooltools.expected_cis(clr, view_df=view, clr_weight_name=weight, ignore_diags=0, smooth=False,
                                       aggregate_smoothed=False, intra_only=True, chunksize=10_000_000, nproc=nproc)
    mask = weight_mask(clr, weight)[0]
    table.loc[table.dist < mask, ['balanced.sum', 'balanced.avg']] = np.nan
    return table


def aliased(view, expected=None):
    """View (and expected) with region names region_<i>: cooltools 0.7.0 reads a two-character name as a region pair."""
    view = view.copy()
    aliases = {str(name): f'region_{i}' for i, name in enumerate(view.name)}
    view['name'] = view.name.astype(str).map(aliases)
    if expected is None:
        return view, None
    expected = expected.copy()
    for col in ('region1', 'region2'):
        expected[col] = expected[col].astype(str).map(aliases)
    return view, expected


def oe_stack(clr, frame, view_a, expected_a, flank, min_diag, weight, column):
    if not len(frame):
        w = 2 * (flank // clr.binsize) + 1
        return np.empty((0, w, w))
    with _arrays():                      # the windows cut on arrays (_pileup)
        stack = cooltools.pileup(clr, frame[BEDPE], view_df=view_a, expected_df=expected_a, flank=flank,
                                 min_diag=min_diag, clr_weight_name=weight, expected_value_col=column, nproc=1)
    return np.asarray(stack, dtype=float)


def observed_stack(clr, frame, view_a, flank, min_diag, weight):
    """Balanced observed windows (no expected), as Juicer APA aggregates them."""
    if not len(frame):
        w = 2 * (flank // clr.binsize) + 1
        return np.empty((0, w, w))
    stack = cooltools.pileup(clr, frame[BEDPE], view_df=view_a, flank=flank, min_diag=min_diag, clr_weight_name=weight,
                             nproc=1)
    return np.asarray(stack, dtype=float)


def regions_of(frame, view):
    """The view region holding each loop's first anchor midpoint, by name."""
    mid = ((frame.start1 + frame.end1) // 2).to_numpy()
    names = np.full(len(frame), None, dtype=object)
    for r in view.itertuples(index=False):
        names[(frame.chrom1.to_numpy() == r.chrom) & (mid >= r.start) & (mid < r.end)] = r.name
    return names


def expected_stack(frame, table, view, binsize, width, column):
    """Balanced expected at every pixel of each loop's window (n, width, width): the window cooltools pileup cuts (centre
    bin floor(midpoint / bin) +- flank bins), the expected of the loop's region at the pixel's diagonal."""
    half = width // 2
    c1 = np.floor((frame.start1 + frame.end1).to_numpy() / 2 / binsize).astype(int)
    c2 = np.floor((frame.start2 + frame.end2).to_numpy() / 2 / binsize).astype(int)
    offsets = np.arange(-half, half + 1)
    diag = np.abs((c2 - c1)[:, None, None] + offsets[None, None, :] - offsets[None, :, None])
    out = np.full((len(frame), width, width), np.nan)
    names = regions_of(frame, view)
    for name in pd.unique(names):
        if name is None:
            continue
        rows = table.loc[(table.region1.astype(str) == str(name)) & (table.region2.astype(str) == str(name))]
        curve = rows.set_index('dist')[column].reindex(np.arange(int(rows.dist.max()) + 1)).to_numpy(dtype=float)
        sel = names == name
        d = diag[sel]
        out[sel] = np.where(d < len(curve), curve[np.minimum(d, len(curve) - 1)], np.nan)
    return out


def donut_size(binsize):
    """(w, p) of the HiCCUPS donut cooltools recommends for this bin size; None above 28 kb or below 4 kb."""
    if binsize < 4000:
        return None
    for top, w, p in DONUT_SIZES:
        if binsize <= top:
            return w, p
    return None


def local_ring(shape, inner, w=None, geometry='donut', diag_offset=None):
    """The local background of a window (bool mask of `shape`). 'donut': cooltools.lib.numutils.get_kernel(w, p,
    'donut') at the centre of a square window, p = inner: the (2w+1)^2 square without the (2p+1)^2 centre and without
    the row and column through the centre (loops, site pairs). 'corners': inner = (r0, r1, c0, c1), a box's rows and
    columns in a window that extends it by its side; the window without every row and column the box takes, so four
    corner blocks are left (region pairs). diag_offset (corners, cis): the window's first column minus its first row
    in bins; pixels across the diagonal (row - column > diag_offset) mirror the box's own side and are left out."""
    if geometry == 'donut':
        width = shape if np.isscalar(shape) else shape[-1]
        y, x = np.ogrid[-(width // 2):width // 2 + 1, -(width // 2):width // 2 + 1]
        outside = (np.abs(x) <= w) & (np.abs(y) <= w)
        centre = (np.abs(x) <= inner) & (np.abs(y) <= inner)
        return outside & ~centre & (x != 0) & (y != 0)
    if geometry != 'corners':
        raise ValueError(f"geometry is 'donut' or 'corners', got {geometry!r}")
    r0, r1, c0, c1 = inner
    rows, cols = np.arange(shape[0])[:, None], np.arange(shape[1])[None, :]
    mask = ~((rows >= r0) & (rows < r1)) & ~((cols >= c0) & (cols < c1))
    if diag_offset is not None:
        mask &= (rows - cols) <= diag_offset
    return mask


def masked_oe_sums(oe, expected, mask):
    """(O, E) over the mask's finite pixels on the last two axes: O = sum of O/E x E, E = sum of E. A ratio is each
    caller's, summed first over its own support."""
    use = np.isfinite(oe) & np.isfinite(expected) & mask
    with np.errstate(invalid='ignore'):
        return np.where(use, oe * expected, 0).sum(axis=(-2, -1)), np.where(use, expected, 0).sum(axis=(-2, -1))


def apa_corner(binsize):
    return APA_CORNER.get(binsize, 6)


def p2ll(summed, corner):
    """Juicer APARegionStatistics peak2LL of one summed APA matrix: central pixel / mean of the lower-left box."""
    n = summed.shape[0]
    mean = summed[n - corner:, :corner].mean()
    return float(summed[n // 2, n // 2] / mean) if mean > 0 else np.nan


def shifted_controls(anchors, n_shifts, min_shift, max_shift, seed):
    """(shifted loops, owner index): coolpup.py 1.1.0 random shifted controls, repetition-major (one
    numpy RandomState for the distances, a second advanced past them for the signs)."""
    total = len(anchors) * n_shifts
    distances = np.random.RandomState(seed)
    signs = np.random.RandomState(seed)
    signs.randint(min_shift, max_shift, total)
    owner = np.arange(total) % len(anchors)
    shift = distances.randint(min_shift, max_shift, total) * signs.choice([-1, 1], total)
    batch = anchors.iloc[owner][BEDPE].reset_index(drop=True)
    batch[['start1', 'end1', 'start2', 'end2']] += shift[:, None]
    return batch, owner


# ---------------------------------------------------------------------------------------------- the joint pileup

def _map_worker(task):
    """Everything one map contributes that does not depend on the other maps: the O/E stacks at the loops, the expected
    (for the aggregate and scaled readings), the summed observed APA matrix."""
    uri, anchors, p, arms = task
    clr = cooler.Cooler(uri)
    view = view_of(clr, p['chroms'], arms)
    expected = cis_expected(clr, view, p['weight'])
    view_a, expected_a = aliased(view, expected)
    mask, mask_source = weight_mask(clr, p['weight'], p.get('min_diag'))
    flank, col, weight = p['flank'], p['expected_value_col'], p['weight']
    size = clr.binsize
    width = 2 * (flank // size) + 1
    stacks = np.full((len(anchors), width, width), np.nan)
    for chrom, idx in anchors.groupby('chrom1', sort=False).indices.items():
        stacks[idx] = oe_stack(clr, anchors.iloc[idx], view_a, expected_a, flank, mask, weight, col)
    apa = None
    if p.get('p2ll'):
        chosen = anchors.loc[apa_apart(anchors, size)].reset_index(drop=True)
        apa = np.zeros((2 * APA_WINDOW + 1,) * 2)
        for chrom, idx in chosen.groupby('chrom1', sort=False).indices.items():
            apa += np.nan_to_num(observed_stack(clr, chosen.iloc[idx], view_a, APA_WINDOW * size, mask, weight),
                                 nan=0.0).sum(axis=0)
        apa = (apa, int(len(chosen)))
    total = balanced_total(clr, p['chroms'], weight, 'cis') if p.get('scaled_total') else None
    return dict(stacks=stacks, expected=expected, view=view, apa=apa, cis_total=total, mask=mask,
                mask_source=mask_source, anchor_weight=anchor_weights(clr, anchors, weight))


def anchor_bins(clr, anchors):
    """The bin ids of each loop's two anchors (the bin of each anchor's midpoint), (loops, 2)."""
    out = []
    for c, s, e in (('chrom1', 'start1', 'end1'), ('chrom2', 'start2', 'end2')):
        lo = anchors[c].map({x: clr.extent(x)[0] for x in anchors[c].unique()}).to_numpy(np.int64)
        hi = anchors[c].map({x: clr.extent(x)[1] for x in anchors[c].unique()}).to_numpy(np.int64)
        out.append(np.clip(lo + ((anchors[s] + anchors[e]).to_numpy(np.int64) // 2) // clr.binsize, lo, hi - 1))
    return np.stack(out, axis=1) if out[0].size else np.zeros((0, 2), np.int64)


def anchor_weights(clr, anchors, weight):
    """The balancing weight of each loop's two anchor bins, (loops, 2); a bin balancing left out is NaN."""
    w = clr.bins()[weight][:].to_numpy(float)
    return w[anchor_bins(clr, anchors)]


def lowest_coverage(weights, labels, bins):
    """facts.lowest_anchor_coverage of the anchor bins read on two maps or more: per bin and map, the median weight of
    the bin over the maps over this map's weight (a weight is about 1 / coverage), over the median of that ratio on
    this map's bins; the lowest of these, its map and bin. Only bins with a weight on every map count; None when there
    are none or one map."""
    if len(labels) < 2:
        return None
    ids = np.unique(bins)
    w = np.stack([pd.Series(x.ravel()).groupby(bins.ravel()).first().reindex(ids).to_numpy() for x in weights])
    ok = (np.isfinite(w) & (w > 0)).all(axis=0)
    if not ok.any():
        return None
    w, ids = w[:, ok], ids[ok]
    ratio = np.median(w, axis=0)[None, :] / w
    rel = ratio / np.median(ratio, axis=1)[:, None]
    i, b = np.unravel_index(int(np.argmin(rel)), rel.shape)
    return float(rel[i, b]), labels[i], int(ids[b])


def set_reading(values, ids):
    """{sample: n, center_oe} of every map over the loops `ids` in the common support (centre finite in every map),
    summed as joint_pileup's summary sums them: observed over expected at the centre pixels."""
    sub = values[values.feature_id.isin(set(ids))]
    piv = sub.pivot_table(index='feature_id', columns='sample', values='center_oe', aggfunc='first')
    support = piv.index[piv.notna().all(axis=1)]
    out = {}
    for smp, g in sub.groupby('sample', sort=False):
        k = g.set_index('feature_id')
        k = k.loc[k.index.intersection(support)]
        e = k.center_exp.sum()
        out[smp] = dict(n=int(len(k)), center_oe=float(k.center_obs.sum() / e) if len(k) and e > 0 else np.nan)
    return out


def set_intervals(values, chrom_of, ids, whole_ids=None):
    """{sample: {center_oe_block_low/_high, center_oe_over_all, center_oe_over_all_block_low/_high}} of every map over
    the loops `ids` in the common support (as set_reading), the chromosome blocks drawn with replacement
    (_stats.block_interval): center_oe of the set, and center_oe of the set over center_oe of `whole_ids` (every loop of
    the call) in the same draws. chrom_of: {feature_id: chromosome}."""
    from _stats import block_interval

    def support(fids):
        sub = values[values.feature_id.isin(set(fids))]
        piv = sub.pivot_table(index='feature_id', columns='sample', values='center_oe', aggfunc='first')
        return set(piv.index[piv.notna().all(axis=1)])

    def per_chrom(fids, smp):
        g = values[(values['sample'] == smp) & values.feature_id.isin(fids)]
        g = g.assign(chrom=g.feature_id.map(chrom_of))
        return g.groupby('chrom')[['center_obs', 'center_exp']].sum()

    keep = support(ids)
    every = support(whole_ids) if whole_ids is not None else None
    out = {}
    for smp in values['sample'].unique():
        own = per_chrom(keep, smp)
        row = {}
        iv = block_interval(own.values, lambda t: t[:, 0] / t[:, 1], blocks=list(own.index))
        row['center_oe_block_low'], row['center_oe_block_high'] = iv['low'], iv['high']
        if every is not None:
            both = pd.concat([own, per_chrom(every, smp)], axis=1).fillna(0.0)
            iv = block_interval(both.values, lambda t: (t[:, 0] / t[:, 1]) / (t[:, 2] / t[:, 3]), blocks=list(both.index))
            row['center_oe_over_all'] = iv['estimate']
            row['center_oe_over_all_block_low'], row['center_oe_over_all_block_high'] = iv['low'], iv['high']
        out[smp] = row
    return out


def class_order(by_class, whole=None):
    """The first sentence under the Result's main reading when classes are given: where each named class sits in each map: its center_oe
    (3 x 3) against every loop of the call there (`whole`: the by_set rows of loop_set all), below or above it by the
    chromosome-block interval of the class over every loop (center_oe_over_all), then the classes' order between them
    and whether it is the same in every map. Read in the map before a change, a class below every loop was a weak set
    of loops before it."""
    every = {} if whole is None else dict(zip(whole['sample'], whole.center_oe))

    def side(r):
        lo, hi = r.get('center_oe_over_all_block_low'), r.get('center_oe_over_all_block_high')
        if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
            w = every.get(r['sample'])
            return '' if w is None or not np.isfinite(w) else \
                ('below' if r['center_oe'] < w else 'above') + ' every loop (no interval: fewer than 3 chromosomes)'
        return ('below' if hi < 1 else 'above' if lo > 1 else 'within the interval of') + ' every loop'

    per_map, orders = [], {}
    for smp, g in by_class.groupby('sample', sort=False):
        g = g[np.isfinite(g.center_oe)].sort_values('center_oe')
        if not len(g):
            continue
        w = every.get(smp)
        parts = {}
        for r in g.to_dict('records'):
            parts.setdefault(side(r), []).append(f'{r["loop_set"]} {r["center_oe"]:.3g}')
        said = '; '.join(f'{k}: {", ".join(v)}' if k else ', '.join(v) for k, v in parts.items())
        per_map.append(f'{smp} (every loop {w:.3g}): {said}' if w is not None and np.isfinite(w) else f'{smp}: {said}')
        orders.setdefault(' < '.join(g.loop_set), []).append(smp)
    if not per_map:
        return None
    text = '; '.join(per_map[:8]) + (f'; and {len(per_map) - 8} more maps' if len(per_map) > 8 else '')
    lead = (f'where each class sat against every loop of the call, map by map (center_oe 3 x 3; below or above by the '
            f'chromosome-block interval of the class over every loop): {text}. Give it in the answer beside each '
            'class\'s change: a class below every loop in the map before the change was a set of weaker loops before '
            'it, one above, of stronger loops.')
    if by_class.loop_set.nunique() == 1:
        return lead
    if len(orders) == 1:
        return lead + f' The classes keep one order in every map: {next(iter(orders))}.'
    return lead + ' Their order between them: ' + '; '.join(
        f'{o} in {", ".join(m[:4])}{f" and {len(m) - 4} more" if len(m) > 4 else ""}' for o, m in orders.items()) + '.'


def joint_pileup(maps, anchors, p, nproc=1, arms=None):
    """Pile up the same loops on every map with the common-centre support. `maps`: [{label, path, group}]; `anchors`: the
    measured loops (BEDPE + feature_id); p: chroms, weight, flank, center_window, min_diag, expected_value_col, p2ll
    (bool), scaled_total (number or None), center_pixel (bool, default true: the single centre pixel's sums and
    center_oe_pixel when center_window > 1). Returns (summary rows, per-loop value frame, cells frame, facts)."""
    tasks = [(m['path'], anchors, p, arms) for m in maps]
    workers = max(1, min(int(nproc), len(tasks)))
    if workers > 1:
        with get_context('spawn').Pool(workers) as pool:
            parts = pool.map(_map_worker, tasks)
    else:
        parts = [_map_worker(t) for t in tasks]
    clr0 = cooler.Cooler(maps[0]['path'])
    size = clr0.binsize
    width = 2 * (p['flank'] // size) + 1
    cw = p['center_window']
    middle, half = width // 2, cw // 2
    c = slice(middle - half, middle + half + 1)
    S = np.stack([x['stacks'] for x in parts])                    # (maps, loops, width, width)
    finite = np.isfinite(S).all(axis=0)                           # (loops, width, width)
    keep = finite[:, c, c].all(axis=(1, 2))                       # common centre support
    joint = finite & keep[:, None, None]
    central = S[:, :, c, c]
    readable = np.isfinite(central).all(axis=(2, 3))             # (maps, loops)
    here_only = ~readable & np.stack([np.delete(readable, i, axis=0).all(axis=0) for i in range(len(maps))])
    with np.errstate(invalid='ignore', divide='ignore'):
        centre = np.where(keep[None, :], central.mean(axis=(2, 3)), np.nan)        # (maps, loops)
    n_valid = np.where(keep, cw * cw, 0)
    sums = np.where(joint[None], S, 0).sum(axis=1)
    counts = np.broadcast_to(joint.sum(axis=0), sums.shape)
    col = p['expected_value_col']
    # the aggregate (Juicer APA; coolpup.py 0.9.5 --expected, 1.1.0 --not_ooe): balanced observed and expected summed
    # over the loops and pixels, then divided; observed = O/E x E at the pixels cooltools.pileup cut
    n_loops = len(anchors)
    centre_obs = np.full((len(maps), n_loops), np.nan)
    centre_exp = np.full((len(maps), n_loops), np.nan)
    # per loop, the single centre pixel (center_window > 1; loop_anchor_pair_contacts' center_oe_pixel sums it)
    pix = cw > 1 and p.get('center_pixel', True)
    pixel_obs, pixel_exp = (np.full((len(maps), n_loops), np.nan) for _ in range(2))
    # per loop, the HiCCUPS donut around the centre (cooltools' size for the bin; none outside 4-28 kb bins or when the
    # window is narrower than the donut)
    ring_size = donut_size(size)
    ring = local_ring(width, ring_size[1], ring_size[0]) if ring_size and ring_size[0] <= width // 2 else None
    donut_obs, donut_exp = (np.full((len(maps), n_loops), np.nan) for _ in range(2))
    obs_sums = np.zeros((len(maps), width, width))
    exp_sums = np.zeros((len(maps), width, width))
    step = 4000
    for i, x in enumerate(parts):
        for lo in range(0, n_loops, step):
            sl = slice(lo, min(lo + step, n_loops))
            ex = expected_stack(anchors.iloc[sl], x['expected'], x['view'], size, width, col)
            with np.errstate(invalid='ignore'):
                ob = S[i, sl] * ex
            use = joint[sl] & np.isfinite(ob)
            obs_sums[i] += np.where(use, ob, 0).sum(axis=0)
            exp_sums[i] += np.where(use, ex, 0).sum(axis=0)
            k = keep[sl]
            centre_obs[i, sl] = np.where(k, ob[:, c, c].sum(axis=(1, 2)), np.nan)
            centre_exp[i, sl] = np.where(k, ex[:, c, c].sum(axis=(1, 2)), np.nan)
            if ring is not None:
                o, e = masked_oe_sums(S[i, sl], ex, ring)
                donut_obs[i, sl], donut_exp[i, sl] = np.where(k, o, np.nan), np.where(k, e, np.nan)
            if pix:
                po, pe = ob[:, middle, middle], ex[:, middle, middle]
                pixel_obs[i, sl], pixel_exp[i, sl] = np.where(k, po, np.nan), np.where(k, pe, np.nan)
            del ex, ob, use
    rows = []
    for i, m in enumerate(maps):
        e_sum = float(np.nansum(centre_exp[i][keep]))
        aggregate = float(np.nansum(centre_obs[i][keep]) / e_sum) if keep.any() and e_sum > 0 else np.nan
        row = dict(sample=m['label'], condition=m.get('group'), n_loops=int(n_loops), n_eligible=int(keep.sum()),
                   n_unreadable_here_only=int(here_only[i].sum()), center_oe=aggregate,
                   center_oe_why_empty='' if keep.any() else why_unreadable(maps, parts, readable, anchors, clr0),
                   center_oe_median=float(np.median(centre[i][keep])) if keep.any() else np.nan)
        d_exp = float(np.nansum(donut_exp[i][keep]))
        donut = float(np.nansum(donut_obs[i][keep])) / d_exp if ring is not None and d_exp > 0 else np.nan
        row['center_over_donut'] = aggregate / donut if np.isfinite(donut) and donut > 0 else np.nan
        if pix:
            e_mid = exp_sums[i][middle, middle]
            row['center_oe_pixel'] = float(obs_sums[i][middle, middle] / e_mid) if keep.any() and e_mid > 0 else np.nan
        if p.get('p2ll'):
            apa, n_apa = parts[i]['apa']
            row.update(apa_p2ll=p2ll(apa, apa_corner(size)) if n_apa else np.nan, n_p2ll=n_apa)
        if p.get('scaled_total'):
            ex = expected_stack(anchors, parts[i]['expected'], parts[i]['view'], size, cw, p['expected_value_col'])
            obs = central[i] * ex
            used = keep[:, None, None] & np.isfinite(obs)
            whole = parts[i]['cis_total']
            n_used = int(used.sum())
            ok = n_used and whole > 0
            # on one map, at the same pixels: scaled_contacts = center_oe x expected_scaled
            row.update(scaled_contacts=float(np.where(used, obs, 0).sum() / n_used * p['scaled_total'] / whole)
                       if ok else np.nan,
                       expected_scaled=float(np.where(used, ex, 0).sum() / n_used * p['scaled_total'] / whole)
                       if ok else np.nan, balanced_cis_total=whole, n_scaled_pixels=n_used)
        rows.append(row)
    values = []
    for i, m in enumerate(maps):
        v = anchors[['feature_id'] + BEDPE].copy()
        v['sample'], v['condition'] = m['label'], m.get('group')
        v['center_oe'], v['n_valid'] = centre[i], n_valid
        v['center_obs'], v['center_exp'] = centre_obs[i], centre_exp[i]
        if pix:
            v['pixel_obs'], v['pixel_exp'] = pixel_obs[i], pixel_exp[i]
        v['donut_obs'], v['donut_exp'] = donut_obs[i], donut_exp[i]
        values.append(v)
    values = pd.concat(values, ignore_index=True)
    yy, xx = np.mgrid[-(width // 2):width // 2 + 1, -(width // 2):width // 2 + 1]
    cells = []
    for i, m in enumerate(maps):
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = sums[i] / counts[i]
            agg = np.where(exp_sums[i] > 0, obs_sums[i] / exp_sums[i], np.nan)
        cells.append(pd.DataFrame(dict(sample=m['label'], offset_x=xx.ravel(), offset_y=yy.ravel(),
                                       value_sum=sums[i].ravel(), n_valid=counts[i].ravel(), value_mean=mean.ravel(),
                                       observed_sum=obs_sums[i].ravel(), expected_sum=exp_sums[i].ravel(),
                                       value_aggregate=agg.ravel())))
    cells = pd.concat(cells, ignore_index=True)
    facts = {'bin_size': int(size), 'window_bins': int(width), 'center_window': int(cw),
             'near_diagonal_mask': sorted({x['mask_source'] for x in parts}),
             'common_support': 'a loop counts where its centre is finite in every map',
             'aggregate': ('center_oe = sum of balanced observed / sum of expected over the centre pixels of the '
                           'eligible loops (Juicer APA, coolpup.py 0.9.5 --expected and 1.1.0 --not_ooe sum before '
                           'dividing); center_oe_median = median of the per-loop centre O/E'),
             'donut': ({'w': ring_size[0], 'p': ring_size[1], 'center_over_donut': 'center_oe over the summed O / summed E '
                        'of the HiCCUPS donut (cooltools get_kernel) at the same loops'} if ring is not None else
                       {'center_over_donut': 'empty: ' + (
                           f'no HiCCUPS donut at {size:,} bp bins (cooltools recommends one for 4-28 kb bins)'
                           if ring_size is None else f'the window (flank {p["flank"]:,} bp) is narrower than the donut '
                           f'({ring_size[0]} bins a side)')})}
    low = lowest_coverage([x['anchor_weight'] for x in parts], [m['label'] for m in maps], anchor_bins(clr0, anchors))
    if low:
        value, label, b = low
        chrom, start, end = clr0.bins()[b:b + 1][['chrom', 'start', 'end']].iloc[0]
        facts['lowest_anchor_coverage'] = {
            'value': value, 'map': label, 'chrom': str(chrom), 'start': int(start), 'end': int(end),
            'estimated_from': 'balancing weights (a weight is about 1 / coverage): per anchor bin read with a weight on '
                              'every map, the median weight over the maps over this map\'s, over the median of that '
                              'ratio on this map\'s anchor bins',
            'line': f'lowest anchor coverage: {value:.3g} of the other maps ({label}, {chrom}:{int(start):,}-{int(end):,}; '
                    'estimated from the balancing weights; a finite weight says only that the bin took part in '
                    'balancing)'}
    return rows, values, cells, facts


def why_unreadable(maps, parts, readable, anchors, clr):
    """center_oe_why_empty when no loop is readable on every map: per map that cannot read some, the anchor bin
    without a balancing weight there, else that its O/E is not finite."""
    if not len(anchors):
        return 'no loops to read'
    said = []
    for i, m in enumerate(maps):
        bad = ~readable[i]
        if not bad.any():
            continue
        w = parts[i]['anchor_weight']
        nowt = bad[:, None] & ~(np.isfinite(w) & (w > 0))
        if nowt.any():
            k, side = (int(x[0]) for x in np.nonzero(nowt))
            b = int(anchor_bins(clr, anchors.iloc[[k]])[0, side])
            chrom, start, end = clr.bins()[b:b + 1][['chrom', 'start', 'end']].iloc[0]
            said.append(f'no balancing weight at {chrom}:{int(start):,}-{int(end):,} in {m["label"]}')
        else:
            said.append(f'O/E not finite in {m["label"]} (expected missing, near-diagonal mask or window edge)')
    only = [m['label'] for i, m in enumerate(maps) if (~readable[i]).any()]
    lead = ('only ' + only[0] + ' cannot read the centres' if len(only) == 1 < len(maps)
            else 'no centre is readable on every map')
    return lead + ': ' + '; '.join(said[:3]) + ('' if len(said) <= 3 else f'; and {len(said) - 3} more maps')


def check_window(flank, size, center_window):
    if flank % size:
        near = [v for v in (flank // size * size, (flank // size + 1) * size) if v > 0]
        raise ValueError(f'flank ({flank:,}) must be a multiple of the bin size ({size:,}): the nearest are '
                         + ' and '.join(f'{v:,}' for v in near))
    if center_window % 2 != 1 or not 0 < center_window <= 2 * (flank // size) + 1:
        raise ValueError(f'center_window ({center_window}) must be odd and inside the window (at most '
                         f'{2 * (flank // size) + 1} bins at flank {flank:,})')


def auto_flank(value, size, base, facts):
    """(flank in bp, given): flank=auto is `base` bp rounded up to a multiple of the bin, its value on the Choices line
    (facts.choices.flank); a number is the caller's, checked by check_window."""
    if value != 'auto':
        return int(value), True
    flank = -(-int(base) // size) * size
    facts.setdefault('choices', {})['flank'] = {
        'value': 'auto', 'chosen': {f'{flank:,} bp': 1}, 'of': 1, 'unit': 'call',
        'means': f'{int(base):,} bp rounded up to a multiple of the {size:,} bp bin: {flank // size} bin(s) each side of '
                 'the loop pixel; give flank=<bp> (a multiple of the bin) for another window'}
    return flank, False


def same_bins(maps):
    sizes = {cooler.Cooler(m['path']).binsize for m in maps}
    if len(sizes) != 1:
        raise ValueError(f'the maps have different bin sizes {sorted(sizes)}; give maps at one resolution')
    return sizes.pop()


# ------------------------------------------------------------------------------------- loop calls, sets, matching
# Exact-coordinate deduplication, Juicer CompareLists matching and the length statistics and resolution mix of a
# loop set. The loop_domains corner rule (Rao 2014) lives in
# _domains.corner_pairs, shared by arrowhead_domains and reference_loops.

JUICER_MATCH_BP = 10000   # Juicer Tools 1.22.01 Feature2D.equals: all four endpoints within 10 kb (CompareLists default)
PAIR_BLOCK = 2_000_000    # candidate pairs held at once in loop_pairs


def loop_inputs(spec):
    """[(label, group, path)] of a loop-set input: a list [{label, path, group}] (a per-sample result bound to a group
    measure), a dict {name: path} (each name is its own condition), or one path."""
    if isinstance(spec, list):
        return [(str(x['label']), x.get('group'), x['path']) for x in spec]
    if isinstance(spec, dict):
        return [(str(k), str(k), v) for k, v in spec.items()]
    return [('given', None, spec)]


def loop_length(frame):
    """Anchor-midpoint distance in bp (the loop length of Rao 2014 and Wutz 2017)."""
    return ((frame.start2 + frame.end2 - frame.start1 - frame.end1) / 2).abs().to_numpy(dtype=float)


def length_stats(frame):
    """n_loops and the length statistics of a loop set: median, mean, quartiles and the 90th
    percentile (numpy linear interpolation, Hyndman & Fan type 7). 0 loops: count 0, lengths missing."""
    lengths = loop_length(frame) if len(frame) else np.array([])
    q = (lambda f: float(np.quantile(lengths, f))) if len(lengths) else (lambda f: np.nan)
    return dict(n_loops=int(len(frame)), loop_length_median_bp=q(0.5),
                loop_length_mean_bp=float(lengths.mean()) if len(lengths) else np.nan,
                loop_length_q25_bp=q(0.25), loop_length_q75_bp=q(0.75), loop_length_q90_bp=q(0.9))


def resolution_mix(frame):
    """One row per anchor width (the resolution a merged multi-resolution list called each loop at): n, share, median
    length."""
    if not len(frame):
        return pd.DataFrame(columns=['resolution_bp', 'n_loops', 'share', 'loop_length_median_bp', 'n_total'])
    widths = (frame.end1 - frame.start1).to_numpy(int)
    lengths = loop_length(frame)
    return pd.DataFrame([dict(resolution_bp=int(w), n_loops=int((widths == w).sum()), share=float((widths == w).mean()),
                              loop_length_median_bp=float(np.median(lengths[widths == w])), n_total=int(len(frame)))
                         for w in sorted(set(widths))])


def match_options(tolerance_bp=None, tolerance_bins=None, bin_size=None):
    """(tolerance in bp, match_ends). Default: Juicer CompareLists, all four endpoints within 10 kb. A bin tolerance
    compares the two starts only."""
    if tolerance_bins is not None:
        if bin_size is None:
            raise ValueError('match_tolerance_bins needs the bin size of the calls')
        return int(tolerance_bins) * int(bin_size), False
    if tolerance_bp is not None:
        return int(tolerance_bp), True
    return JUICER_MATCH_BP, True


def loop_pairs(reference, query, tolerance_bp, match_ends=True):
    """Index pairs (i of reference, j of query): same chrom1 and chrom2, both starts (and with match_ends both ends)
    within tolerance_bp (inclusive); rows sorted by (i, j)."""
    codes = [pd.factorize(pd.concat([reference[c], query[c]], ignore_index=True), use_na_sentinel=False)[0]
             for c in ('chrom1', 'chrom2')]
    group = codes[0] * (codes[1].max() + 1 if len(codes[1]) else 1) + codes[1]
    r_group, q_group = group[:len(reference)], group[len(reference):]
    r_start1, r_start2 = reference.start1.to_numpy(), reference.start2.to_numpy()
    q_start1, q_start2 = query.start1.to_numpy(), query.start2.to_numpy()
    ends = [(reference[c].to_numpy(), query[c].to_numpy()) for c in ('end1', 'end2')] if match_ends else ()
    found = []
    for g in np.intersect1d(np.unique(r_group), np.unique(q_group)):
        r_ids, q_ids = np.flatnonzero(r_group == g), np.flatnonzero(q_group == g)
        q_ids = q_ids[np.argsort(q_start1[q_ids], kind='stable')]
        sorted_start1 = q_start1[q_ids]
        low = np.searchsorted(sorted_start1, r_start1[r_ids] - tolerance_bp, side='left')
        high = np.searchsorted(sorted_start1, r_start1[r_ids] + tolerance_bp, side='right')
        width = high - low
        edge = np.r_[0, np.cumsum(width)]
        cut = np.unique(np.r_[0, np.searchsorted(edge, np.arange(PAIR_BLOCK, edge[-1], PAIR_BLOCK), side='left'),
                              len(r_ids)])
        for a, b in zip(cut[:-1], cut[1:]):
            n = width[a:b]
            if not n.sum():
                continue
            i = np.repeat(r_ids[a:b], n)
            offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(low[a:b], n)
            j = q_ids[offset]
            distance = np.maximum(np.abs(r_start1[i] - q_start1[j]), np.abs(r_start2[i] - q_start2[j]))
            for ref_end, query_end in ends:
                distance = np.maximum(distance, np.abs(ref_end[i] - query_end[j]))
            near = distance <= tolerance_bp
            found.append((i[near], j[near], distance[near]))
    if not found:
        return pd.DataFrame({'i': np.zeros(0, np.int64), 'j': np.zeros(0, np.int64), 'distance': np.zeros(0, np.int64)})
    i, j, distance = (np.concatenate(part) for part in zip(*found))
    order = np.lexsort((j, i))
    return pd.DataFrame({'i': i[order].astype(np.int64), 'j': j[order].astype(np.int64), 'distance': distance[order]})


def matched_mask(reference, query, tolerance_bp, match_ends=True):
    """Per loop of reference: some loop of query matches it."""
    if not len(reference) or not len(query):
        return np.zeros(len(reference), dtype=bool)
    return np.isin(np.arange(len(reference)), loop_pairs(reference, query, tolerance_bp, match_ends)['i'].to_numpy())


def read_calls(path):
    """A loop table written by loop_calls (or any BEDPE): the six coordinates, cis rows; other columns kept."""
    with open(path) as handle:
        first = handle.readline()
    if first.startswith('chrom1\t') or first.startswith('feature_id\t'):
        frame = pd.read_csv(path, sep='\t')
        frame[['chrom1', 'chrom2']] = frame[['chrom1', 'chrom2']].astype(str)
        for c in ('start1', 'end1', 'start2', 'end2'):
            frame[c] = frame[c].astype(np.int64)
        return frame
    return read_bedpe(path)
