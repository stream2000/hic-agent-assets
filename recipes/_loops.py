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
- the local background (local_ring, masked_oe_sums): the donut around a centre (donut_size) (loops, site pairs) or the
  four corner blocks around a box (region pairs), summed O and E over its finite pixels;
- shifted controls (coolpup.py 1.1.0 _control_regions; site_pair_contacts): each pair copied n times, both anchors
  moved by one random distance in [min_shift, max_shift) with a random sign (numpy RandomState draws, as coolpup.py);
- loop-anchor pairs (van Ruiten et al. 2022 extended loops)."""
import gzip
import hashlib
import logging
import math
import warnings
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd

_DIST = 'dist'      # cooltools 0.7.0 api.expected._DIST (the diagonal column of the chunk sums)

# cooltools pileup logs 'fallback to serial implementation' and pandas FutureWarnings once per chromosome and map
# (about 900 lines per call), which hid the job's own lines in log.txt; the pileup itself is unchanged
logging.getLogger().setLevel(logging.WARNING)
warnings.filterwarnings('ignore', category=FutureWarning)

import _hic
import _hiccups
from _hic import balanced_total, name_map, select_chroms, weight_factors
from _selection import join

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


def _text(path):
    """A loop list opened as text, gzip-compressed (Fit-Hi-C writes its lists so) or not."""
    with open(path, 'rb') as fh:
        packed = fh.read(2) == b'\x1f\x8b'
    return gzip.open(path, 'rt') if packed else open(path)


# Fit-Hi-C's merge-filter output (fithic/utils/CombineNearbyInteraction.py:244, 461: the header and each row; the
# CustardPy run_fithic.sh:81-85 <label>_<bin>.merged.gz): chr1 mid1 chr2 mid2 CC p fdr bin1_low bin1_high bin2_low
# bin2_high sumCC StrongConn. mid = the middle of the bin, ((k - 1) bin + k bin) / 2; bin*_low/high = the span of the
# connected component, multiples of the bin.
FITHIC_MERGED = ['chr1', 'mid1', 'chr2', 'mid2']


def _fithic_rows(rows):
    """BEDPE rows of Fit-Hi-C merged rows (split fields): each bin [mid - bin/2, mid + bin/2). The bin is the greatest
    common divisor of 2 x mid and the component spans (every one a multiple of the bin; a component of one bin spans
    (k-1) bin to k bin, whose divisor is the bin itself)."""
    values = [int(round(2 * float(f[1]))) for f in rows] + [int(round(2 * float(f[3]))) for f in rows] + \
        [int(float(x)) for f in rows for x in f[7:11] if len(f) >= 11]
    size = math.gcd(*values)
    if size <= 0:
        raise ValueError('Fit-Hi-C rows: no bin size could be read from the midpoints and spans')
    half = size // 2
    return [(f[0], int(round(float(f[1]))) - half, int(round(float(f[1]))) + half,
             f[2], int(round(float(f[3]))) - half, int(round(float(f[3]))) + half) for f in rows]


def read_bedpe(path):
    """The first six columns of a BEDPE file as chrom1..end2. Lines starting with '#' and header lines (a second field
    that is not an integer) are skipped, so Juicer's merged_loops.bedpe, Mustache's loop table (BIN1_CHR BIN1_START
    BIN1_END BIN2_CHROMOSOME BIN2_START BIN2_END FDR DETECTION_SCALE), a headed table or a plain BEDPE all read. A
    Fit-Hi-C merged list (gzip or not; header chr1 mid1 chr2 mid2 ...) is read as its bins (_fithic_rows)."""
    rows, lines, fithic = [], 0, []
    with _text(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith('#'):
                continue
            lines += 1
            f = line.rstrip('\n').split('\t')
            if len(f) < 6:
                f = line.split()
            if lines == 1 and f[:4] == FITHIC_MERGED:
                fithic = [None]
                continue
            if fithic:
                fithic.append(f)
                continue
            try:
                rows.append((f[0], int(float(f[1])), int(float(f[2])), f[3], int(float(f[4])), int(float(f[5]))))
            except (ValueError, IndexError):
                continue
    if fithic and len(fithic) > 1:
        rows = _fithic_rows(fithic[1:])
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
def _on_arrays(which):
    """Inside: one private function of cooltools 0.7.0 done on arrays, 'expected' its chunk sums (_diagsum_symm) or
    'pileup' its O/E windows (_pileup); the other stays cooltools' own, and another cooltools version runs its own."""
    import cooltools.api.expected as cx
    import cooltools.api.snipping as cs
    module, name, mine = {'expected': (cx, '_diagsum_symm', _diagsum_symm), 'pileup': (cs, '_pileup', _pileup)}[which]
    if cooltools.__version__ != '0.7.0':
        yield
        return
    saved = getattr(module, name)
    setattr(module, name, mine)
    try:
        yield
    finally:
        setattr(module, name, saved)


def cis_expected(clr, view, weight, nproc=1, total=False):
    """cooltools expected_cis (unsmoothed balanced.avg), the values below the weight's ignore_diags set missing; the
    chunk sums by _diagsum_symm above (cooltools 0.7.0 only; another version runs its own). total=True: (table, the
    balanced cis contacts of the view's regions after excluding the ignored diagonals)."""
    with _on_arrays('expected'):
        table = cooltools.expected_cis(clr, view_df=view, clr_weight_name=weight, ignore_diags=0, smooth=False,
                                       aggregate_smoothed=False, intra_only=True, chunksize=10_000_000, nproc=nproc)
    mask = weight_mask(clr, weight)[0]
    table.loc[table.dist < mask, ['balanced.sum', 'balanced.avg']] = np.nan
    return (table, float(table['balanced.sum'].sum())) if total else table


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
    with _on_arrays('pileup'):           # the windows cut on arrays (_pileup)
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


# below 4 kb bins: cooltools' finest donut (7, 4 bins) kept in bins, a library convention (no tool recommends one there)
DONUT_LIBRARY = (7, 4)


def donut_size(binsize, given=None):
    """(w, p, where from) of the donut around a centre (cooltools get_kernel(w, p, 'donut'), in bins): `given` [w, p]
    (donut_size=); else the size cooltools recommends for 4-28 kb bins (the HiCCUPS donut); below 4 kb the library's
    convention (DONUT_LIBRARY); None above 28 kb."""
    if given not in (None, '', []):
        if not (isinstance(given, (list, tuple)) and len(given) == 2):
            raise ValueError(f'donut_size is [w, p] in bins (the ring\'s half side and its inner half side), got {given!r}')
        w, p = (int(x) for x in given)
        if not 0 < p < w:
            raise ValueError(f'donut_size [w, p] needs 0 < p < w (bins), got {given!r}')
        return w, p, 'given (donut_size)'
    if binsize < 4000:
        return (*DONUT_LIBRARY, 'library convention below 4 kb bins: cooltools recommends no donut there and HiCCUPS '
                                'sizes stop at 5 kb, so cooltools\' finest size is kept in bins; not a size any tool '
                                'recommends for these bins')
    for top, w, p in DONUT_SIZES:
        if binsize <= top:
            return w, p, 'cooltools recommend_kernels for this bin size (the HiCCUPS donut)'
    return None


def donut_facts(size, ring_size, what):
    """facts donut of a ring donut_size gave, used at `what`: its bins, its reach in kb and where it is from."""
    w, p, origin = ring_size
    return {'w': int(w), 'p': int(p), 'outer_kb': w * size / 1000, 'inner_kb': p * size / 1000, 'from': origin,
            'center_over_donut': f'center_oe over the summed O / summed E of the donut (cooltools get_kernel) {what}; '
                                 'the ratio changes with the ring\'s width, so it is compared on one ring only'}


def donut_empty(size, ring_size, flank):
    """Why center_over_donut is empty: no ring for the bin size, or a window narrower than the ring."""
    return (f'no donut at {size:,} bp bins (cooltools recommends one up to 28 kb bins); give donut_size=[w, p]'
            if ring_size is None else
            f'the window (flank {flank:,} bp) is narrower than the donut ({ring_size[0]} bins a side)')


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
    total = balanced_total(clr, p['chroms'], weight, 'cis', ignore_diags=mask) if p.get('scaled_total') else None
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
    """The balancing factor of each loop's two anchor bins, (loops, 2), as the pixels are balanced (_hic.weight_factors:
    a divisive KR or VC column inverted); a bin balancing left out is NaN."""
    w = weight_factors(clr, weight)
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
    # per loop, the donut around the centre (donut_size: given, cooltools' size for the bin, the library's below 4 kb;
    # none above 28 kb bins or when the window is narrower than the donut)
    ring_size = donut_size(size, p.get('donut_size'))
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
             'donut': (donut_facts(size, ring_size, 'at the same loops') if ring is not None else
                       {'center_over_donut': 'empty: ' + donut_empty(size, ring_size, p['flank'])})}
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


FLANK = 100_000          # flank=auto: +-100 kb rounded up to a multiple of the bin


def flank_of(value, size, center_window, facts):
    """The pileup window's flank in bp, the one check of every pileup measure (loop_strength, loop_anchor_pair_contacts,
    site_pair_contacts): auto is FLANK rounded up to a multiple of the bin, its value on the Choices line
    (facts['choices']['flank']); a number is the caller's, a whole number of bp and a multiple of the bin (the refusal
    names the two nearest). center_window must be odd and inside the window."""
    if value == 'auto':
        flank = -(-FLANK // size) * size
        facts.setdefault('choices', {})['flank'] = {
            'value': 'auto', 'chosen': {f'{flank:,} bp': 1}, 'of': 1, 'unit': 'call',
            'means': f'{FLANK:,} bp rounded up to a multiple of the {size:,} bp bin: {flank // size} bin(s) each side of '
                     'the centre pixel; give flank=<bp> (a multiple of the bin) for another window'}
    else:
        number = float(value)
        if not number.is_integer():
            raise ValueError(f'flank ({value}) must be a whole number of bp, a multiple of the bin size ({size:,})')
        flank = int(number)
        if flank % size:
            near = [v for v in (flank // size * size, (flank // size + 1) * size) if v > 0]
            raise ValueError(f'flank ({flank:,}) must be a multiple of the bin size ({size:,}): the nearest are '
                             + ' and '.join(f'{v:,}' for v in near))
    if center_window % 2 != 1 or not 0 < center_window <= 2 * (flank // size) + 1:
        raise ValueError(f'center_window ({center_window}) must be odd and inside the window (at most '
                         f'{2 * (flank // size) + 1} bins at flank {flank:,})')
    return flank


def same_bins(maps):
    sizes = {cooler.Cooler(m['path']).binsize for m in maps}
    if len(sizes) != 1:
        raise ValueError(f'the maps have different bin sizes {sorted(sizes)}; give maps at one resolution')
    return sizes.pop()


# ------------------------------------------------------------------------------------- loop calls, sets, matching
# Exact-coordinate deduplication, matching two loop lists (the sum of the anchor widths; Juicer CompareLists' 10 kb
# for 5 kb calls), the seed rule that unites near calls, and the length statistics and resolution mix of a loop set. The loop_domains corner rule (Rao 2014) lives in
# _domains.corner_pairs, shared by arrowhead_domains and reference_loops.

PAIR_BLOCK = 2_000_000    # candidate pairs held at once in loop_pairs


def loop_inputs(job, key):
    """[(label, group, path)] of the loop-set input `key` of a job: a list [{label, path, group}] (a per-sample result
    bound to a group measure), a dict {name: path} (a name that is a registered sample takes its condition from the
    job's input_groups; any other name is its own condition), or one path."""
    spec, groups = job['inputs'][key], (job.get('input_groups') or {}).get(key)
    if isinstance(spec, list):
        return [(str(x['label']), x.get('group'), x['path']) for x in spec]
    if isinstance(spec, dict):
        return [(str(k), str((groups or {}).get(k, k)), v) for k, v in spec.items()]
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


def match_options(tolerance_bp=None):
    """The matching rule of match_tolerance_bp: None or 'auto' (default) = the sum of the two anchor widths, each anchor
    on its own (loop_pairs); a number = that tolerance in bp at all four ends."""
    return None if tolerance_bp in (None, 'auto') else int(tolerance_bp)


def match_text(tolerance_bp):
    """The rule in words, for facts and Choices."""
    if tolerance_bp is None:
        return ('sum of the anchor widths: both ends of the left anchors within the sum of the two left-anchor widths, '
                'both ends of the right anchors within the sum of the two right-anchor widths (5 kb against 5 kb: '
                "10 kb, Juicer CompareLists' default; 25 kb against 25 kb: 50 kb)")
    return f'all four ends within {int(tolerance_bp):,} bp (given)'


def match_choice(widths, n_lists, unit='loop lists'):
    """facts.choices.match_tolerance_bp of the default rule: the anchor widths the lists hold and the tolerances they
    give (the Choices line of a measure that matches loop lists)."""
    span = (f'{2 * min(widths):,}' + (f'-{2 * max(widths):,}' if len(widths) > 1 else '')) if widths else 'none'
    shown = ', '.join(f'{w:,}' for w in widths) or 'none'
    return {'value': 'auto', 'chosen': {f'sum of anchor widths (anchors {shown} bp; tolerance {span} bp)': n_lists},
            'of': n_lists, 'unit': unit,
            'means': match_text(None) + '; give match_tolerance_bp=<bp> for one tolerance at all four ends'}


def loop_pairs(reference, query, tolerance_bp=None):
    """Index pairs (i of reference, j of query), rows sorted by (i, j), with `distance` (the largest of the four end
    offsets): same chrom1 and chrom2 and, by default, both ends of the left anchors within the sum of the two left-anchor
    widths and both ends of the right anchors within the sum of the two right-anchor widths (inclusive); a number
    `tolerance_bp`: all four ends within it. The candidates come from a window on start1 at the largest tolerance."""
    codes = [pd.factorize(pd.concat([reference[c], query[c]], ignore_index=True), use_na_sentinel=False)[0]
             for c in ('chrom1', 'chrom2')]
    group = codes[0] * (codes[1].max() + 1 if len(codes[1]) else 1) + codes[1]
    r_group, q_group = group[:len(reference)], group[len(reference):]
    r = {c: reference[c].to_numpy(np.int64) for c in ('start1', 'end1', 'start2', 'end2')}
    q = {c: query[c].to_numpy(np.int64) for c in ('start1', 'end1', 'start2', 'end2')}
    if tolerance_bp is None:
        r_w = [r['end1'] - r['start1'], r['end2'] - r['start2']]
        q_w = [q['end1'] - q['start1'], q['end2'] - q['start2']]
        window = int(r_w[0].max(initial=0) + q_w[0].max(initial=0))
    else:
        window = int(tolerance_bp)
    found = []
    for g in np.intersect1d(np.unique(r_group), np.unique(q_group)):
        r_ids, q_ids = np.flatnonzero(r_group == g), np.flatnonzero(q_group == g)
        q_ids = q_ids[np.argsort(q['start1'][q_ids], kind='stable')]
        sorted_start1 = q['start1'][q_ids]
        low = np.searchsorted(sorted_start1, r['start1'][r_ids] - window, side='left')
        high = np.searchsorted(sorted_start1, r['start1'][r_ids] + window, side='right')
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
            near = np.ones(len(i), bool)
            distance = np.zeros(len(i), np.int64)
            for side, ends in enumerate((('start1', 'end1'), ('start2', 'end2'))):
                tol = r_w[side][i] + q_w[side][j] if tolerance_bp is None else window
                for c in ends:
                    d = np.abs(r[c][i] - q[c][j])
                    near &= d <= tol
                    distance = np.maximum(distance, d)
            found.append((i[near], j[near], distance[near]))
    if not found:
        return pd.DataFrame({'i': np.zeros(0, np.int64), 'j': np.zeros(0, np.int64), 'distance': np.zeros(0, np.int64)})
    i, j, distance = (np.concatenate(part) for part in zip(*found))
    order = np.lexsort((j, i))
    return pd.DataFrame({'i': i[order].astype(np.int64), 'j': j[order].astype(np.int64), 'distance': distance[order]})


def seed_clusters(loops, support, tolerance_bp=None):
    """Each loop's seed (its row number; a seed is its own): the finest loop first (the smallest sum of its two anchor
    widths; at equal width the one more sets called, then by coordinate) is a seed and absorbs the loops not yet
    absorbed that match it under the rule (loop_pairs); then the next loop not yet absorbed. Near calls are not
    transitive, so a chain of neighbours is not merged into one loop through its middle (Rao 2014 HiCCUPS merges a
    coarser call into a finer one near it the same way)."""
    if not len(loops):
        return np.zeros(0, np.int64)
    pairs = loop_pairs(loops, loops, tolerance_bp)
    starts = np.searchsorted(pairs.i.to_numpy(), np.arange(len(loops) + 1))
    partners = pairs.j.to_numpy()
    width = (loops.end1 - loops.start1).to_numpy() + (loops.end2 - loops.start2).to_numpy()
    order = np.lexsort((loops.end2.to_numpy(), loops.start2.to_numpy(), loops.end1.to_numpy(),
                        loops.start1.to_numpy(), pd.factorize(loops.chrom1.astype(str), sort=True)[0],
                        -np.asarray(support), width))
    seed = np.full(len(loops), -1, np.int64)
    for i in order:
        if seed[i] >= 0:
            continue
        seed[i] = i
        near = partners[starts[i]:starts[i + 1]]
        seed[near[seed[near] < 0]] = i
    return seed


def union(lists, tolerance_bp=None):
    """One loop per seed over the given (caller, calls) pairs (seed_clusters): the seed's coordinates, the callers of
    its members (samples, first appearance order; n_sets their number) and the maps they were selected on
    (selected_on); the rows in the order of their seeds' first appearance. reference_loops unites its lists with it,
    loop_calls the dots layers of one map."""
    parts = [f[BEDPE + ['selected_on']].assign(_caller=caller) for caller, f in lists if len(f)]
    if not parts:
        return pd.DataFrame(columns=BEDPE + ['n_sets', 'samples', 'selected_on'])
    rows = pd.concat(parts, ignore_index=True)
    distinct = rows.groupby(BEDPE, sort=False)
    coords = distinct['_caller'].agg(list).rename('callers').reset_index()
    coords['selected'] = distinct['selected_on'].agg(list).to_numpy()
    coords['seed'] = seed_clusters(coords, coords.callers.map(lambda c: len(set(c))).to_numpy(), tolerance_bp)
    grouped = coords.groupby('seed', sort=False)
    callers = grouped.callers.agg(lambda s: list(dict.fromkeys(c for x in s for c in x)))
    out = coords.loc[callers.index, BEDPE].reset_index(drop=True)
    out['n_sets'] = [len(c) for c in callers]
    out['samples'] = [','.join(c) for c in callers]
    out['selected_on'] = [join(*(v for x in s for v in x)) for s in grouped.selected.agg(list).loc[callers.index]]
    return out


def matched_mask(reference, query, tolerance_bp=None):
    """Per loop of reference: some loop of query matches it (loop_pairs)."""
    if not len(reference) or not len(query):
        return np.zeros(len(reference), dtype=bool)
    return np.isin(np.arange(len(reference)), loop_pairs(reference, query, tolerance_bp)['i'].to_numpy())


def read_calls(path):
    """A loop table written by loop_calls (or any BEDPE): the six coordinates, cis rows; other columns kept."""
    with _text(path) as handle:
        first = handle.readline()
    if first.startswith('chrom1\t') or first.startswith('feature_id\t'):
        frame = pd.read_csv(path, sep='\t')
        frame[['chrom1', 'chrom2']] = frame[['chrom1', 'chrom2']].astype(str)
        for c in ('start1', 'end1', 'start2', 'end2'):
            frame[c] = frame[c].astype(np.int64)
        return frame
    return read_bedpe(path)


# ------------------------------------------------------------------------------------- calling one map
# loop_calls calls each sample's map, or each condition's pooled map (pool full_depth / equal_depth), with it.

# cooltools 0.7.0 dots builds its default kernels for 4-28 kb bins only (api.dotfinder.recommend_kernels)
DOTS_BINS = (4_000, 28_000)
# the way out when dots cannot see a map's loops (the layer refusal, and loop_calls' few-calls problem)
SHORT_LOOPS = ('dots calls no loop whose anchors are closer than (2w+2) bins, w the kernel half-width cooltools picks '
               'for the bin size (120 kb at 10 kb, 200 kb at 25 kb): on a map whose loops are shorter than that (loops '
               'of a few kb, as in yeast Micro-C) it calls almost none; give caller=hiccups with hiccups_resolutions '
               'at the map\'s fine layers and resolution= the finest of them.')

DOTS_COLUMNS = ['count', 'la_exp.donut.value', 'la_exp.vertical.value', 'la_exp.horizontal.value',
                'la_exp.lowleft.value', 'la_exp.donut.qval', 'la_exp.vertical.qval', 'la_exp.horizontal.qval',
                'la_exp.lowleft.qval', 'region']


def hic_normalizations(path, resolution):
    import hictkpy
    return list(hictkpy.MultiResFile(str(path))[int(resolution)].avail_normalizations())


def drawn_map(uri):
    """True for a map hicrun drew to equal depth (a map_draw job's drawn.cool; hicrun passes no other marker)."""
    return '/jobs/map_draw/' in str(uri).split('::')[0]


def _hiccups_route(job, p, uri, clr, chroms, work, log, hic=None):
    tmp = work
    res = sorted(int(r) for r in p['hiccups_resolutions'])
    threads = max(1, int(job.get('nproc', 1)))
    gpu = job.get('backend') == 'cuda'
    facts = {'caller': 'HiCCUPS', 'tool': f'juicer_tools 1.22.01 hiccups{"" if gpu else " --cpu"} (CustardPy 3.6.1 image)',
             'resolutions': res, 'threads': threads, 'backend': 'cuda' if gpu else 'cpu',
             **({'gpu': job.get('gpu')} if gpu else {})}
    notes = []
    if hic and drawn_map(uri):
        # an equal-depth branch: the map is a drawn cooler (map_draw), the .hic is the full-depth file; calling on the
        # .hic would repeat the full-depth calls under the equal-depth label
        notes.append('equal-depth branch: called on the drawn cooler (Juicer pre route), not on the full-depth .hic')
        facts['hic_file_ignored'] = 'equal-depth draw'
        hic = None
        check_layer(p, clr.binsize)
    norm = p['normalization']
    if hic:
        have = hic_normalizations(hic, res[0])
        if norm == 'auto':
            norm = 'SCALE' if 'SCALE' in have else 'KR' if 'KR' in have else None
            if norm is None:
                raise ValueError(f'the .hic {hic} holds neither SCALE nor KR (it has {have}); give normalization=')
        elif norm not in have:
            raise ValueError(f'the .hic {hic} has no {norm} vector (it has {have})')
        import hictkpy
        names = list(hictkpy.MultiResFile(str(hic))[res[0]].chromosomes())
        mapping = name_map(chroms, names)
        wanted = [mapping[c] for c in chroms if c in mapping] if p['chroms'] not in (None, 'all') else []
        rows, gaps, more, command = _hiccups.call(hic, tmp / 'hiccups', tmp, res, norm, wanted, threads, log, gpu=gpu)
        facts.update(input='the sample\'s own .hic', hic=str(hic), normalization=norm, command=command)
    else:
        norm = 'SCALE' if norm == 'auto' else norm     # the route calibrated against the lab's .hic calls
        hic_path, plan, gaps, more = _hiccups.prepare_cooler(uri, tmp, res, norm, log)
        wanted = chroms if p['chroms'] not in (None, 'all') else []
        rows, gaps2, more2, command = _hiccups.call(hic_path, tmp / 'hiccups', tmp, res, norm, wanted, threads, log,
                                                    plan=plan, gpu=gpu)
        known = {(g['chrom'], g['resolution']) for g in gaps}
        gaps += [g for g in gaps2 if (g['chrom'], g['resolution']) not in known]
        more += more2
        facts.update(input=f'raw cis pixels of the {res[0]} bp cooler layer, Juicer pre -d -k {norm} -r '
                           f'{",".join(map(str, res))}', normalization=norm, command=command,
                     java_heap_gb=plan['heap_gb'], java_heap_need_gb=plan['need_gb'], cis_pixels=plan['cis_pixels'])
        hic_path.unlink()
    notes += more
    loops = pd.DataFrame(rows)
    if not len(loops):
        loops = pd.DataFrame(columns=BEDPE)
    for c in ('start1', 'end1', 'start2', 'end2'):
        loops[c] = loops[c].astype(np.int64)
    extra = [c for c in loops.columns if c not in BEDPE]
    for c in extra:
        loops[c] = pd.to_numeric(loops[c], errors='coerce')
    if gaps:
        facts['not_called'] = gaps
        for g in gaps:
            notes.append(f'no loops called on {g["chrom"] or "every chromosome"} at {_hiccups.kb(g["resolution"])}: '
                         f'{g["because"]}')
    return loops, facts, notes


def check_layer(p, binsize, hic=None):
    """Refuse a layer the caller cannot call, before a map is pooled or an expected computed."""
    if p['caller'] not in ('dots', 'hiccups'):
        raise ValueError(f"caller is 'hiccups' or 'dots', got {p['caller']!r}")
    ways = ('give a loop list instead (reference_loops calls={name: BEDPE}, loop_strength loops=: a registered or '
            "published list)")
    if p['caller'] == 'dots' and not DOTS_BINS[0] <= int(binsize) <= DOTS_BINS[1]:
        raise ValueError(f'caller dots calls maps of {DOTS_BINS[0] // 1000}-{DOTS_BINS[1] // 1000} kb bins (cooltools '
                         f'0.7.0 builds its kernels for those only); the map is at {binsize} bp. Give dots_resolutions= '
                         f'layers of {DOTS_BINS[0] // 1000}-{DOTS_BINS[1] // 1000} kb when the samples have them; '
                         f'{SHORT_LOOPS} Or ' + ways)
    if p['caller'] == 'hiccups' and not hic and int(binsize) != min(int(r) for r in p['hiccups_resolutions']):
        res = min(int(r) for r in p['hiccups_resolutions'])
        raise ValueError(f'caller hiccups on a cooler reads the raw counts of the {res} bp layer (the finest of '
                         f'hiccups_resolutions; Juicer pre makes the coarser ones from it); the map is at {binsize} bp: '
                         f'give resolution={res}, or caller=dots, or ' + ways)


def _dots_route(job, p, clr, chroms):
    import cooltools
    # one bin at least: at 25 kb the 20 kb default joins no neighbouring pixel (11 % more calls on one 25 kb map)
    radius = max(int(p['clustering_radius']), int(clr.binsize))
    view = view_of(clr, chroms, _hic.arms_view(clr, job['references'].get('arms'), chroms, 'arms')
                   if p['view'] == 'arms' else None)
    expected = cis_expected(clr, view, p['weight'], nproc=int(job.get('nproc', 1)))
    view_a, expected_a = aliased(view, expected)
    raw = cooltools.dots(clr, expected=expected_a, expected_value_col='balanced.avg', clr_weight_name=p['weight'],
                         view_df=view_a, max_loci_separation=int(p['max_loci_separation']),
                         max_nans_tolerated=int(p['max_nans_tolerated']), n_lambda_bins=int(p['n_lambda_bins']),
                         lambda_bin_fdr=float(p['lambda_bin_fdr']), clustering_radius=radius,
                         nproc=int(job.get('nproc', 1)))
    raw = raw.loc[raw.chrom1.eq(raw.chrom2) & raw.chrom1.isin(chroms)].reset_index(drop=True)
    keep = [c for c in DOTS_COLUMNS if c in raw.columns and c != 'region']
    loops = raw[BEDPE + keep].copy()
    facts = {'caller': 'cooltools dots', 'tool': f'cooltools {cooltools.__version__} dots', 'resolution': int(clr.binsize),
             'view': p['view'], 'weight': p['weight'],
             'expected': 'cooltools expected_cis per region, unsmoothed balanced.avg, masked below the weight\'s ignore_diags',
             'dots_parameters': {**{k: p[k] for k in ('lambda_bin_fdr', 'max_loci_separation', 'n_lambda_bins',
                                                      'max_nans_tolerated')}, 'clustering_radius': radius}}
    return loops, facts, []


def call_map(job, p, uri, chroms, work, log, hic=None):
    """(loops, facts, notes) of one map called by p['caller']: 'hiccups' (Juicer Tools 1.22.01 HiCCUPS, merged
    5/10/25 kb, _hiccups: on `hic`, the map's own .hic with its stored vector, else on the cooler `uri` through Juicer
    pre; on the GPU when the job has a CUDA device) or 'dots' (cooltools 0.7.0 dots at the cooler's resolution on its
    own unsmoothed per-chromosome expected). `work`: a folder of its own for the caller's files. The loops are the cis
    calls under the map's chromosome names, identical coordinates once."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    clr = cooler.Cooler(uri)
    check_layer(p, clr.binsize, hic)
    if p['caller'] == 'hiccups':
        loops, facts, notes = _hiccups_route(job, p, uri, clr, chroms, work, log, hic)
    else:
        loops, facts, notes = _dots_route(job, p, clr, chroms)
    loops = loops.loc[loops.chrom1.astype(str).eq(loops.chrom2.astype(str))].reset_index(drop=True)
    loops, n_unknown, _ = spelled(loops, clr)     # the .hic may spell chromosomes '1' where the map has 'chr1'
    if n_unknown:
        notes.append(f'{n_unknown} calls on chromosomes the map does not have were left out')
    n_called = len(loops)
    loops = loops.drop_duplicates(BEDPE).reset_index(drop=True)
    facts.update(n_called=int(n_called), n_duplicate_coordinates=int(n_called - len(loops)),
                 deduplication='identical BEDPE coordinates count once; nothing else is merged')
    return loops, facts, notes
