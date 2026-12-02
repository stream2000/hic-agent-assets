"""Loop family helpers: fixed loop sets and their O/E pileups on several maps (loop_strength, loop_anchor_pair_contacts).

Functions:

- expected: cooltools 0.7.0 expected_cis per chromosome (view = whole chromosomes, or arms), unsmoothed balanced.avg,
  values below the weight's ignore_diags set missing;
- pileup: cooltools.pileup of each map's balanced O/E at the loops (BEDPE windows, +-flank), the near-diagonal mask the
  weight's ignore_diags (2 when it records none), view names aliased (cooltools 0.7.0 reads a two-character name as
  a pair of regions); cooltools.pileup is called once per chromosome and map (cutting the windows from per-tile
  O/E gives the same bytes);
- common support 'center': a loop counts only where its center_window^2 centre is finite in every map, equal weight
  per loop; the aggregate pileup uses the pixels finite in every map at those loops;
- shifted controls (coolpup.py 1.1.0 _control_regions): each loop copied n times, both anchors moved by one random
  distance in [min_shift, max_shift) with a random sign (numpy RandomState draws, as coolpup.py);
- donut (HiCCUPS; cooltools 0.7.0 dotfinder kernels) and Juicer APA P2LL backgrounds; equal-total scaled contacts
  (GENOVA scaling);
- loop-anchor pairs (van Ruiten et al. 2022 extended loops)."""
import hashlib
import logging
import warnings
from bisect import bisect_left, bisect_right
from multiprocessing import get_context

import cooler
import cooltools
import numpy as np
import pandas as pd

# cooltools pileup logs 'fallback to serial implementation' and pandas FutureWarnings once per chromosome and map
# (about 900 lines per call), which hid the job's own lines in log.txt; the pileup itself is unchanged
logging.getLogger().setLevel(logging.WARNING)
warnings.filterwarnings('ignore', category=FutureWarning)

from _hic import name_map, select_chroms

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


def distance_filter(anchors, size, chroms, min_bp, max_bp):
    """(kept loops, filter facts): cis loops on the analysed chromosomes whose anchor-midpoint separation is in range.
    min_bp None = Juicer APA's -n 30: the midpoint separation rounded to bins, at least 30; max_bp None = no limit."""
    distance = ((anchors.start2 + anchors.end2 - anchors.start1 - anchors.end1) / 2).abs()
    cis = anchors.chrom1.eq(anchors.chrom2)
    analysed = anchors.chrom1.isin(chroms)
    if min_bp is None:
        mid1 = (anchors.start1 + anchors.end1) // 2
        mid2 = (anchors.start2 + anchors.end2) // 2
        shorter = ((mid2 - mid1).abs() / size).round() < APA_MIN_DISTANCE
    else:
        shorter = distance < min_bp
    longer = (distance > max_bp) if max_bp is not None else pd.Series(False, index=anchors.index)
    eligible = cis & analysed
    low = f'{APA_MIN_DISTANCE} bins (rounded midpoint separation)' if min_bp is None else f'{int(min_bp):,} bp'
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


def cis_expected(clr, view, weight, nproc=1):
    """cooltools expected_cis (unsmoothed balanced.avg), the values below the weight's ignore_diags set missing."""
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
    stack = cooltools.pileup(clr, frame[BEDPE], view_df=view_a, expected_df=expected_a, flank=flank, min_diag=min_diag,
                             clr_weight_name=weight, expected_value_col=column, nproc=1)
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


def donut_mask(width, w, p):
    """cooltools.lib.numutils.get_kernel(w, p, 'donut') at the centre of a width x width window (bool)."""
    y, x = np.ogrid[-(width // 2):width // 2 + 1, -(width // 2):width // 2 + 1]
    inside = (np.abs(x) <= w) & (np.abs(y) <= w)
    inner = (np.abs(x) <= p) & (np.abs(y) <= p)
    return inside & ~inner & (x != 0) & (y != 0)


def donut_oe(stacks, expected, w, p):
    """Per loop: sum O / sum E over the donut's finite pixels (O = O/E x E); NaN without one."""
    mask = donut_mask(stacks.shape[-1], w, p)
    finite = np.isfinite(stacks) & np.isfinite(expected) & mask
    observed = np.where(finite, stacks * expected, 0).sum(axis=(-2, -1))
    background = np.where(finite, expected, 0).sum(axis=(-2, -1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(background > 0, observed / background, np.nan)


def apa_corner(binsize):
    return APA_CORNER.get(binsize, 6)


def p2ll(summed, corner):
    """Juicer APARegionStatistics peak2LL of one summed APA matrix: central pixel / mean of the lower-left box."""
    n = summed.shape[0]
    mean = summed[n - corner:, :corner].mean()
    return float(summed[n // 2, n // 2] / mean) if mean > 0 else np.nan


CIS_TOTAL_ROWS = 20_000_000     # pixels read per step for the cis total (memory only)


def balanced_cis_total(clr, chroms, weight):
    """The map's total balanced cis contacts: finite balanced pixels of each analysed chromosome's cis block (upper
    triangle with the diagonal), summed: the denominator of the equal-total scaling. The chromosome's pixel rows are
    read in steps (the pixels with bin1 on it, bin2 on it too), count x weight1 x weight2 as cooler balances them."""
    w = clr.bins()[weight][:].to_numpy(dtype=float)
    with clr.open('r') as handle:
        offsets = handle['indexes/bin1_offset'][:]
    total = 0.0
    for chrom in chroms:
        lo, hi = clr.extent(chrom)
        start, stop = int(offsets[lo]), int(offsets[hi])
        for a in range(start, stop, CIS_TOTAL_ROWS):
            px = clr.pixels()[a:min(stop, a + CIS_TOTAL_ROWS)]
            b1, b2 = px['bin1_id'].to_numpy(), px['bin2_id'].to_numpy()
            cis = b2 < hi
            value = px['count'].to_numpy(dtype=float)[cis] * w[b1[cis]] * w[b2[cis]]
            total += float(value[np.isfinite(value)].sum())
    return total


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
    """Everything one map contributes that does not depend on the other maps: the O/E stacks at the loops, the centres
    of the shifted controls, the expected (for donut and scaled readings), the summed observed APA matrix."""
    uri, anchors, controls, p, arms = task
    clr = cooler.Cooler(uri)
    view = view_of(clr, p['chroms'], arms)
    expected = cis_expected(clr, view, p['weight'])
    view_a, expected_a = aliased(view, expected)
    mask, mask_source = weight_mask(clr, p['weight'], p.get('min_diag'))
    flank, col, weight = p['flank'], p['expected_value_col'], p['weight']
    size = clr.binsize
    width = 2 * (flank // size) + 1
    middle, half = width // 2, p['center_window'] // 2
    c = slice(middle - half, middle + half + 1)
    stacks = np.full((len(anchors), width, width), np.nan)
    for chrom, idx in anchors.groupby('chrom1', sort=False).indices.items():
        stacks[idx] = oe_stack(clr, anchors.iloc[idx], view_a, expected_a, flank, mask, weight, col)
    ctrl = None
    if controls is not None and len(controls):
        ctrl = np.full((len(controls), p['center_window'], p['center_window']), np.nan)
        for chrom, idx in controls.groupby('chrom1', sort=False).indices.items():
            ctrl[idx] = oe_stack(clr, controls.iloc[idx], view_a, expected_a, flank, mask, weight, col)[:, c, c]
    apa = None
    if p.get('p2ll'):
        apart = ((anchors.start2 + anchors.end2 - anchors.start1 - anchors.end1) / 2 / size).round()
        chosen = anchors.loc[apart.ge(APA_MIN_DISTANCE).to_numpy()].reset_index(drop=True)
        apa = np.zeros((2 * APA_WINDOW + 1,) * 2)
        for chrom, idx in chosen.groupby('chrom1', sort=False).indices.items():
            apa += np.nan_to_num(observed_stack(clr, chosen.iloc[idx], view_a, APA_WINDOW * size, mask, weight),
                                 nan=0.0).sum(axis=0)
        apa = (apa, int(len(chosen)))
    total = balanced_cis_total(clr, p['chroms'], weight) if p.get('scaled_total') else None
    return dict(stacks=stacks, controls=ctrl, expected=expected, view=view, apa=apa, cis_total=total,
                mask=mask, mask_source=mask_source)


def set_reading(values, ids):
    """{sample: n, center_oe, center_oe_pixel, center_pixel_over_ring, center_over_donut} of every map over the loops
    `ids` in the common support (centre finite in every map), summed as joint_pileup's summary sums them: observed over
    expected at the centre pixels (the 3 x 3 window, the single centre pixel, its 8 neighbours; the donut over the loops
    whose donut is finite in every map)."""
    sub = values[values.feature_id.isin(set(ids))]
    piv = sub.pivot_table(index='feature_id', columns='sample', values='center_oe', aggfunc='first')
    support = piv.index[piv.notna().all(axis=1)]
    donut = pd.Index([])
    if 'donut_oe' in sub:
        dpiv = sub.pivot_table(index='feature_id', columns='sample', values='donut_oe', aggfunc='first')
        donut = dpiv.index[dpiv.notna().all(axis=1)].intersection(support)

    def ratio(g, o, e):
        if o not in g or not len(g):
            return np.nan
        den = g[e].sum()
        return float(g[o].sum() / den) if den > 0 else np.nan

    out = {}
    for smp, g in sub.groupby('sample', sort=False):
        g = g.set_index('feature_id')
        k = g.loc[g.index.intersection(support)]
        row = dict(n=int(len(k)), center_oe=ratio(k, 'center_obs', 'center_exp'),
                   center_oe_pixel=ratio(k, 'pixel_obs', 'pixel_exp'), center_pixel_over_ring=np.nan,
                   center_over_donut=np.nan)
        ring = ratio(k, 'ring_obs', 'ring_exp')
        if np.isfinite(row['center_oe_pixel']) and np.isfinite(ring) and ring > 0:
            row['center_pixel_over_ring'] = row['center_oe_pixel'] / ring
        d = g.loc[g.index.intersection(donut)]
        dd = ratio(d, 'donut_obs', 'donut_exp')
        if len(d) and np.isfinite(dd) and dd > 0:
            row['center_over_donut'] = ratio(d, 'center_obs', 'center_exp') / dd
        out[smp] = row
    return out


def _span(values):
    lo, hi = min(values), max(values)
    return f'{lo:.2f}' if round(lo, 2) == round(hi, 2) else f'{lo:.2f} to {hi:.2f}'


def window_criterion(rows, by_class=None):
    """The sentence for the Result's main section that says what the 3 x 3 centre (center_oe) and the single centre
    pixel (center_oe_pixel) read on these maps, from each map's centre pixel over its 8 neighbours; with classes
    (by_class: by_set rows of the named classes) also the classes where the pixel is below its neighbours in some map.
    None without a centre window wider than one pixel."""
    ratio = {r['sample']: r.get('center_pixel_over_ring') for r in rows}
    ratio = {k: v for k, v in ratio.items() if v is not None and np.isfinite(v)}
    if not ratio:
        return None
    below = sorted((k for k, v in ratio.items() if v < 1), key=ratio.get)
    classes = []
    if by_class is not None and 'center_pixel_over_ring' in by_class:
        for c, g in by_class.groupby('loop_set', sort=False):
            low = g[g.center_pixel_over_ring < 1].sort_values('center_pixel_over_ring')
            if len(low):
                classes.append(f'{c} (' + ', '.join(f'{r.sample} {r.center_pixel_over_ring:.2f}'
                                                    for r in low.head(4).itertuples())
                               + (f' and {len(low) - 4} more' if len(low) > 4 else '') + ')')
    tail = ''
    if classes:
        tail = ('; by class, the pixel is below its 8 neighbours for ' + '; '.join(classes[:6])
                + (f' and {len(classes) - 6} more classes' if len(classes) > 6 else '')
                + ': for those classes the two windows read different things, report both')
    if not below:
        return (f'the centre pixel is the aggregate\'s peak in every map ({_span(ratio.values())}): center_oe_pixel and '
                f'center_oe (3 x 3) read one dot; name the window with each number' + tail + '.')
    names = ', '.join(f'{k} {ratio[k]:.2f}' for k in below[:6]) + (f' and {len(below) - 6} more' if len(below) > 6 else '')
    if len(below) == len(ratio):
        return (f'the centre pixel is below its 8 neighbours in every map ({names}): the contacts sit beside the called '
                'pixel, not at it, so center_oe_pixel reads a point beside the focus and center_oe (3 x 3) the loop '
                'within one bin of it. Read center_oe' + tail + '.')
    return (f'in {len(below)} of {len(ratio)} maps the centre pixel is below its 8 neighbours ({names}): there the '
            'contacts sit beside the called pixel, not at it, so the two read different things. center_oe_pixel asks '
            'whether the called loop point changed, center_oe (3 x 3) whether the loop within one bin of it did; a '
            'difference between these maps and the others mixes strength with where the contacts sit. Report both, '
            'each with its window' + tail + '.')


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
    measured loops (BEDPE + feature_id); p: chroms, weight, flank, center_window, min_diag, expected_value_col,
    shift_controls, min_shift, max_shift, shift_seed, donut (bool), p2ll (bool), scaled_total (number or None).
    Returns (summary rows, per-loop value frame, cells frame, facts)."""
    n_shifts = int(p.get('shift_controls') or 0)
    controls, owner = (shifted_controls(anchors, n_shifts, p['min_shift'], p['max_shift'], p['shift_seed'])
                       if n_shifts and len(anchors) else (None, None))
    tasks = [(m['path'], anchors, controls, p, arms) for m in maps]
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
    with np.errstate(invalid='ignore', divide='ignore'):
        centre = np.where(keep[None, :], central.mean(axis=(2, 3)), np.nan)        # (maps, loops)
    n_valid = np.where(keep, cw * cw, 0)
    sums = np.where(joint[None], S, 0).sum(axis=1)
    counts = np.broadcast_to(joint.sum(axis=0), sums.shape)
    ctrl_mean = ctrl_valid = None
    if controls is not None:
        C = np.stack([x['controls'] for x in parts])              # (maps, controls, cw, cw)
        ckeep = np.isfinite(C).all(axis=0).all(axis=(1, 2))
        num = np.where(ckeep[None, :, None, None], C, 0).sum(axis=(2, 3))
        nval = np.where(ckeep, cw * cw, 0)
        ctrl_sum = np.zeros((len(maps), len(anchors)))
        ctrl_valid = np.zeros(len(anchors), dtype=np.int64)
        for i in range(len(maps)):
            np.add.at(ctrl_sum[i], owner, num[i])
        np.add.at(ctrl_valid, owner, nval)
        with np.errstate(invalid='ignore', divide='ignore'):
            ctrl_mean = ctrl_sum / ctrl_valid
        ctrl_eligible = int(ckeep.sum())
    donut = donut_size(size) if p.get('donut') else None
    if donut and donut[0] > width // 2:
        donut = None
    col = p['expected_value_col']
    # the aggregate (Juicer APA / coolpup.py --not_ooe): balanced observed and expected summed over the loops and
    # pixels, then divided; observed = O/E x E at the pixels cooltools.pileup cut
    n_loops = len(anchors)
    centre_obs = np.full((len(maps), n_loops), np.nan)
    centre_exp = np.full((len(maps), n_loops), np.nan)
    donut_obs = np.full((len(maps), n_loops), np.nan)
    donut_exp = np.full((len(maps), n_loops), np.nan)
    donut_values = np.full((len(maps), n_loops), np.nan)
    # per loop, the single centre pixel and its 8 neighbours (center_window > 1): the summary's center_oe_pixel and
    # center_pixel_over_ring are these summed over the eligible loops, so any subset (a class, a chromosome) reads the
    # same way from values.tsv
    near = slice(middle - 1, middle + 2)
    pix = cw > 1
    pixel_obs, pixel_exp, ring_obs, ring_exp = (np.full((len(maps), n_loops), np.nan) for _ in range(4))
    obs_sums = np.zeros((len(maps), width, width))
    exp_sums = np.zeros((len(maps), width, width))
    ctrl_obs = np.zeros(len(maps))
    ctrl_exp = np.zeros(len(maps))
    ring = donut_mask(width, *donut) if donut else None
    step = 4000
    for i, x in enumerate(parts):
        for lo in range(0, n_loops, step):
            sl = slice(lo, min(lo + step, n_loops))
            ex = expected_stack(anchors.iloc[sl], x['expected'], x['view'], size, width, col)
            Si = S[i, sl]
            with np.errstate(invalid='ignore'):
                ob = Si * ex
            use = joint[sl] & np.isfinite(ob)
            obs_sums[i] += np.where(use, ob, 0).sum(axis=0)
            exp_sums[i] += np.where(use, ex, 0).sum(axis=0)
            k = keep[sl]
            centre_obs[i, sl] = np.where(k, ob[:, c, c].sum(axis=(1, 2)), np.nan)
            centre_exp[i, sl] = np.where(k, ex[:, c, c].sum(axis=(1, 2)), np.nan)
            if pix:
                po, pe = ob[:, middle, middle], ex[:, middle, middle]
                pixel_obs[i, sl], pixel_exp[i, sl] = np.where(k, po, np.nan), np.where(k, pe, np.nan)
                ring_obs[i, sl] = np.where(k, ob[:, near, near].sum(axis=(1, 2)) - po, np.nan)
                ring_exp[i, sl] = np.where(k, ex[:, near, near].sum(axis=(1, 2)) - pe, np.nan)
            if donut:
                fin = np.isfinite(Si) & np.isfinite(ex) & ring
                o = np.where(fin, ob, 0).sum(axis=(-2, -1))
                e = np.where(fin, ex, 0).sum(axis=(-2, -1))
                has = e > 0
                donut_obs[i, sl] = np.where(has, o, np.nan)
                donut_exp[i, sl] = np.where(has, e, np.nan)
                with np.errstate(invalid='ignore', divide='ignore'):
                    donut_values[i, sl] = np.where(has, o / e, np.nan)
            del ex, ob, use
        if controls is not None:
            cex = expected_stack(controls, x['expected'], x['view'], size, cw, col)
            with np.errstate(invalid='ignore'):
                cob = C[i] * cex
            cuse = ckeep[:, None, None] & np.isfinite(cob)
            ctrl_obs[i] = float(np.where(cuse, cob, 0).sum())
            ctrl_exp[i] = float(np.where(cuse, cex, 0).sum())
    rows = []
    for i, m in enumerate(maps):
        e_sum = float(np.nansum(centre_exp[i][keep]))
        aggregate = float(np.nansum(centre_obs[i][keep]) / e_sum) if keep.any() and e_sum > 0 else np.nan
        row = dict(sample=m['label'], condition=m.get('group'), n_loops=int(n_loops), n_eligible=int(keep.sum()),
                   center_oe=aggregate,
                   center_oe_median=float(np.median(centre[i][keep])) if keep.any() else np.nan)
        if cw > 1:      # the single centre pixel of the same loops, aggregated the same way (Juicer APA's centre)
            e_mid = exp_sums[i][middle, middle]
            row['center_oe_pixel'] = float(obs_sums[i][middle, middle] / e_mid) if keep.any() and e_mid > 0 else np.nan
            # the centre pixel over its 8 neighbours (each aggregated the same way): above 1 the called pixel holds the
            # aggregate's peak; below 1 the contacts sit beside it
            o8 = obs_sums[i][near, near].sum() - obs_sums[i][middle, middle]
            e8 = exp_sums[i][near, near].sum() - e_mid
            row['center_pixel_over_ring'] = (row['center_oe_pixel'] / float(o8 / e8)
                                             if keep.any() and e8 > 0 and o8 > 0 else np.nan)
        if controls is not None:
            control = float(ctrl_obs[i] / ctrl_exp[i]) if ctrl_exp[i] > 0 else np.nan
            row.update(center_oe_shifted_control=control,
                       center_oe_over_shifted_control=aggregate / control if control else np.nan,
                       n_control_eligible=ctrl_eligible)
        if p.get('donut'):
            both = keep & np.isfinite(donut_values).all(axis=0) if donut else np.zeros(n_loops, bool)
            if both.any():
                d_agg = float(donut_obs[i][both].sum() / donut_exp[i][both].sum())
                c_agg = float(centre_obs[i][both].sum() / centre_exp[i][both].sum())
                ratio = centre[i][both] / donut_values[i][both]
                row.update(donut_oe=d_agg, center_over_donut=c_agg / d_agg if d_agg > 0 else np.nan,
                           center_over_donut_median=float(np.median(ratio[np.isfinite(ratio)]))
                           if np.isfinite(ratio).any() else np.nan, n_donut=int(both.sum()))
            else:
                row.update(donut_oe=np.nan, center_over_donut=np.nan, center_over_donut_median=np.nan, n_donut=0)
        if p.get('p2ll'):
            apa, n_apa = parts[i]['apa']
            row.update(apa_p2ll=p2ll(apa, apa_corner(size)) if n_apa else np.nan, n_p2ll=n_apa)
        if p.get('scaled_total'):
            ex = expected_stack(anchors, parts[i]['expected'], parts[i]['view'], size, cw, p['expected_value_col'])
            obs = central[i] * ex
            used = keep[:, None, None] & np.isfinite(obs)
            whole = parts[i]['cis_total']
            n_used = int(used.sum())
            row.update(scaled_contacts=float(np.where(used, obs, 0).sum() / n_used * p['scaled_total'] / whole)
                       if n_used and whole > 0 else np.nan, balanced_cis_total=whole, n_scaled_pixels=n_used)
        rows.append(row)
    values = []
    for i, m in enumerate(maps):
        v = anchors[['feature_id'] + BEDPE].copy()
        v['sample'], v['condition'] = m['label'], m.get('group')
        v['center_oe'], v['n_valid'] = centre[i], n_valid
        v['center_obs'], v['center_exp'] = centre_obs[i], centre_exp[i]
        if pix:
            v['pixel_obs'], v['pixel_exp'] = pixel_obs[i], pixel_exp[i]
            v['ring_obs'], v['ring_exp'] = ring_obs[i], ring_exp[i]
        if controls is not None:
            v['center_oe_shifted_control'], v['n_valid_control'] = ctrl_mean[i], ctrl_valid
        if p.get('donut'):
            v['donut_oe'] = donut_values[i]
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
                           'eligible loops (Juicer APA and coolpup.py --not_ooe sum before dividing); center_oe_median '
                           '= median of the per-loop centre O/E; center_oe_pixel (center_window > 1) = the same '
                           'aggregate at the single centre pixel'),
             'shifted_controls': ({'n_shifts': n_shifts, 'min_shift': p['min_shift'], 'max_shift': p['max_shift'],
                                   'seed': p['shift_seed'], 'n_control_windows': int(len(controls))} if n_shifts else None),
             'donut_kernel': list(donut) if donut else None}
    return rows, values, cells, facts


def check_window(flank, size, center_window):
    if flank % size or center_window % 2 != 1 or not 0 < center_window <= 2 * (flank // size) + 1:
        raise ValueError(f'flank ({flank}) must be a multiple of the bin size ({size}) and center_window '
                         f'({center_window}) odd and inside the window')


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
