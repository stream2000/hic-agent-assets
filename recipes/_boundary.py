"""Boundary family helpers (insulation tracks, boundary calls, matching, consensus, depth at fixed positions, the
circular-shift null, pooling maps). Plain numpy/pandas/cooler/cooltools in the registered image; no engine import.

Functions:
- `evaluable`            evaluable bins (cooltools find_boundaries' min_frac_valid_pixels rule)
- `crane_boundaries`     Crane et al. 2015 delta rule
- `match_counts`, `spans`  boundaries of one set matched in another (starts, or a domain caller's gap regions)
- `consensus`, `classify` consensus boundaries of replicates and their retention classes
- `local_depth`          the dip at a fixed bin against the highest score within a window on each side
- `fixed_positions`      a fixed boundary set and the maps each position was selected on (_selection)
- `split_counts`         the three-way split of a dip (or gain) against the reference's
- `circular_shift`, `start_within`  circular shift null and start matching (regioneR circularRandomizeRegions, Gel et
                         al. 2016)

The insulation track table (insulation_track's `track` output, one row per bin) is the shared input of the family:
chrom start end is_bad_bin log2_insulation_score n_valid_pixels boundary_strength is_boundary evaluable window_bp.
A boundary is a row with is_boundary true; an evaluable boundary also has evaluable true."""
import numpy as np
import pandas as pd

from _boundary_calls import BINS, as_positions
from _hic import align_track, name_map
from _selection import UNKNOWN, join

TRACK_COLUMNS = ['chrom', 'start', 'end', 'is_bad_bin', 'log2_insulation_score', 'n_valid_pixels', 'boundary_strength',
                 'is_boundary', 'evaluable', 'window_bp']
COORDS = ['chrom', 'start', 'end']
CRANE = 'crane_delta'
ZERO_DELTA = 1e-12


# ----------------------------------------------------------------------------------------------- tracks and calls

def insulation_frame(clr, window, chroms, weight, ignore_diags, support_fraction, threshold, nproc=1,
                     crane_flank_bp=100000, crane_min_strength=0.1):
    """(track table, facts) of one map: cooltools.insulation on whole chromosomes, boundaries by the threshold rule,
    and the evaluable mask. threshold: 'Li' / a number (cooltools' own rule), 'Otsu' (skimage threshold_otsu over the
    finite strengths: cooltools 0.7.0 hands NaN strengths to Otsu, which fails), or 'crane_delta' (Crane 2015)."""
    import cooltools
    from skimage.filters import threshold_li, threshold_otsu
    window = int(window)
    if window % int(clr.binsize):
        raise ValueError(f'window {window} bp is not a multiple of the bin size {clr.binsize} bp')
    view = pd.DataFrame({'chrom': chroms, 'start': 0, 'end': [int(clr.chromsizes[c]) for c in chroms], 'name': chroms})
    tool_threshold = 'Li' if threshold in ('Otsu', CRANE) else threshold
    with range_sum_kernel():
        frame = cooltools.insulation(clr, [window], view_df=view, ignore_diags=ignore_diags, clr_weight_name=weight,
                                     min_frac_valid_pixels=float(support_fraction), threshold=tool_threshold,
                                     nproc=nproc)
    frame = frame.rename(columns={f'log2_insulation_score_{window}': 'log2_insulation_score',
                                  f'n_valid_pixels_{window}': 'n_valid_pixels',
                                  f'boundary_strength_{window}': 'boundary_strength',
                                  f'is_boundary_{window}': 'is_boundary'})
    strength = frame.boundary_strength.to_numpy(float)
    facts = {'threshold_rule': str(threshold)}
    if not np.isfinite(frame.log2_insulation_score.to_numpy(float)).any():
        raise ValueError(f'no bin has a finite insulation score with window {window} bp ({window // clr.binsize} bins of '
                         f'{clr.binsize} bp); give a larger window or another resolution, or check the weight column')
    if threshold == 'Otsu':
        finite = strength[np.isfinite(strength)]
        cut = float(threshold_otsu(finite)) if finite.size else np.inf
        frame['is_boundary'] = np.isfinite(strength) & (strength >= cut)
        facts['cutoff'] = cut
    elif threshold == 'Li':
        finite = strength[np.isfinite(strength)]
        facts['cutoff'] = float(threshold_li(strength)) if finite.size else None
    elif threshold != CRANE:
        facts['cutoff'] = float(threshold)
    ends = frame.groupby('chrom', observed=True).end.transform('max').to_numpy(float)
    frame['evaluable'] = evaluable(frame, window, float(support_fraction), ends)
    if threshold == CRANE:
        called, n_scored = crane_boundaries(frame, crane_flank_bp, crane_min_strength)
        frame['is_boundary'] = False
        frame['boundary_strength'] = np.nan
        frame.loc[called.index, 'is_boundary'] = True
        frame.loc[called.index, 'boundary_strength'] = called.crane_strength.to_numpy()
        facts.update(cutoff=float(crane_min_strength), crane_flank_bp=int(crane_flank_bp), n_bins_with_delta=n_scored)
    frame['is_boundary'] = frame.is_boundary.fillna(False).astype(bool)
    frame['is_bad_bin'] = frame.is_bad_bin.astype(bool)
    frame['window_bp'] = window
    frame['threshold_rule'] = str(threshold)
    frame['chrom'] = frame.chrom.astype(str)
    return frame[TRACK_COLUMNS + ['threshold_rule']].reset_index(drop=True), facts


def range_sum_diamond(pixel_query, bins, window=10, ignore_diags=2, norm_by_median=True, clr_weight_name='weight'):
    """cooltools 0.7.0 `insul_diamond` with the same inputs and outputs, in one pass over the pixels.

    cooltools adds a pixel (i, j) to every diamond centre k = i + a = j - b with 0 <= a, b < window and a + b >=
    ignore_diags, by one bincount per (a, b): window^2 passes over the pixels, minutes per map at 10 kb and 500 kb. The
    centres a pixel reaches are the run max(i, j - window + 1) .. min(i + window - 1, j), and only when ignore_diags <=
    j - i <= 2 (window - 1); here each pixel adds its value to that run through a difference array. The sums are the
    same up to the order of additions (tests/scripts/check_insulation_kernel.py compares the two on fixtures and a real map)."""
    import cooler
    from cooltools.api.insulation import get_n_pixels
    lo = bins.index.min()
    n = bins.index.max() + 1 - lo
    bad = bins[clr_weight_name].isnull().values if clr_weight_name else np.repeat(False, len(bins))
    n_pixels = get_n_pixels(bad, window=window, ignore_diags=ignore_diags)
    d_counts, d_balanced, d_any, d_valid = (np.zeros(n + 1) for _ in range(4))
    for chunk_dict in pixel_query.read_chunked():
        chunk = pd.DataFrame(chunk_dict, columns=['bin1_id', 'bin2_id', 'count'])
        sep = chunk.bin2_id.values - chunk.bin1_id.values
        chunk = chunk[(sep >= ignore_diags) & (sep <= 2 * (window - 1))]
        i, j = chunk.bin1_id.values - lo, chunk.bin2_id.values - lo
        first, last = np.maximum(i, j - window + 1), np.minimum(i + window - 1, j) + 1
        count = chunk['count'].values.astype(float)
        d_counts += np.bincount(first, count, minlength=n + 1) - np.bincount(last, count, minlength=n + 1)
        d_any += np.bincount(first, minlength=n + 1) - np.bincount(last, minlength=n + 1)
        if clr_weight_name:
            weights = cooler.annotate(chunk, bins[[clr_weight_name]])
            value = (count * weights[clr_weight_name + '1'] * weights[clr_weight_name + '2']).to_numpy(float)
            ok = np.isfinite(value)
            d_balanced += (np.bincount(first[ok], value[ok], minlength=n + 1)
                           - np.bincount(last[ok], value[ok], minlength=n + 1))
            d_valid += np.bincount(first[ok], minlength=n + 1) - np.bincount(last[ok], minlength=n + 1)
    # a centre no pixel reaches sums to exactly 0, as in cooltools (a running sum leaves a residue of the order of
    # 1e-19 there, which over 0 valid pixels would read as an infinite score and move the median)
    sum_counts = np.where(np.cumsum(d_any)[:n] > 0, np.cumsum(d_counts)[:n], 0.0)
    sum_balanced = np.where(np.cumsum(d_valid if clr_weight_name else d_any)[:n] > 0, np.cumsum(d_balanced)[:n], 0.0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        score = (sum_balanced if clr_weight_name else sum_counts) / n_pixels
        if norm_by_median:
            score /= np.nanmedian(score)
    return score, n_pixels, sum_balanced, sum_counts


class range_sum_kernel:
    """Context: cooltools' insulation reads its diamond sums from `range_sum_diamond` (the module function it calls
    per region; worker processes forked inside the call inherit it). Everything else (log2, median normalization,
    boundary strength, the threshold) stays cooltools'."""

    def __enter__(self):
        import cooltools.api.insulation as module
        self.module, self.stock = module, module.insul_diamond
        module.insul_diamond = range_sum_diamond
        return self

    def __exit__(self, *exc):
        self.module.insul_diamond = self.stock
        return False


def evaluable(frame, window, support_fraction, chrom_ends):
    """Bins whose insulation can be compared: finite score, centre not a bad bin, n_valid_pixels at least
    support_fraction x the track's largest n_valid_pixels (cooltools 0.7.0 find_boundaries' min_frac_valid_pixels rule),
    and the window inside the chromosome."""
    support = frame.n_valid_pixels.to_numpy(float)
    full = np.nanmax(support) if len(support) else 0.0
    return (np.isfinite(frame.log2_insulation_score.to_numpy(float)) & ~frame.is_bad_bin.to_numpy(bool)
            & (support >= support_fraction * full) & (frame.start.to_numpy() >= window)
            & (frame.end.to_numpy() + window <= chrom_ends))


def crane_boundaries(frame, flank_bp, min_strength):
    """Crane et al. 2015 boundaries on one track: (called rows with
    crane_strength, number of bins with a finite delta). delta = mean log2 score over flank_bp left of a bin minus the
    mean over flank_bp right of it; a boundary at each positive-to-non-positive crossing, the bin nearer zero; strength
    = the largest delta of the positive stretch minus the smallest of the following non-positive stretch; strength <
    min_strength removed."""
    score = frame.log2_insulation_score.to_numpy(float)
    size = int(np.median((frame.end - frame.start).to_numpy())) if len(frame) else 0
    n = max(1, int(round(flank_bp / size))) if size else 1
    keep, strengths, finite_bins = [], [], 0
    for rows in frame.groupby('chrom', sort=False, observed=True).indices.values():
        rows = np.asarray(rows)[np.argsort(frame.start.to_numpy()[rows], kind='stable')]
        s = score[rows]
        m = len(s)
        delta = np.full(m, np.nan)
        for i in range(n, m - n):
            left, right = s[i - n:i], s[i + 1:i + 1 + n]
            if np.isfinite(left).all() and np.isfinite(right).all():
                delta[i] = left.mean() - right.mean()
        delta[np.abs(delta) < ZERO_DELTA] = 0.0
        finite_bins += int(np.isfinite(delta).sum())
        for i in range(m - 1):
            a, b = delta[i], delta[i + 1]
            if not (np.isfinite(a) and np.isfinite(b) and a > 0 >= b):
                continue
            j = i
            while j > 0 and np.isfinite(delta[j - 1]) and delta[j - 1] > 0:
                j -= 1
            k = i + 1
            while k + 1 < m and np.isfinite(delta[k + 1]) and delta[k + 1] <= 0:
                k += 1
            strength = float(delta[j:i + 1].max() - delta[i + 1:k + 1].min())
            if strength >= min_strength:
                keep.append(rows[i + 1] if abs(b) <= abs(a) else rows[i])
                strengths.append(strength)
    called = frame.iloc[keep].copy() if keep else frame.iloc[:0].copy()
    called['crane_strength'] = strengths
    return called, finite_bins


def read_track(path):
    frame = pd.read_csv(path, sep='\t', dtype={'chrom': str})
    missing = [c for c in TRACK_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f'{path} is not an insulation_track table (missing {missing}); give the result of '
                         'measure("insulation_track", ...) or its track table')
    for col in ('is_bad_bin', 'is_boundary', 'evaluable'):
        frame[col] = frame[col].astype(str).str.lower().isin(['true', '1'])
    return frame


def read_tracks(entries):
    """{label: track} and {label: condition} of a group measure's `tracks` input; every track must share one window and
    one bin size."""
    tracks, groups = {}, {}
    names = {}
    for e in entries:
        tracks[e['label']] = align_track(read_track(e['path']), names, e['label'])
        groups[e['label']] = str(e.get('group', ''))
    if not tracks:
        raise ValueError('no tracks given (tracks=<insulation_track result>)')
    windows = {int(t.window_bp.iloc[0]) for t in tracks.values() if len(t)}
    sizes = {int((t.end - t.start).iloc[0]) for t in tracks.values() if len(t)}
    if len(windows) > 1 or len(sizes) > 1:
        raise ValueError(f'the tracks have different windows {sorted(windows)} or bin sizes {sorted(sizes)}; give tracks '
                         'of one window and one resolution')
    return tracks, groups, windows.pop(), sizes.pop()


def calls(track, evaluable_only=True):
    rows = track.is_boundary & (track.evaluable if evaluable_only else True)
    return track.loc[rows, COORDS].reset_index(drop=True)


def chrom_sizes(tracks):
    sizes = {}
    for t in tracks.values():
        for chrom, end in t.groupby('chrom').end.max().items():
            sizes[str(chrom)] = max(int(end), sizes.get(str(chrom), 0))
    return sizes


# ------------------------------------------------------------------------------------------ matching and consensus

def spans(frame, regions=True):
    """(first, last) bp of each call: the starts of the first and last bin of its region where the frame carries one
    (first_bin, last_bin: a domain caller's gap, _boundary_calls.on_grid) and `regions`, else its start for both."""
    if regions and 'first_bin' in frame.columns:
        return frame.first_bin.to_numpy(np.int64), frame.last_bin.to_numpy(np.int64)
    s = frame.start.to_numpy(np.int64)
    return s, s


def match_counts(query, reference, tolerance):
    """For each query row, the number of reference rows on its chromosome within `tolerance` bp (inclusive). Where both
    frames carry regions (a domain caller's gaps), two calls are within it when the space between their regions is (a
    region against the start of the other's first bin, or the end of one's last bin start against the other's first);
    the tolerance is counted once, so a region of one bin reads exactly as a start (Dixon et al. 2012 SI p. 13 compares
    boundary regions). Otherwise starts against starts. A frame of evaluable bins carries no region, so a call is
    evaluable where its position's bin is."""
    counts = np.zeros(len(query), dtype=np.int64)
    regions = 'first_bin' in query.columns and 'first_bin' in reference.columns
    qlo, qhi = spans(query, regions)
    rlo, rhi = spans(reference, regions)
    rchrom = reference.chrom.to_numpy()
    by = {chrom: (np.sort(rlo[ids]), np.sort(rhi[ids]))
          for chrom, ids in pd.Series(rchrom).groupby(rchrom, sort=False).indices.items()}
    for chrom, ids in query.groupby('chrom', sort=False).indices.items():
        if chrom in by:
            lo, hi = by[chrom]
            # reference rows with lo <= query hi + tol and hi >= query lo - tol; hi >= lo on every row, so the second
            # set is all of the first except those with hi < query lo - tol
            counts[ids] = (np.searchsorted(lo, qhi[ids] + tolerance, side='right')
                           - np.searchsorted(hi, qlo[ids] - tolerance, side='left'))
    return counts


def consensus(members, minimum, width, tolerance):
    """Consensus boundaries of one condition: per chromosome, clusters of the replicates' evaluable calls starting at
    the leftmost unused call (the seed) and holding the calls within `tolerance` bp of the seed (as match_counts reads
    it: start against start, or region against region for a domain caller's gaps; compared with the seed only, not
    chained); a cluster with calls from at least `minimum` replicates is a consensus boundary at the median start
    rounded down to the bin grid, and, for regions, from the median first bin to the median last bin, each rounded down
    to the grid."""
    regions = all('first_bin' in f.columns for f in members.values()) and bool(members)
    extra = BINS if regions else []
    cols = COORDS + extra + ['n_replicates_called']
    frames = [f.assign(sample=s) for s, f in members.items()]
    calls_ = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COORDS + ['sample'])
    if len(members) == 1:
        return (calls_[COORDS + extra].assign(n_replicates_called=1) if minimum == 1
                else pd.DataFrame(columns=cols))
    rows = []
    for chrom, group in calls_.groupby('chrom', sort=True):
        lo, _ = spans(group, regions)
        group = group.iloc[np.argsort(lo, kind='stable')]
        lo, hi = spans(group, regions)
        starts = group.start.to_numpy()
        i = 0
        while i < len(group):
            j = int(np.searchsorted(lo, hi[i] + tolerance, side='right'))
            cluster = group.iloc[i:j]
            count = cluster['sample'].nunique()
            if count >= minimum:
                start = int(np.median(starts[i:j]) // width) * width
                row = (chrom, start, min(start + width, int(cluster.end.max())))
                if regions:
                    first = int(np.median(lo[i:j]) // width) * width
                    row += (first, max(first, int(np.median(hi[i:j]) // width) * width))
                rows.append(row + (count,))
            i = j
    return pd.DataFrame(rows, columns=cols)


def classify(source, target, target_support, tolerance, target_calls):
    """(matched, only, unevaluable, only_partial, only_none) of the source consensus calls against the target
    condition: matched = a target consensus call within tolerance; only = not matched but the target can evaluate the bin
    (enough evaluable replicates); unevaluable = the rest; only_partial = only and some single target replicate call
    lies within tolerance; only_none = only and none does."""
    matched = match_counts(source, target, tolerance) > 0
    can = match_counts(source, target_support, 0) > 0
    only = ~matched & can
    supported = match_counts(source, target_calls, tolerance) > 0
    return (int(matched.sum()), int(only.sum()), int((~matched & ~can).sum()),
            int((only & supported).sum()), int((only & ~supported).sum()))


# --------------------------------------------------------------------------------------------- circular-shift null

def _regions(frame):
    """{chrom: [[first, last], ...]} of a call frame (spans: a region's first and last bin, else the start twice): the
    circular shift moves each whole."""
    lo, hi = spans(frame)
    both = pd.DataFrame({'lo': lo, 'hi': hi, 'chrom': frame.chrom.astype(str).to_numpy()})
    return {str(c): g[['lo', 'hi']].to_numpy(dtype=np.int64) for c, g in both.groupby('chrom')}


def start_within(reference, tolerance):
    """statistic(regions) = share of the shifted calls with a reference call within `tolerance` bp, read as
    match_counts reads it (regions against regions where the reference carries them, else starts), so the observed
    share is the matched share."""
    regions = 'first_bin' in reference.columns
    lo, hi = spans(reference)
    chrom = reference.chrom.astype(str).to_numpy()
    fixed = {c: (np.sort(lo[ids]), np.sort(hi[ids])) for c, ids in pd.Series(chrom).groupby(chrom).indices.items()}

    def statistic(shifted):
        hits = total = 0
        for c, a in shifted.items():
            total += a.shape[0]
            if not a.shape[0] or c not in fixed:
                continue
            rlo, rhi = fixed[c]
            first, last = a[:, 0], (a[:, 1] if regions else a[:, 0])
            near = (np.searchsorted(rlo, last + tolerance, side='right')
                    - np.searchsorted(rhi, (first if regions else last) - tolerance, side='left'))
            hits += int((near > 0).sum())
        return hits / total if total else np.nan
    return statistic


def circular_shift(frame, sizes, statistic, B=1000, seed=0):
    """regioneR circularRandomizeRegions (Gel et al. 2016): in each of B draws every chromosome's regions move by one
    uniform offset in [0, length), wrapping. Returns observed, null mean, 2.5/97.5 % range, fold, p_above, p_below
    ((1 + b) / (1 + B)), the two-sided p (twice the smaller, at most 1) and p_floor = 1 / (B + 1)."""
    reg = _regions(frame)
    rng = np.random.default_rng(seed)
    observed = statistic(reg)
    null = np.empty(int(B))
    for b in range(int(B)):
        shifted = {}
        for chrom, a in reg.items():
            length = int(sizes[chrom])
            offset = int(rng.integers(0, length))
            start = (a[:, 0] + offset) % length
            shifted[chrom] = np.stack([start, start + (a[:, 1] - a[:, 0])], axis=1)
        null[b] = statistic(shifted)
    ok = null[np.isfinite(null)]
    if not np.isfinite(observed) or not ok.size:
        return {'observed': observed, 'null_mean': np.nan, 'null_low': np.nan, 'null_high': np.nan, 'fold': np.nan,
                'p_above': np.nan, 'p_below': np.nan, 'p': np.nan, 'p_floor': 1 / (B + 1), 'B': int(B), 'seed': seed}
    above = (1 + int((ok >= observed).sum())) / (1 + ok.size)
    below = (1 + int((ok <= observed).sum())) / (1 + ok.size)
    mean = float(ok.mean())
    return {'observed': float(observed), 'null_mean': mean, 'null_low': float(np.percentile(ok, 2.5)),
            'null_high': float(np.percentile(ok, 97.5)), 'fold': float(observed / mean) if mean else np.nan,
            'p_above': above, 'p_below': below, 'p': min(1.0, 2 * min(above, below)), 'p_floor': 1 / (B + 1),
            'B': int(B), 'seed': int(seed)}


# ------------------------------------------------------------------------------------------- depth at fixed positions

def on_track_names(chroms, track):
    """The positions' chromosome names as the track names them ('1' and 'chr1', 'MT' and 'chrM' are one chromosome:
    _hic.name_map); a name the track does not have is kept, and finds no bin there."""
    names = name_map(list(dict.fromkeys(chroms)), list(track.chrom.astype(str).unique()), join=('positions', 'track'))
    return np.array([names.get(c, c) for c in chroms], dtype=object)


def depth_matrix(tracks, positions):
    """(depth, ok): positions x samples arrays of insulation depth (-log2 insulation score) and evaluable, at the
    positions' bins (matched on chrom, under the track's own names, and start)."""
    chroms = positions.chrom.astype(str).to_numpy()
    depth, ok = {}, {}
    for label, t in tracks.items():
        key = pd.MultiIndex.from_arrays([on_track_names(chroms, t), positions.start.astype(int)])
        idx = t.set_index(['chrom', 'start'])
        depth[label] = -idx.log2_insulation_score.reindex(key).to_numpy(float)
        ok[label] = idx.evaluable.reindex(key).fillna(False).to_numpy(bool)
    return pd.DataFrame(depth), pd.DataFrame(ok)


def local_depth(track, positions, flank, side='lower'):
    """Per position (aligned with `positions`): the lower of the highest log2 insulation scores within `flank` bins on
    each side of the position's bin, minus the score at the bin (NaN where the bin has no finite score or one side has
    none). The dip against its own flanks, like a minimum's prominence (cooltools boundary strength), bounded to `flank`
    bins and read at the given bin. side='higher': the higher of the two instead, the highest score within `flank`
    bins on either side (the ΔIS form of Zhang et al. 2021): one rising side is enough."""
    out = np.full(len(positions), np.nan)
    starts = positions.start.to_numpy(np.int64)
    named = pd.Series(on_track_names(positions.chrom.astype(str).to_numpy(), track))
    for chrom, ids in named.groupby(named, sort=False).indices.items():
        t = track[track.chrom.astype(str) == chrom].sort_values('start', kind='stable')
        if not len(t):
            continue
        score = t.log2_insulation_score.to_numpy(float)
        grid = t.start.to_numpy(np.int64)
        idx = np.searchsorted(grid, starts[ids])
        for k, i in zip(ids, idx):
            if i >= len(grid) or grid[i] != starts[k] or not np.isfinite(score[i]):
                continue
            left, right = score[max(0, i - flank):i], score[i + 1:i + 1 + flank]
            if np.isfinite(left).any() and np.isfinite(right).any():
                pick = min if side == 'lower' else max
                out[k] = pick(np.nanmax(left), np.nanmax(right)) - score[i]
    return out


def local_depth_all(track, flank, side='lower'):
    """(centre depth, local dip, flank level) at every evaluable bin of a track: -score, the local dip as local_depth,
    and the lower of the two flank maxima (score units; the local dip minus the depth). The values at an ordinary bin:
    what each reading gives where no boundary was selected."""
    centre, local, level = [], [], []
    for _, t in track.groupby(track.chrom.astype(str), sort=False):
        t = t.sort_values('start', kind='stable')
        score = pd.Series(t.log2_insulation_score.to_numpy(float))
        left = score.shift(1).rolling(flank, min_periods=1).max()
        right = score[::-1].shift(1).rolling(flank, min_periods=1).max()[::-1]
        low = (np.fmin if side == 'lower' else np.fmax)(left.to_numpy(), right.to_numpy())
        low[~(np.isfinite(left.to_numpy()) & np.isfinite(right.to_numpy()))] = np.nan
        ok = t.evaluable.to_numpy(bool) & np.isfinite(score.to_numpy())
        centre.append(-score.to_numpy()[ok])
        local.append((low - score.to_numpy())[ok])
        level.append(low[ok])
    cat = lambda xs: np.concatenate(xs) if xs else np.array([])
    return cat(centre), cat(local), cat(level)


# ------------------------------------------------------------------------------------------------- pooled maps



def domains_between(boundaries, chrom_sizes_=None):
    """Fixed domains: within each chromosome, the intervals between adjacent boundary bins (start of one boundary bin to
    the start of the next), the two chromosome ends excluded. Where the boundaries carry selected_on (_selection), each
    domain carries the maps of both its ends."""
    marked = 'selected_on' in boundaries.columns
    rows = []
    for chrom, g in boundaries.groupby(boundaries.chrom.astype(str), sort=False):
        starts = np.unique(g.start.to_numpy(int))
        mark = g.groupby(g.start.astype(int)).selected_on.agg(lambda x: join(*x)) if marked else None
        for a, b in zip(starts[:-1], starts[1:]):
            rows.append((chrom, int(a), int(b)) + ((join(mark[a], mark[b]),) if marked else ()))
    return pd.DataFrame(rows, columns=COORDS + (['selected_on'] if marked else []))


def fixed_positions(spec, size):
    """(positions, selected_on, source) of a `boundaries` input: a reference_boundaries table (its evaluable rows), an
    insulation_track table of one sample (its evaluable calls), another caller's result or a table of positions
    (_boundary_calls.as_positions), or any table with chrom/start (every row; starts floored to the bin grid). `spec` is
    a path or a list with one {label, path} entry. selected_on (_selection, one value per position): the table's
    selected_on column where it has one (reference_boundaries: the pooled members), the sample's label for one
    sample's calls, else unknown."""
    label = None
    if isinstance(spec, list):
        if len(spec) != 1:
            raise ValueError(f'boundaries= has {len(spec)} samples\' tables; give one sample\'s insulation_track, a '
                             'reference_boundaries result (pooled samples) or one table of positions')
        label = spec[0]['label']
    given = as_positions(spec, size)
    if given is not None:
        return given[0], [label or UNKNOWN] * len(given[0]), given[1]
    path = spec[0]['path'] if isinstance(spec, list) else spec
    frame = pd.read_csv(path, sep='\t', dtype={'chrom': str})
    for col in ('chrom', 'start'):
        if col not in frame.columns:
            raise ValueError(f'{path}: a boundaries table needs chrom and start columns (has {list(frame.columns)})')
    for col in ('is_boundary', 'evaluable'):
        if col in frame.columns:
            frame[col] = frame[col].astype(str).str.lower().isin(['true', '1'])
    if 'is_boundary' in frame.columns:
        frame = frame[frame.is_boundary & frame.evaluable]
        source = f'evaluable calls of the insulation track of {label or path}'
        marks = [label or UNKNOWN] * len(frame)
    else:
        if 'evaluable' in frame.columns:
            frame = frame[frame.evaluable]
        marks = list(frame.selected_on) if 'selected_on' in frame.columns else [UNKNOWN] * len(frame)
        source = (f'evaluable calls of {path}' if 'evaluable' in frame.columns else f'every row of {path}')
    pos = frame[['chrom']].assign(start=(frame.start.astype(int) // size) * size)
    pos['end'] = pos.start + size
    pos['selected_on'] = marks
    pos = pos.groupby(['chrom', 'start', 'end'], sort=False).selected_on.agg(lambda x: join(*x)).reset_index()
    return pos[COORDS], list(pos.selected_on), source


# ------------------------------------------------------------------------------------------- the three-way split

def split_cuts(text):
    """(low, high) of a split_at value: two fractions ('1/3,2/3') or decimals, 0 < low < high."""
    def number(x):
        top, _, bottom = x.strip().partition('/')
        return float(top) / float(bottom) if bottom else float(top)
    try:
        cuts = [number(x) for x in str(text).split(',')]
    except (ValueError, ZeroDivisionError):
        cuts = []
    if len(cuts) != 2 or not 0 < cuts[0] < cuts[1]:
        raise ValueError(f'split_at={text!r}: give two cuts, low then high, as fractions or decimals above 0 (1/3,2/3)')
    return tuple(cuts)


def split_counts(ratio, cuts):
    """(under low, low to high, at least high, not readable) of per-position ratios against a reference: the one
    three-way split of the boundary comparisons (a condition's dip as a share of the reference's, or its gain as a
    share of the reference's gain). NaN is not readable."""
    r = np.asarray(ratio, dtype=float)
    ok = np.isfinite(r)
    low, high = cuts
    return (int((ok & (r < low)).sum()), int((ok & (r >= low) & (r < high)).sum()), int((ok & (r >= high)).sum()),
            int((~ok).sum()))
