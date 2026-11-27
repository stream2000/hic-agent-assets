"""Boundary family helpers (insulation tracks, boundary calls, matching, consensus, depth at fixed positions, the
circular-shift null, pooling maps). Plain numpy/pandas/cooler/cooltools in the registered image; no engine import.

Carried over from the old core operators at tag compile-final-20261126 with the engine dependencies removed:
- `evaluable`            operators/_common.py evaluable_bins (cooltools find_boundaries' min_frac_valid_pixels rule)
- `crane_boundaries`     operators/call_boundaries.py crane_boundaries (Crane et al. 2015 delta rule), unchanged
- `match_counts`         operators/interval_relations.py match_counts, unchanged
- `consensus`, `classify` operators/boundary_consensus.py consensus / classify, unchanged
- `circular_shift`, `start_within`  operators/_spatial_null.py circular_shift and association_null.interval_statistic
                         (match start_within), unchanged rules (regioneR circularRandomizeRegions, Gel et al. 2016)

The insulation track table (insulation_track's `track` output, one row per bin) is the shared input of the family:
chrom start end is_bad_bin log2_insulation_score n_valid_pixels boundary_strength is_boundary evaluable window_bp.
A boundary is a row with is_boundary true; an evaluable boundary also has evaluable true."""
import numpy as np
import pandas as pd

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
    frame = cooltools.insulation(clr, [window], view_df=view, ignore_diags=ignore_diags, clr_weight_name=weight,
                                 min_frac_valid_pixels=float(support_fraction), threshold=tool_threshold, nproc=nproc)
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
    frame['chrom'] = frame.chrom.astype(str)
    return frame[TRACK_COLUMNS].reset_index(drop=True), facts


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
    """Crane et al. 2015 boundaries on one track (old call_boundaries.crane_boundaries): (called rows with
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
    for e in entries:
        tracks[e['label']] = read_track(e['path'])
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

def match_counts(query, reference, tolerance):
    """For each query row, the number of reference starts on its chromosome within `tolerance` bp (inclusive)."""
    counts = np.zeros(len(query), dtype=np.int64)
    reference_starts = {chrom: np.sort(rows.to_numpy()) for chrom, rows in reference.groupby('chrom', sort=False).start}
    query_starts = query.start.to_numpy()
    for chrom, ids in query.groupby('chrom', sort=False).indices.items():
        if chrom in reference_starts:
            starts = reference_starts[chrom]
            x = query_starts[ids]
            counts[ids] = (np.searchsorted(starts, x + tolerance, side='right')
                           - np.searchsorted(starts, x - tolerance, side='left'))
    return counts


def consensus(members, minimum, width, tolerance):
    """Consensus boundaries of one condition (old boundary_consensus.consensus): per chromosome, clusters of the
    replicates' evaluable calls starting at the leftmost unused call and spanning at most `tolerance` bp; a cluster with
    calls from at least `minimum` replicates is a consensus boundary at the median start rounded down to the bin grid."""
    cols = COORDS + ['n_replicates_called']
    frames = [f.assign(sample=s) for s, f in members.items()]
    calls_ = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COORDS + ['sample'])
    if len(members) == 1:
        return (calls_[COORDS].assign(n_replicates_called=1) if minimum == 1
                else pd.DataFrame(columns=cols))
    rows = []
    for chrom, group in calls_.groupby('chrom', sort=True):
        group = group.sort_values('start', kind='stable')
        starts = group.start.to_numpy()
        i = 0
        while i < len(group):
            j = int(np.searchsorted(starts, starts[i] + tolerance, side='right'))
            cluster = group.iloc[i:j]
            count = cluster['sample'].nunique()
            if count >= minimum:
                start = int(np.median(starts[i:j]) // width) * width
                rows.append((chrom, start, min(start + width, int(cluster.end.max())), count))
            i = j
    return pd.DataFrame(rows, columns=cols)


def classify(source, target, target_support, tolerance, target_calls):
    """(matched, only, unevaluable, only_partial, only_none) of the source consensus calls against the target
    condition: matched = a target consensus call within tolerance; only = not matched but the target can evaluate the bin
    (enough evaluable replicates); unevaluable = the rest; only_partial = only and some single target replicate call
    lies within tolerance; only_none = only and none does (old boundary_consensus.classify)."""
    matched = match_counts(source, target, tolerance) > 0
    can = match_counts(source, target_support, 0) > 0
    only = ~matched & can
    supported = match_counts(source, target_calls, tolerance) > 0
    return (int(matched.sum()), int(only.sum()), int((~matched & ~can).sum()),
            int((only & supported).sum()), int((only & ~supported).sum()))


# --------------------------------------------------------------------------------------------- circular-shift null

def _regions(frame):
    return {str(c): g[['start', 'end']].to_numpy(dtype=np.int64) for c, g in frame.groupby(frame.chrom.astype(str))}


def start_within(reference, tolerance):
    """statistic(regions) = share of regions whose start has a reference start within `tolerance` bp."""
    fixed = {str(c): np.sort(g.start.to_numpy()) for c, g in reference.groupby(reference.chrom.astype(str))}

    def statistic(regions):
        hits = total = 0
        for chrom, a in regions.items():
            total += a.shape[0]
            if not a.shape[0] or chrom not in fixed:
                continue
            starts = fixed[chrom]
            x = a[:, 0]
            near = np.searchsorted(starts, x + tolerance, side='right') - np.searchsorted(starts, x - tolerance, side='left')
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

def depth_matrix(tracks, positions):
    """(depth, ok): positions x samples arrays of insulation depth (-log2 insulation score) and evaluable, at the
    positions' bins (matched on chrom and start)."""
    key = pd.MultiIndex.from_arrays([positions.chrom.astype(str), positions.start.astype(int)])
    depth, ok = {}, {}
    for label, t in tracks.items():
        idx = t.set_index(['chrom', 'start'])
        depth[label] = -idx.log2_insulation_score.reindex(key).to_numpy(float)
        ok[label] = idx.evaluable.reindex(key).fillna(False).to_numpy(bool)
    return pd.DataFrame(depth), pd.DataFrame(ok)


# ------------------------------------------------------------------------------------------------- pooled maps



def domains_between(boundaries, chrom_sizes_=None):
    """Fixed domains: within each chromosome, the intervals between adjacent boundary bins (start of one boundary bin to
    the start of the next), the two chromosome ends excluded (old domain-strength fixed domains)."""
    rows = []
    for chrom, g in boundaries.groupby(boundaries.chrom.astype(str), sort=False):
        starts = np.unique(g.start.to_numpy(int))
        for a, b in zip(starts[:-1], starts[1:]):
            rows.append((chrom, int(a), int(b)))
    return pd.DataFrame(rows, columns=COORDS)


def fixed_positions(spec, size):
    """(positions, called_on, source) of a `boundaries` input: a reference_boundaries table (its evaluable rows; the
    called_on column names the samples pooled to call it), an insulation_track table of one sample (its evaluable
    calls), or any table with chrom/start (every row; starts floored to the bin grid). `spec` is a path or a list with
    one {label, path} entry."""
    label = None
    if isinstance(spec, list):
        if len(spec) != 1:
            raise ValueError(f'boundaries= has {len(spec)} samples\' tables; give one sample\'s insulation_track, a '
                             'reference_boundaries result (pooled samples) or one table of positions')
        label, spec = spec[0]['label'], spec[0]['path']
    frame = pd.read_csv(spec, sep='\t', dtype={'chrom': str})
    for col in ('chrom', 'start'):
        if col not in frame.columns:
            raise ValueError(f'{spec}: a boundaries table needs chrom and start columns (has {list(frame.columns)})')
    for col in ('is_boundary', 'evaluable'):
        if col in frame.columns:
            frame[col] = frame[col].astype(str).str.lower().isin(['true', '1'])
    if 'is_boundary' in frame.columns:
        frame = frame[frame.is_boundary & frame.evaluable]
        source = f'evaluable calls of the insulation track of {label or spec}'
        called_on = [label] if label else []
    elif 'evaluable' in frame.columns:
        frame = frame[frame.evaluable]
        called_on = sorted({x for v in frame.get('called_on', pd.Series(dtype=str)).dropna() for x in str(v).split(';')})
        source = f'evaluable calls of {spec}' + (f' (called on {";".join(called_on)})' if called_on else '')
    else:
        called_on = []
        source = f'every row of {spec}'
    pos = frame[['chrom']].copy()
    pos['start'] = (frame.start.astype(int) // size) * size
    pos['end'] = pos.start + size
    return pos.drop_duplicates().reset_index(drop=True), called_on, source
