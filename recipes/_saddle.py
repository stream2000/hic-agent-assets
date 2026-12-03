"""Saddle of one map on one grouping track, the computation of compartment_strength (saddle.py): cooltools 0.7.0
expected_cis + saddle with one balanced read per region, sums by bincount. saddle.py documents the grouping, the
saddle and the tables; the split-half check (split_half.py) reads the same tables on a held-out half."""
import cooltools
import numpy as np
import pandas as pd
import bioframe
from cooltools.api.saddle import digitize, saddle_strength
from cooltools.lib.common import align_track_with_cooler

from _corner import GENOME_SUMS, corner_product
from _hic import regions_with_values, arms_view, chromosome_parts, select_chroms, weight_ignore_diags


# the decade bands of distance read on every call (strength_by_distance.tsv): below 1 Mb, 1-10 Mb, 10 Mb and more
# (hi -1 = no limit); the alternative compartment_strength's distance_bands registers. classes.tsv keeps only the
# bands distance_bands asks for.
DECADE_BANDS = [[0, 1000000], [1000000, 10000000], [10000000, -1]]
DISTANCE_COLUMNS = ['band', 'low_bp', 'high_bp', 'strength', 'AA_mean', 'BB_mean', 'AB_mean', 'strength_product',
                    'AA_count', 'BB_count', 'AB_count', 'not_evaluable']
# the corner extents read on every call (strength_by_extent.tsv), beside the call's own corner_fraction: a library
# grid from a tenth to a half of the track a side (no field standard; Schwarzer et al. 2017 take a fifth)
EXTENTS = [0.1, 0.2, 0.3, 0.4, 0.5]


def band_label(lo, hi):
    """'all' for every cis distance, else '<lo>-<hi>' in Mb or kb ('10Mb-' when open)."""
    if [int(lo), int(hi)] == [0, -1]:
        return 'all'

    def bp(x):
        return '0' if x == 0 else f'{x / 1e6:g}Mb' if x >= 1000000 else f'{x / 1e3:g}kb'
    return f'{bp(int(lo))}-' + ('' if int(hi) < 0 else bp(int(hi)))


def by_extent(S, C, n, ratios, fraction):
    """Saddle strength at the corner extents of EXTENTS and the call's corner_fraction (k = round(fraction x n) groups a
    side, as the main reading takes its corners), one row per k whose A and B corners do not overlap (k <= n / 2):
    corner_fraction (the parameter value that gives the extent; the call's own where two give one k), corner_bins,
    strength (cooltools saddle_strength at k) and the corner means and product of the same corners."""
    own = max(1, int(round(float(fraction) * n)))
    picked = {own: float(fraction)}
    for f in EXTENTS:
        picked.setdefault(max(1, int(round(f * n))), f)
    rows = []
    for k, f in sorted(picked.items()):
        if k > n // 2:
            continue
        c = corner_stats(S, C, k)
        rows.append({'corner_fraction': f, 'corner_bins': k, 'strength': ratios[k], 'AA_mean': c['AA_mean'],
                     'BB_mean': c['BB_mean'], 'AB_mean': c['AB_mean'], 'strength_product': c['strength_product'],
                     'not_evaluable': why_empty(c)})
    return pd.DataFrame(rows, columns=EXTENT_COLUMNS)


EXTENT_COLUMNS = ['corner_fraction', 'corner_bins', 'strength', 'AA_mean', 'BB_mean', 'AB_mean', 'strength_product',
                  'not_evaluable']


def why_empty(c):
    """Why a corner saddle has no strength (corner_stats `c`): a corner with no pixel of a finite O/E, or A-B contacts
    that sum to 0; '' when it has one."""
    if np.isfinite(c['strength_product']):
        return ''
    none = [n for n in ('AA', 'BB', 'AB') if not c[f'{n}_count']]
    if none:
        return 'no ' + ', '.join(f'{n[0]}-{n[1]}' for n in none) + ' corner pixels with a finite O/E (' + \
            ', '.join(f'{n}_count 0' for n in none) + ')'
    return 'the A-B corner O/E sums to 0'

def corner_stats(S, C, k):
    """Corner sums, counts and means of an inner (outer groups dropped) saddle; k corner groups per side."""
    n = S.shape[0]
    blocks = {'AA': (slice(n - k, n), slice(n - k, n)), 'BB': (slice(0, k), slice(0, k)), 'AB': (slice(n - k, n), slice(0, k))}
    r = {}
    for name, (a, b) in blocks.items():
        s, c = float(np.nansum(S[a, b])), float(np.nansum(C[a, b]))
        r[f'{name}_sum'], r[f'{name}_count'], r[f'{name}_mean'] = s, c, s / c if c else np.nan
    ab = r['AB_mean']
    has_ab = np.isfinite(ab) and ab != 0
    r['strength_product'], r['AA_over_AB'], r['BB_over_AB'] = corner_product(
        [r[f'{c}_{stat}'] for c in blocks for stat in ('sum', 'count')])
    intra = r['AA_sum'] + r['BB_sum']
    intra_c = r['AA_count'] + r['BB_count']
    r['strength'] = (intra / intra_c) / ab if intra_c and has_ab else np.nan
    return r


def genome_sums(S, C, k):
    """A chromosome's six corner sums and counts under the genome groups, suitable for block draws."""
    c = corner_stats(S, C, k)
    return dict(zip(GENOME_SUMS, (c[f'{corner}_{stat}'] for corner in ('AA', 'BB', 'AB') for stat in ('sum', 'count'))))


def accumulate(matrix, groups, n_codes, min_diag, max_diag):
    """cooltools 0.7.0 saddle's cis sums and counts of one region (_accumulate, then S + S.T): pixels with a finite O/E
    at diagonal distance >= min_diag (and <= max_diag when max_diag >= 0), by (row group, column group); NA groups
    (code -1) are left out. Returns the (n_codes, n_codes) sums and counts, outer groups included."""
    groups = np.asarray(groups, dtype=int)
    n = len(groups)
    keep = np.isfinite(matrix) & (groups[:, None] >= 0) & (groups[None, :] >= 0)
    distance = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    keep &= distance >= min_diag
    if max_diag >= 0:
        keep &= distance <= max_diag
    rows, cols = np.nonzero(keep)
    index = groups[rows] * n_codes + groups[cols]
    S = np.bincount(index, weights=matrix[rows, cols], minlength=n_codes * n_codes).reshape(n_codes, n_codes)
    C = np.bincount(index, minlength=n_codes * n_codes).reshape(n_codes, n_codes).astype(float)
    return S + S.T, C + C.T


def observed_over_expected(clr, weight, region, ignore_diags):
    """A region's balanced matrix divided by its expected: cooltools 0.7.0 expected_cis balanced.avg for that view
    region (smooth off: the sum of balanced values on each diagonal over the pixels whose two bins have a finite
    weight, NaN on the ignore_diags first diagonals), spread as a Toeplitz matrix, as saddle's
    _make_cis_obsexp_fetcher does. Read from the one balanced matrix the saddle sums use, instead of a second pass
    over every pixel of the map (expected_cis); the reference run compares it with expected_cis."""
    matrix = clr.matrix(balance=weight).fetch((region['chrom'], int(region['start']), int(region['end'])))
    n = matrix.shape[0]
    finite = np.isfinite(matrix)
    values = np.where(finite, matrix, 0.0)
    expected = np.full(n, np.nan)
    for d in range(int(ignore_diags), n):
        count = np.count_nonzero(np.diagonal(finite, d))
        if count:
            expected[d] = np.diagonal(values, d).sum() / count
    distance = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    with np.errstate(invalid='ignore', divide='ignore'):
        return matrix / expected[distance]


def region_groups(digitized, region):
    """The digitized codes of a region's bins, selected as cooltools saddle selects them (bioframe.select)."""
    selected = bioframe.select(digitized, region)
    return selected.iloc[:, 3].astype(int).to_numpy()


def in_regions(frame, regions):
    """Rows of a bin frame (chrom, start, end) that overlap one of the regions (chrom, start, end)."""
    mask = np.zeros(len(frame), dtype=bool)
    chrom, start, end = (frame[c].to_numpy() for c in ('chrom', 'start', 'end'))
    for ch, lo, hi in regions[['chrom', 'start', 'end']].itertuples(index=False, name=None):
        mask |= (chrom == ch) & (start < hi) & (end > lo)
    return mask


def saddle_tables(clr, track, p, arms=None):
    """Read each selected chromosome part with its own class boundaries and expose the primary saddle."""
    chroms = select_chroms(clr, p['chroms'])
    parts = chromosome_parts(chroms, map_names=clr.chromnames) or {'all selected contigs': chroms}
    results = {name: _saddle_part(clr, track, p, arms, members) for name, members in parts.items()}
    tables, facts, _ = next(iter(results.values()))
    summaries, chrom_rows, notes = [], [], []
    for name, (part, part_facts, part_notes) in results.items():
        rr = part['strength'].assign(part=name, chroms=', '.join(parts[name]))
        rr['regions_without_track'] = ', '.join(part_facts['regions_without_track'])
        rr['corner_pixels'] = part['by_chrom'].reindex(columns=GENOME_SUMS[1::2]).sum().sum()
        summaries.append(rr)
        chrom_rows.append(part['by_chrom'])
        notes.extend(part_notes)
    tables['parts'] = pd.concat(summaries, ignore_index=True)
    tables['by_chrom'] = pd.concat(chrom_rows, ignore_index=True)
    facts['chroms'] = chroms
    facts['chromosome_parts'] = parts
    return tables, facts, notes


def _saddle_part(clr, track, p, arms, chroms):
    """One saddle and its rows, using quantiles of the selected part and each region's own quantiles."""
    view = arms_view(clr, arms, chroms, p['view'])
    col = p['track_column']
    track = track[['chrom', 'start', 'end', col]].copy()
    track['chrom'] = track.chrom.astype(str)
    bins = clr.bins()[:][['chrom', 'start', 'end', p['weight']]]
    bins['chrom'] = bins.chrom.astype(str)
    track = bins.merge(track, on=['chrom', 'start', 'end'], how='left')
    track = track[track.chrom.isin(chroms)].reset_index(drop=True)
    view, no_track = regions_with_values(view, track, col)
    track[col] = track[col].where(np.isfinite(track.pop(p['weight'])))
    view, no_weighted_track = regions_with_values(view, track, col, min_bins=1)
    no_track += no_weighted_track
    ignore_diags = weight_ignore_diags(clr, p['weight'])
    min_diag = ignore_diags if p.get('min_diag') is None else int(p['min_diag'])
    aligned = (align_track_with_cooler(track, clr, view_df=view, clr_weight_name=p['weight'], mask_clr_bad_bins=True)
               if len(view) else track)
    mode = p['classes']
    value_col = aligned.columns[3]
    # align_track_with_cooler returns every bin of the map whatever the view: bins outside the view are masked first
    aligned[value_col] = aligned[value_col].where(in_regions(aligned, view))
    local = {}
    if mode == 'corners':
        n = int(p['n_groups'])
        dig = digitize(aligned.iloc[:, :4], n, qrange=tuple(p['qrange']), digitized_suffix='.d')[0] if len(view) else None
        k = max(1, int(round(float(p['corner_fraction']) * n)))
        if len(view) > 1:
            # a region's own row groups its bins by quantiles over that region only, so it does not move when other
            # chromosomes, arms or homologs are in the view (mainline T31); the genome row keeps the whole-view groups
            for _, region in view.iterrows():
                one = aligned.iloc[:, :4].copy()
                one[value_col] = one[value_col].where(in_regions(one, view[view.name == region['name']]))
                local[region['name']] = digitize(one, n, qrange=tuple(p['qrange']), digitized_suffix='.d')[0]
    elif mode == 'sign':
        n, k = 2, 1
        v = aligned.iloc[:, 3].to_numpy(float)
        codes = np.where(v > 0, 2, np.where(v < 0, 1, -1))
        dig = aligned.iloc[:, :3].copy()
        dig[f'{col}.d'] = pd.Categorical(codes, categories=np.arange(-1, n + 2), ordered=True)
    else:
        raise ValueError(f'classes is corners or sign, got {mode!r}')
    size = int(clr.binsize)
    asked = [list(b) for b in (p.get('distance_bands') or []) if list(b) != [0, -1]]
    # the decade bands are read on every call (strength_by_distance), whatever distance_bands asks for classes.tsv
    decades = [b for b in DECADE_BANDS if b not in asked]
    bands = [[0, -1]] + asked + decades
    rows, genome_full, per_chrom = [], None, {}
    chrom_of = dict(zip(view['name'], view['chrom']))
    n_codes = n + 2      # the digitized codes 0 .. n + 1: n groups and one out-of-range group on each side
    limits = [(max(min_diag, -(-int(lo) // size)), -1 if int(hi) < 0 else -(-int(hi) // size) - 1) for lo, hi in bands]
    by_band = [[] for _ in bands]
    totals = [(np.zeros((n, n)), np.zeros((n, n), dtype=np.int64)) for _ in bands]
    for _, region in view.iterrows():
        # one region at a time: its observed/expected matrix is read once for every grouping and distance band
        name = region['name']
        matrix = observed_over_expected(clr, p['weight'], region, ignore_diags)
        whole = region_groups(dig, region)
        alone = region_groups(local[name], region) if name in local else None
        for i, ((lo, hi), (lo_d, hi_d)) in enumerate(zip(bands, limits)):

            def one_saddle(groups):
                S, C = accumulate(matrix, groups, n_codes, lo_d, hi_d)
                return S[1:-1, 1:-1], C[1:-1, 1:-1]
            S, C = one_saddle(whole)
            # a decade band nobody asked for gives only its genome row (strength_by_distance): no region's own saddle
            own = one_saddle(alone) if alone is not None and [lo, hi] not in decades else (S, C)
            by_band[i].append({'region': name, 'low_bp': lo, 'high_bp': hi, **corner_stats(*own, k)})
            totals[i] = (totals[i][0] + S, totals[i][1] + C)
            if [lo, hi] == [0, -1]:
                # a chromosome's saddle: the sum of its regions' own saddles (each region grouped by its own quantiles);
                # beside it its share of the genome saddle (the genome groups), whose sums add up to the genome row
                ch = chrom_of[name]
                prev = per_chrom.get(ch)
                per_chrom[ch] = ((own[0] + prev[0], own[1] + prev[1], prev[2] + 1, S + prev[3], C + prev[4]) if prev
                                 else (own[0], own[1], 1, S, C))
        del matrix
    by_distance = []
    for (lo, hi), band_rows, (tot_S, tot_C) in zip(bands, by_band, totals):
        genome = {'region': 'genome', 'low_bp': lo, 'high_bp': hi, **corner_stats(tot_S, tot_C, k)}
        if [lo, hi] in DECADE_BANDS or [lo, hi] == [0, -1]:
            by_distance.append({'band': band_label(lo, hi), **genome, 'not_evaluable': why_empty(genome)})
        if [lo, hi] in decades:
            continue
        rows += band_rows
        rows.append(genome)
        if [lo, hi] == [0, -1]:
            genome_full = (tot_S, tot_C)
    S, C = genome_full
    by_chrom = pd.DataFrame([{'chrom': ch, 'n_regions': n, **corner_stats(cs, cc, k), **genome_sums(gs, gc, k)}
                             for ch, (cs, cc, n, gs, gc) in per_chrom.items()])
    by_chrom = by_chrom.reindex(columns=['chrom', 'n_regions', 'strength', 'AA_mean', 'BB_mean', 'AB_mean',
                                        'strength_product', 'AA_count', 'BB_count', 'AB_count', *GENOME_SUMS])
    classes = pd.DataFrame(rows)
    g = classes[(classes.region == 'genome') & (classes.low_bp == 0) & (classes.high_bp == -1)].iloc[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        ratios = saddle_strength(S, C)
    ratios[~np.isfinite(ratios)] = np.nan
    row = {'strength': float(ratios[k]) if mode == 'corners' else float(g['strength']),
           'AA': g['AA_mean'], 'BB': g['BB_mean'], 'AB': g['AB_mean'], 'BA': g['AB_mean'],
           'strength_product': g['strength_product'], 'AA_over_AB': g['AA_over_AB'], 'BB_over_AB': g['BB_over_AB'],
           'classes': mode, 'corner_bins': k, 'n_groups': n}
    with np.errstate(invalid='ignore', divide='ignore'):
        saddle = S / C
    tables = {'strength': pd.DataFrame([row]),
              'classes': classes,
              'saddle': pd.DataFrame(saddle, index=[f'g{i + 1}' for i in range(n)],
                                     columns=[f'g{i + 1}' for i in range(n)]),
              # sign classes take every bin with a sign: no corner extent to vary
              'strength_by_extent': by_extent(S, C, n, ratios, p['corner_fraction']) if mode == 'corners'
              else pd.DataFrame(columns=EXTENT_COLUMNS),
              'strength_by_distance': pd.DataFrame(by_distance)[DISTANCE_COLUMNS],
              'by_chrom': by_chrom}
    facts = {'bin_size': size, 'chroms': chroms, 'n_regions': len(view),
             'classes': mode, 'track_bins_with_value': int(track[col].notna().sum()), 'regions_without_track': no_track,
             'ignore_diags': ignore_diags, 'min_diag': min_diag, 'qrange': list(p['qrange']), 'distance_bands': [[0, -1]] + asked,
             'decade_bands': DECADE_BANDS,
             'tool': f'cooltools {cooltools.__version__} saddle (expected_cis balanced.avg per region, ignore_diags {ignore_diags}; one balanced-matrix read per region), digitize '
                     f'over the view for the genome row and over each region alone for its own row, saddle per region summed (min_diag {min_diag}; sums by bincount), outer groups dropped; '
                     f'strength = saddle_strength at k={k}'}
    notes = []
    undefined = classes.loc[(~np.isfinite(classes.AB_mean)) | classes.AB_mean.eq(0),
                            ['region', 'low_bp', 'high_bp']].to_dict('records')
    facts['regions_with_undefined_ratios'] = undefined
    if undefined:
        labels = [f'{r["region"]} ({r["low_bp"]}–{r["high_bp"] if r["high_bp"] >= 0 else "end"} bp)'
                  for r in undefined]
        notes.append('A–B mean O/E is zero or missing for ' + ', '.join(labels) + '. Their ratios are missing.')
    if no_track:
        notes.append(f'{len(no_track)} regions have no track values and are left out: ' + ', '.join(no_track))
    return tables, facts, notes
