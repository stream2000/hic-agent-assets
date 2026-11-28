"""Saddle of one map on one grouping track, the computation of compartment_strength (saddle.py): cooltools 0.7.0
expected_cis + saddle with one balanced read per region, sums by bincount. saddle.py documents the grouping, the
saddle and the tables; the split-half check (split_half.py) reads the same tables on a held-out half."""
import cooltools
import numpy as np
import pandas as pd
import bioframe
from cooltools.api.saddle import digitize, saddle_strength
from cooltools.lib.common import align_track_with_cooler

from _hic import regions_with_values, arms_view, select_chroms, weight_ignore_diags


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
    r['AA_over_AB'] = r['AA_mean'] / ab if has_ab else np.nan
    r['BB_over_AB'] = r['BB_mean'] / ab if has_ab else np.nan
    r['strength_product'] = r['AA_over_AB'] * r['BB_over_AB']
    intra = r['AA_sum'] + r['BB_sum']
    intra_c = r['AA_count'] + r['BB_count']
    r['strength'] = (intra / intra_c) / ab if intra_c and has_ab else np.nan
    return r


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
    over every pixel of the map (expected_cis). Golden compartment_strength/accumulate compares it with expected_cis."""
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
    """The saddle of `clr` grouped by `track` (chrom, start, end and p['track_column']): a dict of the tables
    (strength: one-row frame, classes, saddle, strength_by_extent, by_chrom), facts (without seconds) and notes."""
    chroms = select_chroms(clr, p['chroms'])
    view = arms_view(clr, arms, chroms, p['view'])
    col = p['track_column']
    track = track[['chrom', 'start', 'end', col]].copy()
    track['chrom'] = track.chrom.astype(str)
    bins = clr.bins()[:][['chrom', 'start', 'end']]
    bins['chrom'] = bins.chrom.astype(str)
    track = bins.merge(track, on=['chrom', 'start', 'end'], how='left')
    track = track[track.chrom.isin(chroms)].reset_index(drop=True)
    view, no_track = regions_with_values(view, track, col)
    ignore_diags = weight_ignore_diags(clr, p['weight'])
    min_diag = ignore_diags if p.get('min_diag') is None else int(p['min_diag'])
    aligned = align_track_with_cooler(track, clr, view_df=view, clr_weight_name=p['weight'], mask_clr_bad_bins=True)
    mode = p['classes']
    value_col = aligned.columns[3]
    # align_track_with_cooler returns every bin of the map whatever the view: bins outside the view are masked first
    aligned[value_col] = aligned[value_col].where(in_regions(aligned, view))
    local = {}
    if mode == 'corners':
        n = int(p['n_groups'])
        dig = digitize(aligned.iloc[:, :4], n, qrange=tuple(p['qrange']), digitized_suffix='.d')[0]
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
    bands = [[0, -1]] + [list(b) for b in (p.get('distance_bands') or []) if list(b) != [0, -1]]
    rows, genome_full, per_chrom = [], None, {}
    chrom_of = dict(zip(view['name'], view['chrom']))
    n_codes = n + 2      # the digitized codes 0 .. n + 1: n groups and one out-of-range group on each side
    limits = [(max(min_diag, -(-int(lo) // size)), -1 if int(hi) < 0 else -(-int(hi) // size) - 1) for lo, hi in bands]
    by_band = [[] for _ in bands]
    totals = [[0, 0] for _ in bands]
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
            own = one_saddle(alone) if alone is not None else (S, C)
            by_band[i].append({'region': name, 'low_bp': lo, 'high_bp': hi, **corner_stats(*own, k)})
            totals[i][0], totals[i][1] = totals[i][0] + S, totals[i][1] + C
            if [lo, hi] == [0, -1]:
                # a chromosome's saddle: the sum of its regions' own saddles (each region grouped by its own quantiles)
                ch = chrom_of[name]
                prev = per_chrom.get(ch)
                per_chrom[ch] = (own[0] + prev[0], own[1] + prev[1], prev[2] + 1) if prev else (own[0], own[1], 1)
        del matrix
    for (lo, hi), band_rows, (tot_S, tot_C) in zip(bands, by_band, totals):
        rows += band_rows
        rows.append({'region': 'genome', 'low_bp': lo, 'high_bp': hi, **corner_stats(tot_S, tot_C, k)})
        if [lo, hi] == [0, -1]:
            genome_full = (tot_S, tot_C)
    S, C = genome_full
    by_chrom = pd.DataFrame([{'chrom': ch, 'n_regions': n, **corner_stats(cs, cc, k)}
                             for ch, (cs, cc, n) in per_chrom.items()])
    by_chrom = by_chrom[['chrom', 'n_regions', 'strength', 'AA_mean', 'BB_mean', 'AB_mean', 'strength_product',
                         'AA_count', 'BB_count', 'AB_count']] if len(by_chrom) else by_chrom
    S, C = genome_full
    by_chrom = pd.DataFrame([{'chrom': ch, 'n_regions': n, **corner_stats(cs, cc, k)}
                             for ch, (cs, cc, n) in per_chrom.items()])
    by_chrom = by_chrom[['chrom', 'n_regions', 'strength', 'AA_mean', 'BB_mean', 'AB_mean', 'strength_product',
                         'AA_count', 'BB_count', 'AB_count']] if len(by_chrom) else by_chrom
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
              'strength_by_extent': pd.DataFrame({'corner_bins': np.arange(1, n), 'strength': ratios[1:]}),
              'by_chrom': by_chrom}
    facts = {'bin_size': size, 'chroms': chroms, 'n_regions': len(view), 'grouping_track': p.get('grouping'),
             'classes': mode, 'track_bins_with_value': int(track[col].notna().sum()), 'regions_without_track': no_track,
             'ignore_diags': ignore_diags, 'min_diag': min_diag, 'qrange': list(p['qrange']), 'distance_bands': bands,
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
