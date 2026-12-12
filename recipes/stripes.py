"""site_stripe_profile: on-diagonal O/E pileups at 1D anchor sets in two windows, the two directional stripe profiles
of each, how far each reaches (the long window) and how strong it is near the anchor (the near window; coolpup.py 1.1.0
local pileup).

Inputs: map (cooler URI); sites: a BED / narrowPeak / headed table of 1D sites (chrom start end ...), or site_sets:
named files {name: path}, each set piled on its own with the same parameters and one expected.
Params: chroms, weight (a weight column, or NONE for the stored values), flank (the long window), near_flank, top_n,
rank_column, summit_column, strand_column, ignore_diags, reach_level, reach_window_bins, band.

Steps:
1. anchors: the top_n sites by rank_column (descending; ties by chrom, start, end) are taken before the chromosome
   restriction; each anchor is the summit (start + summit offset) or the interval midpoint, one base long; with a
   strand column (+/-) minus-strand windows are turned (coolpup.py flip_negative_strand);
2. anchors on the analysed chromosomes with a complete window inside the chromosome are kept, per window: +-near_flank
   for the amplitude (none: the call fails), +-flank for the reach (none: the reach is empty, with why_empty);
3. expected: cooltools expected_cis per chromosome (unsmoothed balanced.avg, values below the weight's ignore_diags
   missing, values <= 0 missing), once for the chromosomes with anchors of any set; weight NONE: the stored values
   (clr_weight_name None) over count.avg, no balancing mask;
4. coolpuppy.coolpup.pileup(local=True) with min_diag = max(ignore_diags, the weight's ignore_diags): each window
   divided by the expected before averaging; the aggregate as float32 (as the coolpup.py .clpy file), support mirrored;
5. profiles: the centre row toward lower coordinates (5prime) and the centre column toward higher coordinates (3prime),
   distances 1..flank bins, of each window's pileup; reach per direction on the long window: the first distance after
   the highest point of the centred reach_window_bins running mean where that mean is at or below reach_level (flags
   reached, censored, not_above_level, no_finite_profile, no_anchor);
6. mean_oe_<direction>: the equal-weight mean O/E of the near window's profile over the band (band=, or one bin to
   near_flank: along the stripe, not the square window around the anchor, which aggregate.tsv holds);
7. bands.tsv: the summary band (near window) and each decade band of distance of the long window's profiles (one bin
   to 10 kb, 10-100 kb, 100 kb-1 Mb, 1 Mb to the flank; a band holds low <= d < high, the last one the flank too; the
   near window's when no anchor holds the long one); far_near_<direction> = the farthest decade band with a value
   over the nearest one (the profile's shape, beside where it crosses reach_level);
8. insulation_strength of the near window's aggregate: coolpuppy.lib.numutils.get_insulation_strength(aggregate,
   ignore_central=0, ignore_diags=2), the within-side quadrants' mean over the cross quadrants' mean.

Outputs: summary.tsv (one row per site set: site_set, reach and mean O/E per direction, insulation_strength, the
anchors of each window), profiles.tsv (both windows, window_flank_bp), aggregate.tsv (the near window) and bands.tsv
(with a site_set column)."""
import cooler
import cooltools
import numpy as np
import pandas as pd
from coolpuppy import coolpup
from coolpuppy.lib.numutils import get_insulation_strength

from _hic import Timer, name_map, read_job, select_chroms, weight_ignore_diags, write_result

NARROWPEAK = ['chrom', 'start', 'end', 'name', 'score', 'strand', 'signalValue', 'pValue', 'qValue', 'peak']
COORDS = ['chrom', 'start', 'end']


def read_sites(path):
    """A site table: a headed table (first line names columns, its second field not an integer), or a header-less BED
    whose columns take the narrowPeak names (chrom start end name score strand signalValue pValue qValue peak), and
    col<i> beyond. Lines starting with '#', 'track' or 'browser' are skipped."""
    with open(path) as fh:
        lines = [l.rstrip('\n') for l in fh if l.strip() and not l.startswith(('#', 'track', 'browser'))]
    if not lines:
        raise ValueError(f'{path}: no sites')
    first = lines[0].split('\t')
    headed = len(first) < 2 or not first[1].strip().lstrip('-').isdigit()
    rows = [l.split('\t') for l in (lines[1:] if headed else lines)]
    width = max(len(r) for r in rows)
    names = first if headed else NARROWPEAK[:width] + [f'col{i + 1}' for i in range(len(NARROWPEAK), width)]
    frame = pd.DataFrame([r + [''] * (width - len(r)) for r in rows], columns=names[:width])
    if not set(COORDS) <= set(frame.columns):
        frame = frame.rename(columns=dict(zip(frame.columns[:3], COORDS)))
    frame['chrom'] = frame.chrom.astype(str)
    frame['start'] = pd.to_numeric(frame.start).astype('int64')
    frame['end'] = pd.to_numeric(frame.end).astype('int64')
    return frame


def column_of(columns, given):
    """A column by header name, or by its position counting from 1 (a number or digits)."""
    if given is None:
        return None
    if given in columns:
        return given
    text = str(given)
    if text.isdigit() and 1 <= int(text) <= len(columns):
        return list(columns)[int(text) - 1]
    raise ValueError(f'column {given!r} is not in the site table (columns: {list(columns)}; or give a 1-based position)')


def select_anchors(sites, p):
    """Rank before restricting to the analysis chromosomes."""
    top_n = p.get('top_n')
    rank, summit, strand = (column_of(sites.columns, p.get(k)) for k in ('rank_column', 'summit_column', 'strand_column'))
    if (top_n is None) != (rank is None) or (top_n is not None and int(top_n) < 1):
        raise ValueError('give top_n > 0 and rank_column together')
    sites = sites.copy()
    if top_n is not None:
        score = pd.to_numeric(sites[rank], errors='coerce')
        if not np.isfinite(score).all():
            raise ValueError(f'rank_column {rank!r} must contain finite numbers')
        sites = (sites.assign(_rank=score)
                 .sort_values(['_rank', *COORDS], ascending=[False, True, True, True], kind='stable')
                 .head(int(top_n)))
    if summit is None:
        center = (sites.start + sites.end) // 2
    else:
        offset = pd.to_numeric(sites[summit], errors='coerce')
        if not (offset.ge(0) & offset.lt(sites.end - sites.start) & offset.mod(1).eq(0)).all():
            raise ValueError(f'summit_column {summit!r} must contain integer offsets inside the selected intervals')
        center = sites.start + offset.astype('int64')
    anchors = sites[['chrom']].assign(start=center, end=center + 1)
    if strand is not None:
        if not sites[strand].isin(['+', '-']).all():
            raise ValueError(f'strand_column {strand!r} must contain + or - for each selected site')
        anchors['strand'] = sites[strand]
    return anchors.reset_index(drop=True), {'rank_column': rank, 'summit_column': summit, 'strand_column': strand}


def profiles_from(matrix, counts, bin_size):
    middle = len(matrix) // 2
    distances = np.arange(1, middle + 1)
    return pd.DataFrame({
        'direction': np.repeat(['5prime', '3prime'], middle),
        'distance_bp': np.tile(distances * bin_size, 2),
        'value': np.r_[matrix[middle, middle - distances], matrix[middle + distances, middle]],
        'n_valid': np.r_[counts[middle, middle - distances], counts[middle + distances, middle]],
    })


def stripe_reach(distance_bp, value, level, window):
    """(distance, flag) where one directional profile falls to `level`."""
    smooth = pd.Series(np.asarray(value, dtype=float)).rolling(window, center=True, min_periods=window).mean().to_numpy()
    supported = np.flatnonzero(np.isfinite(smooth))
    if not supported.size:
        return np.nan, 'no_finite_profile'
    peak = supported[np.argmax(smooth[supported])]
    if smooth[peak] <= level:
        return np.nan, 'not_above_level'
    later = supported[supported > peak]
    below = later[smooth[later] <= level]
    if below.size:
        return float(distance_bp[below[0]]), 'reached'
    return float(distance_bp[supported[-1]]), 'censored'


DEFAULT_NEAR = 100_000  # site_stripe_profile.near_flank, coolpup.py's default flank


def site_sets_of(inputs):
    """[(name, path)]: `sites` (one set, named 'sites') or `site_sets` ({name: path}); exactly one of them."""
    one, many = inputs.get('sites'), inputs.get('site_sets')
    if bool(one) == bool(many):
        raise ValueError('give sites (one site file) or site_sets (named files {name: path}), not both or neither')
    if one:
        return [('sites', one)]
    if not isinstance(many, dict) or not many:
        raise ValueError('site_sets takes named files: {name: path}')
    return [(str(k), v) for k, v in many.items()]


def anchors_of(path, p, clr, chroms, size, half):
    """The anchors of one site file with a complete window on the analysed chromosomes, and its counts."""
    sites = read_sites(path)
    anchors, columns = select_anchors(sites, p)
    n_selected = len(anchors)
    mapping = name_map(anchors.chrom.unique(), clr.chromnames, join=('anchors', 'map'))
    anchors['chrom'] = anchors.chrom.map(mapping)
    anchors = anchors.dropna(subset=['chrom'])
    anchors = anchors.loc[anchors.chrom.isin(chroms)].copy()
    n_on_chroms = len(anchors)
    sizes = clr.chromsizes.to_dict()
    last_bin = (anchors.chrom.map(sizes) - 1) // size
    center = anchors.start // size
    anchors = anchors.loc[(center >= half) & (center + half <= last_bin)].reset_index(drop=True)
    counts = {'n_sites_read': len(sites), 'n_selected': n_selected, 'n_on_analysed_chromosomes': n_on_chroms,
              'n_complete_windows': int(len(anchors)), 'columns': columns,
              'chromosome_names': {k: v for k, v in mapping.items() if k != v} or 'as given'}
    return anchors, counts


def pile(clr, anchors, view, expected, col, weight, flank, mask, nproc=1):
    """coolpup.py local O/E pileup of one anchor set on nproc processes: (matrix with unsupported pixels NaN, mirrored
    counts, n)."""
    row = coolpup.pileup(clr, anchors, features_format='bed', view_df=view, expected_df=expected,
                         expected_value_col=col, clr_weight_name=weight, flank=flank, min_diag=mask,
                         flip_negative_strand='strand' in anchors, local=True, nproc=nproc).iloc[0]
    matrix = np.asarray(row['data'], dtype=np.float32).astype(float)    # coolpup.py writes O/E as float32 (.clpy)
    counts = np.asarray(row['num'], dtype=int)
    counts = np.maximum(counts, counts.T)                                # local pileups mirror the upper triangle
    return np.where(counts > 0, matrix, np.nan), counts, int(row['n'])


def decade_bands(size, flank):
    """[(low, high)]: the window cut at the powers of ten of distance (10 kb, 100 kb, 1 Mb, ...), one bin to the flank;
    a band holds the distances low <= d < high, the last one the flank too."""
    edges = [size] + [10 ** k for k in range(1, 12) if size < 10 ** k < flank] + [flank]
    return list(zip(edges[:-1], edges[1:]))


def band_readouts(near, far, size, summary_band):
    """bands.tsv of one set: a row band = summary for the band the summary's mean_oe_* average (the near window's
    profile `near`), then per decade band of the long window's profile `far` (None: the near window's) the equal-weight
    mean O/E of each direction (band = 'low-high' in bp); per direction far_near: the mean of the farthest decade band
    with a value over that of the nearest one."""
    rows = []

    def means(profiles, row, keep):
        for d in ('5prime', '3prime'):
            vals = profiles.loc[(profiles.direction == d) & keep, 'value'].to_numpy(float)
            row[f'mean_oe_{d}'] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            row[f'n_bins_{d}'] = int(np.isfinite(vals).sum())
        return row
    lo, hi = summary_band
    rows.append(means(near['profiles'], {'band': 'summary', 'band_low_bp': lo, 'band_high_bp': hi,
                                         'window_flank_bp': near['flank']}, near['profiles'].distance_bp.between(lo, hi)))
    src = far if far is not None else near
    profiles, flank = src['profiles'], src['flank']
    for lo, hi in decade_bands(size, flank):
        keep = (profiles.distance_bp >= lo) & ((profiles.distance_bp < hi) | ((hi == flank) & (profiles.distance_bp == hi)))
        rows.append(means(profiles, {'band': f'{lo}-{hi}', 'band_low_bp': lo, 'band_high_bp': hi,
                                     'window_flank_bp': flank}, keep))
    table = pd.DataFrame(rows)
    decades = table.iloc[1:]
    ratio = {}
    for d in ('5prime', '3prime'):
        have = decades[np.isfinite(decades[f'mean_oe_{d}'])]
        ratio[f'far_near_{d}'] = (float(have[f'mean_oe_{d}'].iloc[-1] / have[f'mean_oe_{d}'].iloc[0])
                                  if len(have) >= 2 and have[f'mean_oe_{d}'].iloc[0] > 0 else np.nan)
        ratio[f'far_near_{d}_bands'] = (f'{int(have.band_low_bp.iloc[-1])}-{int(have.band_high_bp.iloc[-1])} over '
                                        f'{int(have.band_low_bp.iloc[0])}-{int(have.band_high_bp.iloc[0])}'
                                        if len(have) >= 2 else 'one decade band with a value: no far band to set '
                                        'against a near one (widen flank)')
    return table, ratio


def window(matrix, counts, size, half):
    """One pileup's profiles, flank and aggregate cells."""
    offsets = np.arange(-half, half + 1) * size
    rows_bp, cols_bp = np.meshgrid(offsets, offsets, indexing='ij')
    cells = pd.DataFrame(dict(offset_row_bp=rows_bp.ravel(), offset_col_bp=cols_bp.ravel(), value=matrix.ravel(),
                              n_valid=counts.ravel()))
    return {'profiles': profiles_from(matrix, counts, size), 'flank': half * size, 'matrix': matrix, 'cells': cells}


REACH_WHY = {'censored': 'censored: the profile stays above reach_level to the edge of the window (the lower bound '
                         'is reach_{d}_lower_bound_bp)',
             'not_above_level': 'the profile does not rise above reach_level', 'no_finite_profile': 'no finite profile'}


def readouts(near, far, size, level, window_bins, lo, hi, flank):
    """The summary readouts of one set: the reach per direction on the long window `far` (None: no anchor holds it),
    the amplitude and insulation on the near window, the bands; and the profiles with the reach on the long ones."""
    profiles = near['profiles'].assign(window_flank_bp=near['flank'], reach_bp=np.nan, reach_flag='')
    if far is not None:
        fp = far['profiles']
        reach = {d: stripe_reach(g.distance_bp.to_numpy(), g.value.to_numpy(), level, window_bins)
                 for d, g in fp.sort_values('distance_bp', kind='stable').groupby('direction', sort=False)}
        fp = fp.assign(window_flank_bp=far['flank'], reach_bp=fp.direction.map(lambda d: reach[d][0]).astype(float),
                       reach_flag=fp.direction.map(lambda d: reach[d][1]))
        profiles = pd.concat([profiles, fp], ignore_index=True)
    else:
        reach = {d: (np.nan, 'no_anchor') for d in ('5prime', '3prime')}
    summary = {}
    for d in ('5prime', '3prime'):
        f = near['profiles'].loc[(near['profiles'].direction == d) & near['profiles'].distance_bp.between(lo, hi)]
        vals = f.value.to_numpy(float)
        dist, flag = reach[d]
        summary[f'reach_{d}_bp'] = dist if flag == 'reached' else np.nan
        summary[f'reach_{d}_lower_bound_bp'] = dist if flag == 'censored' else np.nan
        summary[f'reach_{d}_flag'] = flag
        summary[f'reach_{d}_why_empty'] = (
            '' if flag == 'reached' else REACH_WHY[flag].format(d=d) if flag in REACH_WHY else
            f'no anchor holds the +-{flank:,} bp window inside its chromosome (chromosomes shorter than {2 * flank:,} bp '
            'hold none): no reach')
        summary[f'mean_oe_{d}'] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        summary[f'n_bins_{d}'] = int(np.isfinite(vals).sum())
    a, b = summary['mean_oe_3prime'], summary['mean_oe_5prime']
    summary['mean_oe_3prime_over_5prime'] = a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan
    bands, ratio = band_readouts(near, far, size, (lo, hi))
    summary.update(ratio)
    # coolpup.py 1.1.0's insulation strength of the near window's aggregate: mean of the two within-side
    # quadrants over the mean of the two cross quadrants, centre row/column kept (ignore_central 0), first two diagonals
    # left out; masked pixels are NaN and left out by its nanmean
    with np.errstate(invalid='ignore', divide='ignore'):
        summary['insulation_strength'] = float(get_insulation_strength(near['matrix'].copy(), ignore_central=0,
                                                                       ignore_diags=2))
    return summary, profiles, near['cells'], reach, bands


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    nproc = int(job.get('nproc', 1))
    size = int(clr.binsize)
    flank, near_flank = int(p['flank']), int(p['near_flank'])
    for name, value in (('flank', flank), ('near_flank', near_flank)):
        if value < size or value % size:
            raise ValueError(f'{name} ({value}) must be a positive multiple of the bin size ({size})')
    if near_flank > flank:
        raise ValueError(f'near_flank ({near_flank}) is the near window inside the long one: at most flank ({flank})')
    level, window_bins = float(p['reach_level']), int(p['reach_window_bins'])
    if not np.isfinite(level) or level <= 0:
        raise ValueError('reach_level must be a positive O/E level')
    if window_bins < 1 or window_bins % 2 == 0:
        raise ValueError('reach_window_bins must be an odd number of bins')
    if int(p['ignore_diags']) < 0:
        raise ValueError('ignore_diags must be nonnegative')
    band = p.get('band')
    lo, hi = (size, near_flank) if not band else (int(band[0]), int(band[1]))
    if lo < size or hi > near_flank or lo > hi:
        raise ValueError(f'band [{lo}, {hi}] must lie within {size}..{near_flank} bp (one bin to near_flank: the '
                         'amplitude is read in the near window)')
    chroms = list(clr.chromnames) if p['chroms'] in (None, 'all') else select_chroms(clr, p['chroms'])
    # weight NONE: the stored pixel values as they are (raw counts, or a map the authors balanced into the counts),
    # over their own expected (cooltools expected_cis clr_weight_name=None, count.avg); no balancing mask
    if p['weight'] == 'NONE':
        weight, balance_mask, col = None, 0, 'count.avg'
    else:
        weight = p['weight']
        if weight not in clr.bins().columns:
            raise ValueError(f"the map has no weight column {weight!r} (columns: "
                             f"{[c for c in clr.bins().columns if c not in ('chrom', 'start', 'end')]}); give "
                             "weight=NONE to read the stored values (raw counts or a map balanced by its authors)")
        balance_mask, col = weight_ignore_diags(clr, weight), p['expected_value_col']
    mask = max(int(p['ignore_diags']), balance_mask)
    half, half_near = flank // size, near_flank // size

    sets, unavailable = [], []
    for name, path in site_sets_of(job['inputs']):
        anchors, counts = anchors_of(path, p, clr, chroms, size, half_near)
        if anchors.empty:
            raise ValueError(f'site set {name}: no selected anchor has a complete +-{near_flank:,} bp window on the '
                             'analysed chromosomes')
        far, far_counts = anchors_of(path, p, clr, chroms, size, half)
        counts['n_complete_windows_reach'] = far_counts['n_complete_windows']
        default = None
        if near_flank != DEFAULT_NEAR:
            if DEFAULT_NEAR % size:
                unavailable.append(f'{name}: the default 100 kb near window is off the {size} bp grid')
            else:
                default = far if flank == DEFAULT_NEAR else anchors_of(path, p, clr, chroms, size, DEFAULT_NEAR // size)[0]
                if default.empty:
                    unavailable.append(f'{name}: no anchor holds the default 100 kb near window')
        sets.append((name, anchors, far, default, counts))

    # one expected for every set: cooltools expected_cis per chromosome (each chromosome its own view region, so a
    # chromosome's values do not depend on which others are in the view)
    sizes = clr.chromsizes.to_dict()
    held = {c for _, anchors, _, _, _ in sets for c in anchors.chrom}
    held.update(c for _, _, _, default, _ in sets if default is not None for c in default.chrom)
    used = [c for c in chroms if c in held]
    view = pd.DataFrame({'chrom': used, 'start': 0, 'end': [int(sizes[c]) for c in used], 'name': used})
    expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name=weight, ignore_diags=0, smooth=False,
                                      aggregate_smoothed=False, intra_only=True, nproc=nproc)
    value_cols = [c for c in ('balanced.sum', 'balanced.avg', 'count.sum', 'count.avg') if c in expected.columns]
    expected.loc[expected.dist < balance_mask, value_cols] = np.nan
    expected[col] = expected[col].where(np.isfinite(expected[col]) & (expected[col] > 0))

    summaries, all_profiles, all_cells, all_bands, per_set, notes = [], [], [], [], {}, []
    for name, anchors, far_anchors, default, counts in sets:
        matrix, support, n_windows = pile(clr, anchors, view, expected, col, weight, near_flank, mask, nproc)
        near = window(matrix, support, size, half_near)
        far, n_reach = None, 0
        if len(far_anchors):
            if flank == near_flank:
                far, n_reach = near, n_windows
            else:
                m_far, s_far, n_reach = pile(clr, far_anchors, view, expected, col, weight, flank, mask, nproc)
                far = window(m_far, s_far, size, half)
        summary, profiles, cells, reach, bands = readouts(near, far, size, level, window_bins, lo, hi, flank)
        summaries.append({'site_set': name, **summary, 'n_windows': n_windows, 'n_anchors_reach': n_reach,
                          'n_anchors_without_reach': n_windows - n_reach, 'band_low_bp': lo, 'band_high_bp': hi})
        # Re-select complete windows for the default amplitude. A long-window decade can omit eligible anchors.
        if default is not None and len(default):
            if flank == DEFAULT_NEAR:
                baseline, n_default = far, n_reach
            else:
                mat, sup, n_default = pile(clr, default, view, expected, col, weight, DEFAULT_NEAR, mask, nproc)
                baseline = window(mat, sup, size, DEFAULT_NEAR // size)
            default_bands, _ = band_readouts(baseline, None, size, (size, DEFAULT_NEAR))
            default_row = default_bands.iloc[:1].assign(band='default_near_100kb', n_windows=n_default)
            bands['n_windows'] = [n_windows] + [n_reach if far is not None else n_windows] * (len(bands) - 1)
            bands = pd.concat([bands.iloc[:1], default_row, bands.iloc[1:]], ignore_index=True)
            counts['default_near_windows_piled'] = n_default
        all_bands.append(bands.assign(site_set=name))
        all_profiles.append(profiles.assign(site_set=name))
        all_cells.append(cells.assign(site_set=name))
        per_set[name] = {**counts, 'windows_piled': n_windows, 'oriented_by_strand': 'strand' in anchors,
                         'reach': {d: {'distance_bp': reach[d][0], 'flag': reach[d][1]} for d in reach}}
        tag = '' if name == 'sites' else f'{name}: '
        if counts['n_selected'] - len(anchors):
            notes.append(f'{tag}{counts["n_selected"] - len(anchors)} of {counts["n_selected"]} selected anchors are off '
                         f'the analysed chromosomes or within {near_flank:,} bp of a chromosome end, and are not piled up')
        if n_windows - n_reach:
            notes.append(f'{tag}{n_windows - n_reach} of the {n_windows} anchors piled up lie within {flank:,} bp of a '
                         'chromosome end: the reach is read on the other ' + f'{n_reach}' + ' (n_anchors_reach), the '
                         f'amplitude and insulation on all {n_windows}')
        for d in reach:
            if reach[d][1] == 'censored':
                notes.append(f'{tag}the {d} profile stays above O/E {level} to its last supported distance: its reach '
                             f'is a lower bound ({reach[d][0]:,.0f} bp), in reach_{d}_lower_bound_bp; widen flank to '
                             'read it')
    if weight is None:
        notes.append('weight NONE: the stored pixel values over their own expected (count.avg), not ICE-balanced '
                     'contacts; compare only with maps read the same way')
    pd.DataFrame(summaries).to_csv(out / 'summary.tsv', sep='\t', index=False)
    pd.concat(all_profiles, ignore_index=True).to_csv(out / 'profiles.tsv', sep='\t', index=False)
    pd.concat(all_cells, ignore_index=True).to_csv(out / 'aggregate.tsv', sep='\t', index=False)
    bands = pd.concat(all_bands, ignore_index=True)
    bands[['site_set'] + [c for c in bands.columns if c != 'site_set']].to_csv(out / 'bands.tsv', sep='\t', index=False)
    facts = {'site_sets': per_set, 'bin_size': size, 'window_bins': int(2 * half + 1), 'min_diag': mask,
             'min_diag_source': (f'max(ignore_diags {int(p["ignore_diags"])}, bins/{weight}.ignore_diags {balance_mask})'
                                 if weight else f'ignore_diags {int(p["ignore_diags"])} (weight NONE: no balancing mask)'),
             'near_window_bins': int(2 * half_near + 1),
             'windows': (f'reach on the +-{flank:,} bp window (flank), the amplitude (mean_oe_*), insulation_strength '
                         f'and aggregate.tsv on the +-{near_flank:,} bp window (near_flank), each over the anchors '
                         'whose window lies inside their chromosome'),
             'weight': p['weight'], 'expected_value_col': col, 'reach_level': level, 'reach_window_bins': window_bins,
             'seconds': timer.seconds()}
    if unavailable:
        facts['on_these_data'] = unavailable
    write_result(job, tables={'summary': out / 'summary.tsv', 'profiles': out / 'profiles.tsv',
                              'aggregate': out / 'aggregate.tsv', 'bands': out / 'bands.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
