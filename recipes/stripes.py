"""site_stripe_profile: fixed-flank on-diagonal O/E pileup at 1D anchor sets, the two directional stripe profiles of
each and how far each reaches (coolpup.py 1.1.0 local pileup).

Inputs: map (cooler URI); sites: a BED / narrowPeak / headed table of 1D sites (chrom start end ...), or site_sets:
named files {name: path}, each set piled on its own with the same parameters and one expected.
Params: chroms, weight (a weight column, or NONE for the stored values), flank, top_n, rank_column, summit_column, strand_column, ignore_diags, reach_level,
reach_window_bins, band.

Steps:
1. anchors: the top_n sites by rank_column (descending; ties by chrom, start, end) are taken before the chromosome
   restriction; each anchor is the summit (start + summit offset) or the interval midpoint, one base long; with a
   strand column (+/-) minus-strand windows are turned (coolpup.py flip_negative_strand);
2. anchors on the analysed chromosomes with a complete window (+-flank inside the chromosome) are kept;
3. expected: cooltools expected_cis per chromosome (unsmoothed balanced.avg, values below the weight's ignore_diags
   missing, values <= 0 missing), once for the chromosomes with anchors of any set; weight NONE: the stored values
   (clr_weight_name None) over count.avg, no balancing mask;
4. coolpuppy.coolpup.pileup(local=True) with min_diag = max(ignore_diags, the weight's ignore_diags): each window
   divided by the expected before averaging; the aggregate as float32 (as the coolpup.py .clpy file), support mirrored;
5. profiles: the centre row toward lower coordinates (5prime) and the centre column toward higher coordinates (3prime),
   distances 1..flank bins; reach per direction: the first distance after the highest point of the centred
   reach_window_bins running mean where that mean is at or below reach_level (flags reached, censored,
   not_above_level, no_finite_profile).

6. bands.tsv: the equal-weight mean O/E of each direction over the band the summary reads (band summary: band=, or
   one bin to the flank) and over each decade band of distance (the window cut at the powers of ten: one bin to
   10 kb, 10-100 kb, 100 kb-1 Mb, 1 Mb to the flank; a band holds low <= d < high, the last one the flank too);
   far_near_<direction> in the summary = the farthest decade band with a value over the nearest one (the profile's
   shape, beside where it crosses reach_level).

7. insulation_strength of the aggregate: coolpuppy.lib.numutils.get_insulation_strength(
   aggregate, ignore_central=0, ignore_diags=2), the within-side quadrants' mean over the cross quadrants' mean.

Outputs: summary.tsv (one row per site set: site_set, reach and mean O/E per direction, insulation_strength),
profiles.tsv, aggregate.tsv and bands.tsv (with a site_set column)."""
import cooler
import cooltools
import numpy as np
import pandas as pd
from coolpuppy import coolpup
from coolpuppy.lib.numutils import get_insulation_strength

from _hic import Timer, name_map, read_job, select_chroms, weight_ignore_diags, write_result

NARROWPEAK = ['chrom', 'start', 'end', 'name', 'score', 'strand', 'signalValue', 'pValue', 'qValue', 'peak']
COORDS = ['chrom', 'start', 'end']
REACH_FLAGS = ('reached', 'censored', 'not_above_level', 'no_finite_profile')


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
    mapping = name_map(anchors.chrom.unique(), clr.chromnames)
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


def pile(clr, anchors, view, expected, col, weight, flank, mask):
    """coolpup.py local O/E pileup of one anchor set: (matrix with unsupported pixels NaN, mirrored counts, n)."""
    row = coolpup.pileup(clr, anchors, features_format='bed', view_df=view, expected_df=expected,
                         expected_value_col=col, clr_weight_name=weight, flank=flank, min_diag=mask,
                         flip_negative_strand='strand' in anchors, local=True, nproc=1).iloc[0]
    matrix = np.asarray(row['data'], dtype=np.float32).astype(float)    # coolpup.py writes O/E as float32 (.clpy)
    counts = np.asarray(row['num'], dtype=int)
    counts = np.maximum(counts, counts.T)                                # local pileups mirror the upper triangle
    return np.where(counts > 0, matrix, np.nan), counts, int(row['n'])


def decade_bands(size, flank):
    """[(low, high)]: the window cut at the powers of ten of distance (10 kb, 100 kb, 1 Mb, ...), one bin to the flank;
    a band holds the distances low <= d < high, the last one the flank too."""
    edges = [size] + [10 ** k for k in range(1, 12) if size < 10 ** k < flank] + [flank]
    return list(zip(edges[:-1], edges[1:]))


def band_readouts(profiles, size, flank, summary_band):
    """Per decade band the equal-weight mean O/E of each direction (bands.tsv, band = 'low-high' in bp), after a row
    band = summary for the band the summary's mean_oe_* average (summary_band: band=, else the whole window); per
    direction far_near: the mean of the farthest decade band with a value over that of the nearest one."""
    bands = decade_bands(size, flank)
    rows = []

    def means(row, keep):
        for d in ('5prime', '3prime'):
            vals = profiles.loc[(profiles.direction == d) & keep, 'value'].to_numpy(float)
            row[f'mean_oe_{d}'] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            row[f'n_bins_{d}'] = int(np.isfinite(vals).sum())
        return row
    lo, hi = summary_band
    rows.append(means({'band': 'summary', 'band_low_bp': lo, 'band_high_bp': hi}, profiles.distance_bp.between(lo, hi)))
    for lo, hi in bands:
        keep = (profiles.distance_bp >= lo) & ((profiles.distance_bp < hi) | ((hi == flank) & (profiles.distance_bp == hi)))
        rows.append(means({'band': f'{lo}-{hi}', 'band_low_bp': lo, 'band_high_bp': hi}, keep))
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


def readouts(matrix, counts, size, half, level, window, lo, hi):
    """The profiles, reach per direction and the summary readouts of one aggregate."""
    profiles = profiles_from(matrix, counts, size)
    reach = {d: stripe_reach(f.distance_bp.to_numpy(), f.value.to_numpy(), level, window)
             for d, f in profiles.sort_values('distance_bp', kind='stable').groupby('direction', sort=False)}
    profiles['reach_bp'] = profiles.direction.map(lambda d: reach[d][0]).astype(float)
    profiles['reach_flag'] = profiles.direction.map(lambda d: reach[d][1])
    summary = {}
    for d in ('5prime', '3prime'):
        f = profiles.loc[(profiles.direction == d) & profiles.distance_bp.between(lo, hi)]
        vals = f.value.to_numpy(float)
        dist, flag = reach[d]
        summary[f'reach_{d}_bp'] = dist if flag == 'reached' else np.nan
        summary[f'reach_{d}_lower_bound_bp'] = dist if flag == 'censored' else np.nan
        summary[f'reach_{d}_flag'] = flag
        summary[f'mean_oe_{d}'] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        summary[f'n_bins_{d}'] = int(np.isfinite(vals).sum())
    a, b = summary['mean_oe_3prime'], summary['mean_oe_5prime']
    summary['mean_oe_3prime_over_5prime'] = a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan
    bands, ratio = band_readouts(profiles, size, half * size, (lo, hi))
    summary.update(ratio)
    # coolpup.py 1.1.0's insulation strength of the aggregate: mean of the two within-side
    # quadrants over the mean of the two cross quadrants, centre row/column kept (ignore_central 0), first two diagonals
    # left out; masked pixels are NaN and left out by its nanmean
    with np.errstate(invalid='ignore', divide='ignore'):
        summary['insulation_strength'] = float(get_insulation_strength(matrix.copy(), ignore_central=0, ignore_diags=2))
    offsets = np.arange(-half, half + 1) * size
    rows_bp, cols_bp = np.meshgrid(offsets, offsets, indexing='ij')
    cells = pd.DataFrame(dict(offset_row_bp=rows_bp.ravel(), offset_col_bp=cols_bp.ravel(), value=matrix.ravel(),
                              n_valid=counts.ravel()))
    return summary, profiles, cells, reach, bands


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    size = int(clr.binsize)
    flank = int(p['flank'])
    if flank < size or flank % size:
        raise ValueError(f'flank ({flank}) must be a positive multiple of the bin size ({size})')
    level, window = float(p['reach_level']), int(p['reach_window_bins'])
    if not np.isfinite(level) or level <= 0:
        raise ValueError('reach_level must be a positive O/E level')
    if window < 1 or window % 2 == 0:
        raise ValueError('reach_window_bins must be an odd number of bins')
    if int(p['ignore_diags']) < 0:
        raise ValueError('ignore_diags must be nonnegative')
    band = p.get('band')
    lo, hi = (size, flank) if not band else (int(band[0]), int(band[1]))
    if lo < size or hi > flank or lo > hi:
        raise ValueError(f'band [{lo}, {hi}] must lie within {size}..{flank} bp (one bin to the flank)')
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
    half = flank // size

    sets = []
    for name, path in site_sets_of(job['inputs']):
        anchors, counts = anchors_of(path, p, clr, chroms, size, half)
        if anchors.empty:
            raise ValueError(f'site set {name}: no selected anchor has a complete stripe window on the analysed '
                             'chromosomes')
        sets.append((name, anchors, counts))

    # one expected for every set: cooltools expected_cis per chromosome (each chromosome its own view region, so a
    # chromosome's values do not depend on which others are in the view)
    sizes = clr.chromsizes.to_dict()
    held = set().union(*[set(a.chrom) for _, a, _ in sets])
    used = [c for c in chroms if c in held]
    view = pd.DataFrame({'chrom': used, 'start': 0, 'end': [int(sizes[c]) for c in used], 'name': used})
    expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name=weight, ignore_diags=0, smooth=False,
                                      aggregate_smoothed=False, intra_only=True, nproc=int(job.get('nproc', 1)))
    value_cols = [c for c in ('balanced.sum', 'balanced.avg', 'count.sum', 'count.avg') if c in expected.columns]
    expected.loc[expected.dist < balance_mask, value_cols] = np.nan
    expected[col] = expected[col].where(np.isfinite(expected[col]) & (expected[col] > 0))

    summaries, all_profiles, all_cells, all_bands, per_set, notes = [], [], [], [], {}, []
    for name, anchors, counts in sets:
        matrix, support, n_windows = pile(clr, anchors, view, expected, col, weight, flank, mask)
        summary, profiles, cells, reach, bands = readouts(matrix, support, size, half, level, window, lo, hi)
        summaries.append({'site_set': name, **summary, 'n_windows': n_windows, 'band_low_bp': lo, 'band_high_bp': hi})
        all_bands.append(bands.assign(site_set=name))
        all_profiles.append(profiles.assign(site_set=name))
        all_cells.append(cells.assign(site_set=name))
        per_set[name] = {**counts, 'windows_piled': n_windows, 'oriented_by_strand': 'strand' in anchors,
                         'reach': {d: {'distance_bp': reach[d][0], 'flag': reach[d][1]} for d in reach}}
        tag = '' if name == 'sites' else f'{name}: '
        if counts['n_selected'] - len(anchors):
            notes.append(f'{tag}{counts["n_selected"] - len(anchors)} of {counts["n_selected"]} selected anchors are off '
                         f'the analysed chromosomes or within {flank:,} bp of a chromosome end, and are not piled up')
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
             'weight': p['weight'], 'expected_value_col': col, 'reach_level': level, 'reach_window_bins': window,
             'seconds': timer.seconds()}
    write_result(job, tables={'summary': out / 'summary.tsv', 'profiles': out / 'profiles.tsv',
                              'aggregate': out / 'aggregate.tsv', 'bands': out / 'bands.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
