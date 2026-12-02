"""decay_curve: one map's contact probability versus distance P(s), its log-log derivative and the local maxima of the
derivative (cooltools expected_cis + logbin_expected + combine_binned_expected).

Inputs: map (cooler URI). Params: see measures/decay_curve.yaml.

Default reading (peak_reading local_maxima): curve, derivative, and every strict interior local maximum of the derivative
with its prominence, noise and `reliable` flag; no single peak is named. peak_reading derivative_remark names one peak of
the derivative (the highest local maximum at least reliability_factor x noise, else the highest one); ps_peak reads a local maximum of P(s) itself in geometric bins of ratio
ps_bin_ratio (balanced and/or raw counts over valid / possible pairs).

First screen (summary.tsv, the same in every peak_reading): for the derivative and for P(s) itself on balanced and on raw
counts, the local maximum with the largest prominence over its noise, at which distance and by how much
(deriv_max_*, ps_max_balanced_*, ps_max_raw_*), and the slope maximum below 1 Mb (deriv_max_below_1mb_*). P(s) maxima
on a pooling step (step_share >= ps_step_share) are left out, and so are those past the tail start (half the N50 of
the chosen chromosomes, _decay.tail_start) when peak_range is null: past it every pair joins loci near the two ends of
a chromosome. They stay in ps_maxima.tsv (past_tail_start); a row with none left before it says why
(ps_max_<counts>_why_empty).
ps_counts defaults to both counts: balanced P(s) is the reading the
rest of the library uses; raw counts over possible pairs is the P(s) Gibcus et al. 2018 describe, and in recorded runs
the two put a maximum at different distances.

cumulative (off by default): cumulative.tsv, the share of the raw cis contacts at a bin separation of at most s, from the
stored counts of every diagonal (cooltools expected_cis clr_weight_name=None, ignore_diags 0, count.sum pooled over
chromosomes and cumulated; numpy cumsum). The whole curve, not cut to distance_range.

Outputs: curve.tsv, derivative.tsv, maxima.tsv, peaks.tsv, ps_curve.tsv, ps_maxima.tsv, ps_peaks.tsv, summary.tsv
(cumulative.tsv with cumulative)."""
import cooler
import cooltools
import numpy as np
import pandas as pd

import _decay as D
from _hic import Timer, read_job, select_chroms, weight_facts, write_result

PEAK_COLUMNS = ['peak_bp', 'peak_slope', 'search_low_bp', 'search_high_bp', 'n_points', 'not_evaluable', 'n', 'min_n',
                'prominence', 'noise', 'prominence_over_noise', 'reliable', 'selected_reliability', 'selected_by']
# deriv_max_below_1mb_*: the slope maxima below this distance (the upper end of decay_slope's loop-scale range)
BELOW_BP = 1e6
PS_PEAK_COLUMNS = [*D.PEAK_COLUMNS, 'prominence', 'noise', 'prominence_over_noise', 'reliable', 'counts', 'bin_ratio',
                   'selected_reliability']


def pair(value, name):
    if value is None:
        return None
    if len(value) != 2 or not 0 < float(value[0]) < float(value[1]):
        raise ValueError(f'{name} takes two increasing positive distances in bp, got {value!r}')
    return float(value[0]), float(value[1])


def second_diagonal(clr, view, expected, p, bounds, peak_range, factor, nproc, cap=np.inf):
    interpret = p['peak_reading'] == 'ps_peak'
    rows, all_maxima, curves = [], [], []
    for counts in p['ps_counts'] or ['balanced']:
        if counts not in ('balanced', 'raw'):
            raise ValueError(f"ps_counts lists 'balanced' and/or 'raw', got {counts!r}")
        table = expected if counts == 'balanced' else cooltools.expected_cis(
            clr, view_df=view, clr_weight_name=None, ignore_diags=int(p['ignore_diags']), nproc=nproc)
        curve = D.binned_ps(table, clr.binsize, int(p['ignore_diags']), float(p['ps_bin_ratio']), counts,
                            float(p['ps_min_nvalid']))
        if bounds is not None:
            curve = curve.loc[curve.distance_bp.between(*bounds)].reset_index(drop=True)
        lo, hi = peak_range if peak_range is not None else (
            (curve.distance_bp.min(), curve.distance_bp.max()) if len(curve) else (np.nan, np.nan))
        window, step = int(p['ps_noise_window']), float(p['ps_step_share'])
        if interpret:
            # the named peak is searched up to the tail start unless the caller set the range
            row, maxima = D.ps_peak(curve, lo, min(hi, cap) if peak_range is None else hi, factor, window, step)
            row.update(D.reliability_of_selected(maxima), counts=counts, bin_ratio=float(p['ps_bin_ratio']))
            row['selected_reliability'] = 'reliable' if np.isfinite(row['peak_bp']) else 'no_peak'
            rows.append(row)
        else:
            maxima, _ = D.ps_maxima(curve, lo, hi, factor, window, step, select_peak=False)
        all_maxima.append(maxima.assign(counts=counts))
        curves.append(curve.assign(counts=counts))
    return (pd.DataFrame(rows, columns=PS_PEAK_COLUMNS), pd.concat(all_maxima, ignore_index=True),
            pd.concat(curves, ignore_index=True))


def cumulative_share(clr, view, nproc):
    """Raw cis contacts per bin separation pooled over the view's chromosomes, and their cumulative share."""
    table = cooltools.expected_cis(clr, view_df=view, clr_weight_name=None, ignore_diags=0, nproc=nproc)
    per = table.groupby('dist', as_index=False)['count.sum'].sum().sort_values('dist')
    total = float(per['count.sum'].sum())
    counts = per['count.sum'].to_numpy(float)
    return pd.DataFrame({'separation_bins': per['dist'].to_numpy(int),
                         'separation_bp': per['dist'].to_numpy(np.int64) * int(clr.binsize),
                         'contacts': counts, 'cumulative_contacts': np.cumsum(counts),
                         'cumulative_share': np.cumsum(counts) / total if total else np.nan})


def top_maximum(maxima, prefix, column):
    """{prefix_bp, prefix_prominence_over_noise} of the local maximum with the largest prominence over its noise (NaN
    when there is none)."""
    empty = {f'{prefix}_bp': np.nan, f'{prefix}_prominence_over_noise': np.nan}
    if maxima is None or not len(maxima):
        return empty
    ratio = pd.to_numeric(maxima.prominence_over_noise, errors='coerce')
    if not ratio.notna().any():
        return empty
    row = maxima.loc[ratio.idxmax()]
    return {f'{prefix}_bp': float(row[column]), f'{prefix}_prominence_over_noise': float(ratio.max())}


def ps_max_summary(ps_max, counts, step, cap, capped=True):
    """ps_max_<counts>_*: the P(s) maximum of one counts that stands highest above its noise, leaving out maxima on a
    pooling step and, when `capped` (peak_range null), those past the tail start `cap`; and ps_max_<counts>_why_empty:
    why it is empty by definition when its only maxima lie past the tail start (pairs there join the two ends of a
    chromosome). A curve with no maximum at all stays an empty cell with no reason: a value not found."""
    part = ps_max.loc[ps_max.counts.eq(counts)] if len(ps_max) else ps_max
    if len(part):
        part = part.loc[part.step_share.fillna(0) < step]
    past = part.loc[part.past_tail_start.astype(bool)] if len(part) and capped else part.iloc[:0]
    part = part.loc[~part.index.isin(past.index)] if len(part) else part
    out = top_maximum(part, f'ps_max_{counts}', 'peak_bp')
    out[f'ps_max_{counts}_why_empty'] = (
        f'its {len(past)} local maxima lie past the tail start {cap:.0f} bp (half the N50 of the chosen chromosomes), '
        'where pairs join the two ends of a chromosome' if len(past) and not len(part) else '')
    return out


def below_maximum(maxima, supported):
    """deriv_max_below_1mb_*: the slope maximum below BELOW_BP with the largest prominence over its noise (at fine bins
    the most prominent maximum overall can be a bump at several Mb, and the loop-scale shoulder is then in maxima.tsv
    only), and deriv_below_1mb_why_empty, why there is none."""
    below = maxima.loc[pd.to_numeric(maxima.peak_bp, errors='coerce').lt(BELOW_BP)] if len(maxima) else maxima
    out = top_maximum(below, 'deriv_max_below_1mb', 'peak_bp')
    out['deriv_below_1mb_why_empty'] = '' if np.isfinite(out['deriv_max_below_1mb_bp']) else (
        f'no local maximum of the slope below {BELOW_BP:.0f} bp: the slope starts at '
        f'{supported.distance_bp.min():.0f} bp and has {len(maxima)} local maxima in the search range, all past it'
        if len(supported) else 'no slope in the search range')
    return out


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    nproc = int(job.get('nproc', 1))
    clr = D.open_map(job['inputs']['map'], p['resolution'], cooler)
    chroms = D.pick_chroms(clr, p['chroms'], select_chroms)
    view = D.chrom_view(clr, chroms)
    density, ignore = int(p['bins_per_decade']), int(p['ignore_diags'])
    sigma, anchor = float(p['derivative_smoothing_sigma']), p['normalize_at_bp']
    bounds, peak_range = pair(p['distance_range'], 'distance_range'), pair(p['peak_range'], 'peak_range')
    if density < 1 or ignore < 0 or not np.isfinite(sigma) or sigma < 0:
        raise ValueError('bins_per_decade must be positive, and ignore_diags and derivative_smoothing_sigma nonnegative')
    if anchor is not None and float(anchor) <= 0:
        raise ValueError('normalize_at_bp must be positive')
    weight, notes = p['weight'], []
    if weight not in clr.bins().columns:
        notes.append(f'No {weight!r} column in the map: the curve is P(s) of the stored pixel values over possible pairs '
                     '(cooltools expected_cis clr_weight_name=None), not balanced contacts; balanced_ps holds that curve.')
        weight = None
        if 'balanced' in (p['ps_counts'] or ['balanced']):
            p = dict(p, ps_counts=[c for c in p['ps_counts'] or [] if c != 'balanced'] or ['raw'])
            notes.append('The balanced P(s) reading needs balancing weights; only the raw (stored-value) P(s) is given.')
    expected, curve, derivative = D.balanced_curve(clr, view, weight, ignore, density, sigma, nproc)
    divisor = 1.0
    if anchor is not None:
        support = curve.loc[np.isfinite(curve.balanced_ps) & curve.balanced_ps.gt(0)]
        d = support.distance_bp.to_numpy()
        if not len(d) or not d[0] <= float(anchor) <= d[-1]:
            raise ValueError(f'normalize_at_bp={anchor} is outside the log-bin centres of this map ({d[:1]}..{d[-1:]})')
        divisor = float(np.exp(np.interp(np.log(float(anchor)), np.log(d), np.log(support.balanced_ps))))
    curve['ps'] = curve['balanced_ps'] / divisor
    if bounds is not None:
        curve = curve.loc[curve.distance_bp.between(*bounds)].copy()
        derivative = derivative.loc[derivative.distance_bp.between(*bounds)].copy()
    supported = derivative.loc[np.isfinite(derivative.slope)]
    lo, hi = peak_range if peak_range is not None else (supported.distance_bp.min(), supported.distance_bp.max())
    factor = float(p['reliability_factor'])
    if p['peak_reading'] == 'local_maxima':
        maxima = D.local_maxima(supported, lo, hi, factor, 'none')
        peaks = pd.DataFrame(columns=PEAK_COLUMNS)
    else:
        row, maxima = D.derivative_peak(supported, lo, hi, factor, 'reliable', 'local')
        peaks = pd.DataFrame([row])[PEAK_COLUMNS]
    cap = D.tail_start(clr.chromsizes[chroms])
    ps_row, ps_max, ps_curve = second_diagonal(clr, view, expected, p, bounds, peak_range, factor, nproc, cap)
    if len(ps_max):
        ps_max['past_tail_start'] = pd.to_numeric(ps_max.peak_bp, errors='coerce').gt(cap)
    # the reliable flag (reliability_factor x noise, a library rule) stays in maxima.tsv and peaks.tsv, not here
    summary = dict(n_curve_bins=len(curve), n_maxima=len(maxima),
                   peak_bp=float(peaks.peak_bp.iloc[0]) if len(peaks) else np.nan,
                   ps_peak_bp=float(ps_row.peak_bp.iloc[0]) if len(ps_row) else np.nan)
    # first-screen readings, the same in every peak_reading: the local maximum that stands highest above its own noise,
    # with that ratio, for the derivative and for P(s) itself on each counts (none is named a peak; the ratio says how
    # far it stands out of the curve's scatter)
    summary.update(top_maximum(maxima, 'deriv_max', 'peak_bp'))
    summary.update(below_maximum(maxima, supported))
    for counts in ('balanced', 'raw'):
        summary.update(ps_max_summary(ps_max, counts, float(p['ps_step_share']), cap, peak_range is None))
    tables = {}
    frames = [('curve', curve), ('derivative', derivative), ('maxima', maxima), ('peaks', peaks),
              ('ps_curve', ps_curve), ('ps_maxima', ps_max), ('ps_peaks', ps_row), ('summary', pd.DataFrame([summary]))]
    if p['cumulative']:
        frames.append(('cumulative', cumulative_share(clr, view, nproc)))
    for name, frame in frames:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    facts = dict(bin_size=int(clr.binsize), chroms=chroms, n_chroms=len(chroms), weight=p['weight'],
                 ignore_diags=ignore, bins_per_decade=density, derivative_smoothing_sigma=sigma,
                 normalization_bp=anchor, normalization_divisor=divisor, search_range_bp=[lo, hi], tail_start_bp=cap,
                 cis_contacts_balanced=float(expected['balanced.sum'].sum()) if weight else None, seconds=timer.seconds(),
                 curve_counts='balanced' if weight else 'stored values (no weight column)',
                 weights=weight_facts(clr, weight, chroms) if weight else None,
                 tool=f'cooltools {cooltools.__version__} expected_cis (view chrom, ignore_diags {ignore}), '
                      f'logbin_expected ({density} per decade), combine_binned_expected '
                      f'(robust_gauss_filter sigma {sigma:g} on the derivative)')
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
