"""Per-sample contact decay and local maxima, with opt-in P(s) and derivative peak interpretations."""
from dataclasses import replace

import cooler
import cooltools
import numpy as np
import pandas as pd
from cooltools.api.expected import combine_binned_expected, logbin_expected
from cooltools.lib.numutils import robust_gauss_filter

from ._common import chrom_view, one, outputs, write_table
from .derivative_maxima import (MAXIMA_COLUMNS, MIN_POINTS, RELIABILITY_FACTOR, empty_maxima, maxima_table,  # noqa: F401
                                reliability_of_selected, too_few_points)
from .loop_size_from_decay import peak
from .ps_peak import MIN_NVALID, NOISE_WINDOW, RATIO, STEP_SHARE, PEAK_COLUMNS, binned_ps, ps_maxima, ps_peak


def local_maxima(derivative, lo, hi, factor=RELIABILITY_FACTOR, select='reliable'):
    """Every strict interior local maximum of the slope in [lo, hi] with its prominence, the noise of the slope and `reliable`
    (the rule is derivative_maxima.maxima_table, shared with loop_size_from_decay). The position is the parabola through the bin and
    its two neighbours. `selected` marks the maximum the peaks table reports: with select='reliable' the highest reliable maximum
    (the highest one, reliable=False, when none is reliable), with 'highest' the highest maximum as before."""
    inside = derivative.loc[derivative.distance_bp.between(lo, hi)]

    def place(k):
        top = inside.iloc[k - 1:k + 2].assign(low_bp=lambda f: f.distance_bp, high_bp=lambda f: f.distance_bp)
        bp, slope, _, _ = peak(top, lo, hi)
        return bp, slope
    return maxima_table(inside.distance_bp.to_numpy(), inside.slope.to_numpy(), place, factor, select=select)


def local_maximum(derivative, lo, hi, factor=RELIABILITY_FACTOR, select='reliable'):
    """(peak_bp, peak_slope, n_points, why): the selected local maximum of the derivative in [lo, hi] (see `local_maxima`)."""
    y = derivative.loc[derivative.distance_bp.between(lo, hi)].slope.to_numpy()
    if short := too_few_points(len(y)):
        return np.nan, np.nan, len(y), short['not_evaluable']
    maxima = local_maxima(derivative, lo, hi, factor, select)
    if maxima.empty:
        return np.nan, np.nan, len(y), 'no interior local maximum with two neighbours in the search range'
    chosen = maxima.loc[maxima.selected].iloc[0]
    return chosen.peak_bp, chosen.peak_slope, len(y), ''


def global_maximum(derivative, lo, hi):
    inside = derivative.loc[derivative.distance_bp.between(lo, hi)]
    if inside.empty:
        return np.nan, np.nan, 0, too_few_points(0)['not_evaluable']
    y = inside.slope.to_numpy()
    top = y.argmax()
    if 0 < top < len(y) - 1 and y[top - 1] < y[top] > y[top + 1]:
        return local_maximum(derivative, lo, hi, select='highest')      # the literal global maximum, whatever its reliability
    return inside.distance_bp.iloc[top], y[top], len(y), ''


def second_diagonal(ctx, clr, view, expected, params, bounds, peak_range, factor):
    """The P(s)-peak reading (ps_peak.py) on the requested counts, one row of each in every table (the `counts` column): `balanced` reuses the
    balanced expected of the run (balanced contacts over valid pairs: the library's reading, cooltools' practice); `raw` reads the
    raw counts over the POSSIBLE pairs (Gibcus 2018), a second pass of expected_cis without the balancing weights, where cooltools
    masks no bad bin so n_valid is the number of possible pairs of the diagonal. The raw pass runs only when requested."""
    ratio = params.get('ps_bin_ratio', RATIO)
    interpret = params.get('peak_reading', 'local_maxima') == 'ps_peak'
    rows, all_maxima, curves = [], [], []
    for counts in params.get('ps_counts') or ('balanced',):
        table = expected if counts == 'balanced' else cooltools.expected_cis(
            clr, view_df=view, clr_weight_name=None, ignore_diags=params['ignore_diags'], nproc=ctx.nproc)
        curve = binned_ps(table, clr.binsize, params['ignore_diags'], ratio, counts, params.get('ps_min_nvalid', MIN_NVALID))
        if bounds is not None:
            curve = curve.loc[curve.distance_bp.between(*bounds)].reset_index(drop=True)
        lo, hi = peak_range if peak_range is not None else ((curve.distance_bp.min(), curve.distance_bp.max()) if len(curve) else (np.nan, np.nan))
        window, step = params.get('ps_noise_window', NOISE_WINDOW), params.get('ps_step_share', STEP_SHARE)
        if interpret:
            row, maxima = ps_peak(curve, lo, hi, factor, window, step)
            row.update(reliability_of_selected(maxima), counts=counts, bin_ratio=ratio)
            row['selected_reliability'] = 'reliable' if np.isfinite(row['peak_bp']) else 'no_peak'
            rows.append(row)
        else:
            maxima, _ = ps_maxima(curve, lo, hi, factor, window, step, select_peak=False)
        all_maxima.append(maxima.assign(counts=counts))
        curves.append(curve.assign(counts=counts))
    columns = [*PEAK_COLUMNS, 'prominence', 'noise', 'prominence_over_noise', 'reliable',
               'counts', 'bin_ratio', 'selected_reliability']
    return pd.DataFrame(rows, columns=columns), pd.concat(all_maxima, ignore_index=True), pd.concat(curves, ignore_index=True)


def run(ctx, inputs, params):
    matrix = one(inputs, 'matrix')
    clr = cooler.Cooler(matrix.uri)
    view = chrom_view(clr)
    if params['chroms']:
        view = view.loc[view.chrom.isin(params['chroms'])].reset_index(drop=True)

    density, ignore = params['bins_per_decade'], params['ignore_diags']
    sigma, anchor = params['derivative_smoothing_sigma'], params['normalize_at_bp']
    peak_range = params['peak_range']
    bounds = params['distance_range']
    if density < 1 or ignore < 0 or not np.isfinite(sigma) or sigma < 0:
        raise ValueError('bins_per_decade must be positive, and ignore_diags and derivative_smoothing_sigma nonnegative')
    if any(r is not None and (len(r) != 2 or not 0 < r[0] < r[1]) for r in (bounds, peak_range)):
        raise ValueError('distance_range and peak_range take two increasing positive distances in bp')
    if anchor is not None and anchor <= 0:
        raise ValueError('normalize_at_bp must be positive')

    expected = cooltools.expected_cis(clr, view_df=view, clr_weight_name=params['weight'],
                                     ignore_diags=ignore, nproc=ctx.nproc)
    try:
        binned, _, _ = logbin_expected(expected, bins_per_order_magnitude=density)
    except ValueError as error:
        if str(error) != 'No objects to concatenate':
            raise
        binned = pd.DataFrame()

    curve = pd.DataFrame(columns=['dist_bin_id', 'distance_bp', 'n_valid', 'balanced_ps'], dtype=float)
    derivative = pd.DataFrame(columns=['dist_bin_id', 'distance_bp', 'n_valid', 'slope'], dtype=float)
    if not binned.empty:
        if sigma:
            combined, slope = combine_binned_expected(
                binned, der_smooth_function_combined=lambda values: robust_gauss_filter(values, sigma))
        else:
            combined, slope = combine_binned_expected(binned, der_smooth_function_combined=np.copy)
        curve = combined.rename(columns={'balanced.avg': 'balanced_ps'})
        derivative = slope.copy()
        for frame in (curve, derivative):
            frame['distance_bp'] = frame.pop('dist.avg') * clr.binsize
        curve['low_bp'] = curve.pop('dist_bin_start') * clr.binsize
        curve['high_bp'] = curve.pop('dist_bin_end') * clr.binsize
        curve = curve[['dist_bin_id', 'distance_bp', 'low_bp', 'high_bp', 'n_valid', 'balanced_ps']]

    divisor = 1.0
    if anchor is not None:
        support = curve.loc[np.isfinite(curve.balanced_ps) & curve.balanced_ps.gt(0)]
        distances = support.distance_bp.to_numpy()
        if not len(distances) or not distances[0] <= anchor <= distances[-1]:
            raise ValueError(f'normalize_at_bp={anchor} is outside the supported log-bin centers for {matrix.facts["sample"]}')
        divisor = float(np.exp(np.interp(np.log(anchor), np.log(distances), np.log(support.balanced_ps))))
    curve['ps'] = curve['balanced_ps'] / divisor
    for column in ('low_bp', 'high_bp'):
        if column not in curve:
            curve[column] = pd.Series(dtype=float)

    if bounds is not None:
        curve = curve.loc[curve.distance_bp.between(*bounds)].copy()
        derivative = derivative.loc[derivative.distance_bp.between(*bounds)].copy()
    supported = derivative.loc[np.isfinite(derivative.slope)]
    lo, hi = peak_range if peak_range is not None else (supported.distance_bp.min(), supported.distance_bp.max())
    factor = params.get('reliability_factor', RELIABILITY_FACTOR)
    selection = params.get('peak_selection', 'reliable')
    if selection not in ('reliable', 'highest'):
        raise ValueError("peak_selection is 'reliable' or 'highest'")
    columns = ['peak_bp', 'peak_slope', 'search_low_bp', 'search_high_bp', 'n_points', 'not_evaluable', 'n',
               'min_n', 'prominence', 'noise', 'prominence_over_noise', 'reliable', 'selected_reliability', 'selected_by']
    reason = ''
    if params.get('peak_reading', 'local_maxima') == 'local_maxima':
        maxima = local_maxima(supported, lo, hi, factor, 'none')
        peaks = pd.DataFrame(columns=columns)
    else:
        is_global = params.get('peak_mode') == 'global'
        pick_peak = global_maximum if is_global else (lambda d, a, b: local_maximum(d, a, b, factor, selection))
        bp, height, n, reason = pick_peak(supported, lo, hi)
        maxima = local_maxima(supported, lo, hi, factor, 'highest' if is_global else selection)
        if is_global and maxima.selected.any() and not np.isclose(bp, float(maxima.loc[maxima.selected, 'peak_bp'].iloc[0])):
            maxima['selected'] = False       # the global maximum sits at an end or on a tie: no interior maximum is the reported peak
        beside = reliability_of_selected(maxima)
        status = 'no_peak' if not np.isfinite(bp) else ('reliable' if beside['reliable'] else 'not_reliable')
        peaks = pd.DataFrame([dict(peak_bp=bp, peak_slope=height, search_low_bp=lo, search_high_bp=hi,
                                   n_points=n, not_evaluable=reason, n=n,
                                   min_n=1 if is_global else MIN_POINTS, **beside, selected_reliability=status,
                                   selected_by=('the highest local maximum (peak_mode global)' if is_global else
                                                'the highest local maximum (peak_selection highest)' if selection == 'highest' else
                                                'the highest reliable local maximum' if beside['reliable'] else
                                                'the highest local maximum: none is reliable' if len(maxima) else ''))])
    ps_row, ps_max, ps_curve = second_diagonal(ctx, clr, view, expected, params, bounds, peak_range, factor)
    sample = matrix.facts['sample']
    facts = dict(sample=sample, normalization_bp=anchor, normalization_divisor=divisor)
    dest = replace(ctx, staging=ctx.staging / 'result/contact_decay_balanced' / sample)
    paths = {}
    for name, frame in [('curve', curve), ('derivative', derivative), ('peaks', peaks), ('maxima', maxima),
                        ('ps_curve', ps_curve), ('ps_peaks', ps_row), ('ps_maxima', ps_max)]:
        frame.insert(0, 'sample', sample)
        frame.insert(1, 'condition', matrix.facts['condition'])
        paths[name] = write_table(dest, f'{name}.parquet', frame, facts, tsv=True)
    peak_stats = {'ps_peak' if row.counts == 'balanced' else 'ps_peak_raw': row.not_evaluable or 'measured'
                  for row in ps_row.itertuples(index=False)}
    return outputs(paths, facts={name: facts for name in paths},
                   stats={'n_curve_bins': len(curve), 'n_slope_bins': len(derivative),
                          **({'peak': reason or 'measured'} if len(peaks) else {}), **peak_stats})
