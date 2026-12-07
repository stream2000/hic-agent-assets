"""decay_curve: one map's contact probability versus distance P(s), its log-log derivative and the local maxima of the
derivative (cooltools expected_cis + logbin_expected + combine_binned_expected).

Inputs: map (cooler URI). Params: see measures/decay_curve.yaml.

The curve and its derivative use balanced contacts when weights are available.
Geometric-bin P(s) maxima use raw counts over possible pairs by default, with the balanced
maximum in the values table. Each local maximum carries its prominence and local scatter.
The summary reads P(s) maxima away from pooling steps and before the tail start unless
peak_range explicitly sets the search range.

cumulative (off by default): cumulative.tsv, the share of the raw cis contacts at a bin separation of at most s, from the
stored counts of every diagonal (cooltools expected_cis clr_weight_name=None, ignore_diags 0, count.sum pooled over
chromosomes and cumulated; numpy cumsum). The whole curve, not cut to distance_range.

Outputs: curve.tsv, derivative.tsv, maxima.tsv, ps_curve.tsv, ps_maxima.tsv, summary.tsv
(cumulative.tsv with cumulative)."""
import cooler
import cooltools
import numpy as np
import pandas as pd

import _decay as D
from _hic import Timer, read_job, select_chroms, weight_facts, write_result

# Upper end of decay_slope's loop-scale range.
BELOW_BP = 1e6

def pair(value, name):
    if value is None:
        return None
    if len(value) != 2 or not 0 < float(value[0]) < float(value[1]):
        raise ValueError(f'{name} takes two increasing positive distances in bp, got {value!r}')
    return float(value[0]), float(value[1])


def second_diagonal(clr, view, expected, p, ignore, bounds, peak_range, nproc, cap):
    all_maxima, curves, support = [], [], {}
    for counts in p['ps_counts']:
        if counts not in ('balanced', 'raw'):
            raise ValueError(f"ps_counts lists 'balanced' and/or 'raw', got {counts!r}")
        table = expected if counts == 'balanced' else cooltools.expected_cis(
            clr, view_df=view, clr_weight_name=None, ignore_diags=ignore, nproc=nproc)
        curve = D.binned_ps(table, clr.binsize, ignore, float(p['ps_bin_ratio']), counts, float(p['ps_min_nvalid']))
        if bounds is not None:
            curve = curve.loc[curve.distance_bp.between(*bounds)].reset_index(drop=True)
        lo, hi = peak_range if peak_range is not None else (-np.inf, np.inf)
        maxima, _ = D.ps_maxima(curve, lo, hi, int(p['ps_noise_window']))
        support[counts] = int((curve.distance_bp.between(lo, cap if peak_range is None else hi)
                               & curve.ps.gt(0) & np.isfinite(curve.ps)).sum())
        all_maxima.append(maxima.assign(counts=counts, past_tail_start=maxima.peak_bp.gt(cap)))
        curves.append(curve.assign(counts=counts))
    return pd.concat(all_maxima, ignore_index=True), pd.concat(curves, ignore_index=True), support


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


def ps_max_summary(ps_max, counts, step, cap, n_bins, capped=True):
    """The most prominent readable maximum in one count space and the reason for any empty value."""
    prefix = f'ps_max_{counts}'
    candidates = ps_max.loc[ps_max.counts.eq(counts)]
    on_step = candidates.step_share.ge(step)
    past = candidates.past_tail_start & capped
    readable = candidates.loc[~(on_step | past)]
    out = top_maximum(readable, prefix, 'peak_bp')
    why = ''
    if np.isfinite(out[f'{prefix}_bp']):
        pass
    elif n_bins is None:
        why = f'{counts} P(s) was not computed'
    elif n_bins < D.MIN_POINTS:
        why = f'insufficient support: {n_bins} positive log bins in the readable range ({D.MIN_POINTS} needed)'
    elif len(readable):
        why = 'local maxima have zero estimated scatter; prominence / noise is undefined (see ps_maxima.tsv)'
    elif candidates.empty:
        why = 'no strict interior local maximum of P(s) in the search range'
    else:
        reasons = []
        if past.any():
            reasons.append(f'{past.sum()} past the tail start {cap:.0f} bp')
        if on_step.any():
            reasons.append(f'{on_step.sum()} near pooling steps (the source of the rise is unresolved)')
        why = 'no readable maximum: ' + ', '.join(reasons)
    out[f'{prefix}_why_empty'] = why
    return out


def below_maximum(maxima, supported):
    """deriv_max_below_1mb_*: the slope maximum below BELOW_BP with the largest prominence over its noise (at fine bins
    the most prominent maximum overall can be a bump at several Mb, and the loop-scale shoulder is then in maxima.tsv
    only), and deriv_below_1mb_why_empty, why there is none."""
    below = maxima.loc[pd.to_numeric(maxima.peak_bp, errors='coerce').lt(BELOW_BP)] if len(maxima) else maxima
    out = top_maximum(below, 'deriv_max_below_1mb', 'peak_bp')
    why = ''
    if not np.isfinite(out['deriv_max_below_1mb_bp']):
        if len(below):
            why = (f'{len(below)} candidate slope maxima below {BELOW_BP:.0f} bp have zero estimated local scatter. '
                   'Prominence divided by scatter is undefined (see maxima.tsv).')
        elif len(supported):
            why = (f'no local maximum of the slope below {BELOW_BP:.0f} bp: the slope starts at '
                   f'{supported.distance_bp.min():.0f} bp and has {len(maxima)} local maxima in the search range, all past it')
        else:
            why = 'no slope in the search range'
    out['deriv_below_1mb_why_empty'] = why
    return out


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    nproc = int(job.get('nproc', 1))
    clr = D.open_map(job['inputs']['map'], p['resolution'], cooler)
    chroms = D.pick_chroms(clr, p['chroms'], select_chroms)
    view = D.chrom_view(clr, chroms)
    density = int(p['bins_per_decade'])
    sigma, anchor = float(p['derivative_smoothing_sigma']), p['normalize_at_bp']
    bounds, peak_range = pair(p['distance_range'], 'distance_range'), pair(p['peak_range'], 'peak_range')
    if density < 1 or not np.isfinite(sigma) or sigma < 0:
        raise ValueError('bins_per_decade must be positive and derivative_smoothing_sigma nonnegative')
    if anchor is not None and float(anchor) <= 0:
        raise ValueError('normalize_at_bp must be positive')
    weight, notes = p['weight'], []
    if weight not in clr.bins().columns:
        notes.append(f'No {weight!r} column in the map: the curve is P(s) of the stored pixel values over possible pairs '
                     '(cooltools expected_cis clr_weight_name=None), not balanced contacts; balanced_ps holds that curve.')
        weight = None
    ps_counts = p['ps_counts'] or ['balanced']
    if weight is None and 'balanced' in ps_counts:
        ps_counts = [c for c in ps_counts if c != 'balanced'] or ['raw']
        notes.append('The balanced P(s) reading needs balancing weights. The raw P(s) reading uses stored counts.')
    p = dict(p, ps_counts=ps_counts)
    ignore = D.weight_ignore_diags(clr, weight) if p['ignore_diags'] is None and weight else p['ignore_diags']
    ignore = 2 if ignore is None else int(ignore)
    if ignore < 0:
        raise ValueError('ignore_diags must be nonnegative')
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
    maxima = D.local_maxima(supported, lo, hi, int(p['ps_noise_window']))
    cap = D.tail_start(clr.chromsizes[chroms])
    ps_max, ps_curve, support = second_diagonal(clr, view, expected, p, ignore, bounds, peak_range, nproc, cap)
    summary = dict(n_curve_bins=len(curve), n_maxima=len(maxima))
    summary.update(top_maximum(maxima, 'deriv_max', 'peak_bp'))
    summary.update(below_maximum(maxima, supported))
    for counts in ('balanced', 'raw'):
        summary.update(ps_max_summary(ps_max, counts, float(p['ps_step_share']), cap, support.get(counts),
                                      peak_range is None))
    counts = 'raw' if 'raw' in support else 'balanced'
    prefix = f'ps_max_{counts}'
    bp = summary[f'{prefix}_bp']
    at_maximum = ps_max.loc[ps_max.counts.eq(counts) & ps_max.peak_bp.eq(bp)]
    cis_over_trans = np.nan
    trans_reason = ''
    noise = np.nan
    if not at_maximum.empty:
        row = at_maximum.loc[at_maximum.prominence_over_noise.idxmax()]
        trans, trans_reason = D.trans_mean(clr, view, weight if counts == 'balanced' else None, nproc)
        cis_over_trans = row.peak_ps / trans
        noise = row.noise
    summary.update(ps_max_bp=bp, ps_max_counts=counts, ps_max_cis_over_trans=cis_over_trans, ps_max_noise=noise,
                   ps_max_prominence_over_noise=summary[f'{prefix}_prominence_over_noise'],
                   ps_max_why_empty=summary[f'{prefix}_why_empty'])
    tables = {}
    frames = [('curve', curve), ('derivative', derivative), ('maxima', maxima), ('ps_curve', ps_curve),
              ('ps_maxima', ps_max), ('summary', pd.DataFrame([summary]))]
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
    if trans_reason:
        facts['on_these_data'] = f'{trans_reason} The balanced peak cis/trans ratio is empty.'
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
