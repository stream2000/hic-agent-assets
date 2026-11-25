"""Where a chromosome's cis contact curve stops falling (its plateau), where it reaches the trans level, and how far above the trans level it is
at the longest measurable distance (Lieberman-Aiden et al. 2009 Fig. 2A). A table step over the probabilities table of
cis_trans_probability.

Fig. 2A legend: "Probability of contact decreases as a function of genomic distance on chromosome 1, eventually reaching a plateau
at ~90M". Text: "Even at distances greater than 200 Mb, I_n(s) is always much greater than the average contact probability
between different chromosomes". The two statements are about two different things, so they are two readings:

- plateau.tsv, the plateau: the curve STOPS FALLING ("decreases ... eventually reaching a plateau"). The local slope of log10
  probability against log10 distance is a least-squares fit over the bands within a factor `slope_window_factor` of each band's
  distance. The plateau is the first band from which the slope is never again below -`max_decay_slope` (a decay faster than that
  is still falling) up to the longest measurable band (the last band with `min_band_contacts` contacts; the thinner bands past it
  say nothing), over a span of at least `min_level_span` in distance. A rise after the plateau (the ends of a chromosome can
  rise) does not move it; the largest slope after it is in `max_slope_after`, so a rising tail is not hidden.
- cis_vs_trans.tsv, cis reaches trans: the first band whose cis probability is at most the chromosome's pooled trans probability,
  and the cis / trans ratio at the longest band that holds at least `min_band_contacts` contacts. A chromosome whose cis curve
  stays above the trans level has no crossing (`reason` says so); that is the paper's territory finding, not a failure. The ratio has
  its own `ratio_reason`, empty when the ratio has a value.

Neither reading is tuned to a distance the paper names."""
import numpy as np
import pandas as pd

from ._common import outputs, read_table, write_table

FOLDER = 'result/cis_trans_probability'
PLATEAU_COLUMNS = ['sample', 'condition', 'chrom', 'plateau_reached', 'plateau_distance_bp', 'plateau_slope', 'max_slope_after',
                   'level_span_factor', 'cis_contacts_at_plateau', 'last_distance_bp', 'last_slope', 'slope_window_factor',
                   'max_decay_slope', 'min_level_span', 'min_band_contacts', 'n_bands', 'n', 'not_evaluable']
CROSSING_COLUMNS = ['sample', 'condition', 'chrom', 'trans_aggregate', 'cis_reaches_trans', 'cis_reaches_trans_distance_bp',
                    'cis_contacts_at_crossing', 'last_distance_bp', 'last_cis_contacts', 'last_cis_over_trans',
                    'bands_at_or_below_trans', 'n_bands', 'min_band_contacts', 'n', 'reason', 'ratio_reason']
MIN_WINDOW_BANDS = 4  # a slope needs this many bands with a positive probability in its window


def local_slopes(mid, prob, factor):
    """Slope of log10 probability on log10 distance at every band: least squares over the bands whose distance is within `factor`
    of its own and whose probability is above 0 (a zero has no logarithm). NaN where the window holds too few bands."""
    mid = np.asarray(mid, float)
    prob = np.asarray(prob, float)
    x, ok = np.log10(mid), prob > 0
    y = np.where(ok, np.log10(np.where(ok, prob, 1.0)), np.nan)
    half = np.log10(factor)
    slopes = np.full(len(mid), np.nan)
    for i in range(len(mid)):
        use = ok & (np.abs(x - x[i]) <= half + 1e-12)
        if use.sum() >= MIN_WINDOW_BANDS:
            xs, ys = x[use], y[use]
            xs = xs - xs.mean()
            slopes[i] = float((xs * (ys - ys.mean())).sum() / (xs ** 2).sum())
    return slopes


def plateau(part, factor, decay, span, minimum):
    """One row: the first band from which the smoothed log-log slope is never again below -decay, up to the longest band with
    `minimum` contacts."""
    part = part.sort_values('distance_mid_bp').reset_index(drop=True)
    row = dict(plateau_reached=False, plateau_distance_bp=np.nan, plateau_slope=np.nan, max_slope_after=np.nan,
               level_span_factor=np.nan, cis_contacts_at_plateau=np.nan, last_distance_bp=np.nan, last_slope=np.nan,
               slope_window_factor=factor, max_decay_slope=decay, min_level_span=span, min_band_contacts=minimum,
               n_bands=len(part), n=len(part), not_evaluable='')
    measurable = np.flatnonzero(part['cis_contacts'].to_numpy() >= minimum)
    if not len(measurable):
        row['not_evaluable'] = f'no distance band holds {minimum} contacts'
        return row
    part = part.iloc[:measurable[-1] + 1]
    mid, prob = part['distance_mid_bp'].to_numpy(float), part['cis_probability'].to_numpy(float)
    slopes = local_slopes(mid, prob, factor)
    row.update(last_distance_bp=float(mid[-1]), last_slope=float(slopes[-1]))
    level = np.isfinite(slopes) & (slopes >= -decay)
    first = len(level)
    while first > 0 and level[first - 1]:
        first -= 1
    if first == len(level):
        last = row['last_slope']
        row['not_evaluable'] = (f"the cis curve is still falling at the longest measurable band ({mid[-1] / 1e6:g} Mb): "
                                + (f"its log-log slope is {last:.2f}, below -{decay:g}" if np.isfinite(last) else
                                   f"its slope is not defined (fewer than {MIN_WINDOW_BANDS} bands with contacts in its window)")
                                + f"; no plateau within the chromosome ({len(part)} bands up to it)")
        return row
    achieved = mid[-1] / mid[first]
    row['level_span_factor'] = float(achieved)
    if achieved < span:
        row['not_evaluable'] = (f"the slope is no steeper than -{decay:g} only from {mid[first] / 1e6:g} Mb to the longest measurable "
                                f"band ({mid[-1] / 1e6:g} Mb), a span of {achieved:.2f}x, less than the {span:g}x a plateau needs")
        return row
    row.update(plateau_reached=True, plateau_distance_bp=float(mid[first]), plateau_slope=float(np.median(slopes[first:])),
               max_slope_after=float(np.max(slopes[first:])), cis_contacts_at_plateau=int(part['cis_contacts'].iloc[first]))
    return row


def crossing(part, minimum):
    """One row: where cis first reaches the trans level, and cis / trans at the longest band with `minimum` contacts."""
    part = part.sort_values('distance_mid_bp').reset_index(drop=True)
    aggregate = float(part['trans_aggregate'].iloc[0])
    row = dict(trans_aggregate=aggregate, cis_reaches_trans=False, cis_reaches_trans_distance_bp=np.nan,
               cis_contacts_at_crossing=np.nan, last_distance_bp=np.nan, last_cis_contacts=np.nan, last_cis_over_trans=np.nan,
               bands_at_or_below_trans=0, n_bands=len(part), min_band_contacts=minimum, n=len(part), reason='', ratio_reason='')
    measurable = part.loc[part['cis_contacts'] >= minimum]
    reasons = []
    if len(measurable) and aggregate > 0:
        last = measurable.iloc[-1]
        row.update(last_distance_bp=float(last['distance_mid_bp']), last_cis_contacts=int(last['cis_contacts']),
                   last_cis_over_trans=float(last['cis_probability']) / aggregate,
                   bands_at_or_below_trans=int((measurable['cis_probability'] <= aggregate).sum()))
    else:
        row['ratio_reason'] = f"no distance band holds {minimum} contacts" if not len(measurable) else 'the trans probability is 0'
    below = part.loc[part['cis_probability'] <= aggregate] if aggregate > 0 else part.iloc[0:0]
    if len(below):
        first = below.iloc[0]
        row.update(cis_reaches_trans=True, cis_reaches_trans_distance_bp=float(first['distance_mid_bp']),
                   cis_contacts_at_crossing=int(first['cis_contacts']))
    elif aggregate > 0:
        reasons.append(f"the cis probability stays above the trans probability over all {len(part)} distance bands "
                       f"(up to {part['distance_mid_bp'].iloc[-1] / 1e6:g} Mb): it never reaches the trans level")
    row['reason'] = '; '.join(reasons)
    return row


def run(ctx, inputs, params):
    frames = [read_table(obj.path)[0] for obj in inputs['probabilities']]
    curve = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    levelling, crossings = [], []
    for (sample, condition, chrom), part in curve.groupby(['sample', 'condition', 'chrom'], sort=False, dropna=False):
        key = dict(sample=sample, condition=condition, chrom=chrom)
        levelling.append({**key, **plateau(part, params['slope_window_factor'], params['max_decay_slope'], params['min_level_span'],
                                    params['min_band_contacts'])})
        crossings.append({**key, **crossing(part, params['min_band_contacts'])})
    (ctx.staging / FOLDER).mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(levelling).reindex(columns=PLATEAU_COLUMNS)
    vs = pd.DataFrame(crossings).reindex(columns=CROSSING_COLUMNS)
    paths = {'plateau': write_table(ctx, f'{FOLDER}/plateau.parquet', table, tsv=True),
             'cis_vs_trans': write_table(ctx, f'{FOLDER}/cis_vs_trans.parquet', vs, tsv=True)}
    return outputs(paths, stats={'chromosomes': len(levelling), 'plateau_reached': int(table['plateau_reached'].sum()),
                                 'cis_reaches_trans': int(vs['cis_reaches_trans'].sum())})
