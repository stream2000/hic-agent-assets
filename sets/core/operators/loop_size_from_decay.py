"""Measurement verb: the loop size P(s) shows, the distance where the log-log derivative of P(s) peaks.

Reads each sample's cis expected table (the one its loop strength reads, at the loop resolution; the condition from
the sample's matrix) and computes the
local slope of P(s) as contact_decay does (cooltools logbin_expected + combine_binned_expected on the balanced
curve, chromosomes combined weighted by n_valid). Cohesin-extruded loops raise P(s) at distances up to the loop size
and bend it down beyond, so the derivative has a local maximum near the mean loop size (Gassler 2017, Gibcus 2018).
peak_bp is the distance of the highest local maximum of the derivative inside peak_range, placed between log bins by
a parabola through the top log bin and its two neighbours (in log10 distance); empty when the highest value sits at an end of the range (no peak in
the range). A shape of the balanced curve, so it does not count loops and depends little on depth.

A peak of a noisy derived curve comes with its reliability (derivative_maxima, shared with decay_derivative_peak): peaks.tsv carries
prominence, noise, prominence_over_noise and reliable of the reported maximum, and maxima.tsv lists every strict interior local
maximum with the same four columns. The reported peak does not move."""
from dataclasses import replace

import numpy as np
import pandas as pd

from .contact_decay import slopes
from .derivative_maxima import MIN_POINTS, RELIABILITY_FACTOR, empty_maxima, maxima_table, reliability_of_selected, too_few_points
from ._common import identity, outputs, read_table, with_identity, write_table

RELIABILITY = ['prominence', 'noise', 'prominence_over_noise', 'reliable', 'n', 'min_n']   # reliability, then the min-n columns
COLUMNS = ['sample', 'condition', 'peak_bp', 'peak_slope', 'low_bp', 'high_bp', 'n_points', 'not_evaluable'] + RELIABILITY


def inside_range(local, lo, hi):
    """One sample's combined local slopes inside [lo, hi] (a log bin at the geometric mean of its two distances), by distance."""
    local = local.assign(mid=np.sqrt(local.low_bp * local.high_bp)).sort_values('mid')
    return local.loc[local.mid.ge(lo) & local.mid.le(hi) & local.slope.notna()].reset_index(drop=True)


def vertex(inside, top):
    """The maximum between log bins: a parabola through the bin `top` and its two neighbours in log10 distance
    (the derivative is smooth there; without it every sample's peak sits on a log bin, 26% apart at 10 per decade)."""
    x = np.log10(inside.mid.to_numpy()[top - 1:top + 2])
    y = inside.slope.to_numpy()[top - 1:top + 2]
    a, b, c = np.polyfit(x, y, 2)
    at = -b / (2 * a) if a < 0 else x[1]
    at = min(max(at, x[0]), x[2])
    return float(10 ** at), float(np.polyval([a, b, c], at))


def peak(local, lo, hi):
    """(peak_bp, slope, n_points, why) of one sample's combined local slopes inside [lo, hi]."""
    inside = inside_range(local, lo, hi)
    if too_few_points(len(inside)):
        return np.nan, np.nan, len(inside), too_few_points(len(inside))['not_evaluable']
    top = int(inside.slope.idxmax())
    if top in (0, len(inside) - 1):
        return np.nan, np.nan, len(inside), 'the P(s) derivative has no local maximum inside the range (highest at an end)'
    return (*vertex(inside, top), len(inside), '')


def maxima_of(local, lo, hi, factor):
    """Every strict interior local maximum of the slope in [lo, hi] with prominence, noise and `reliable` (derivative_maxima, the
    one place the rule lives). `selected` marks the maximum `peak` reports: none when the highest value sits at an end."""
    inside = inside_range(local, lo, hi)
    # select='highest' is stated, not left to a default: this reading reports the highest value in a caller-fixed peak_range (the loop-size
    # reading of Gassler 2017), and the reliable flag sits beside it in peaks.tsv. Selecting through the reliability here would move the
    # numbers of loop_length_change's secondary pairs: left open for the 4b lead (REPORT-DECAY.md, class table).
    maxima = maxima_table(inside.mid.to_numpy(), inside.slope.to_numpy(), lambda k: vertex(inside, k), factor, select='highest')
    # source: a maximum at the end of the searched range is not a local maximum (Gassler 2017 reads the peak of the P(s) derivative, PMID 29217590 [passage unverified]); the why is printed [A784]
    if len(inside) >= 3 and int(inside.slope.idxmax()) in (0, len(inside) - 1):
        maxima['selected'] = False
    return maxima


def run(ctx, inputs, params):
    lo, hi = params['peak_range']
    rows, every = [], []
    factor = params.get('reliability_factor', RELIABILITY_FACTOR)
    condition_of = {m.facts['sample']: m.facts['condition'] for m in inputs['matrices']}
    for obj in inputs['expected']:
        table, meta = read_table(obj.path)
        sample = obj.facts['sample']
        condition = condition_of[sample]
        local = slopes(table, meta, sample, condition, [], params['bins_per_decade'], [])
        local = local.loc[local.region.eq('combined') & local.kind.eq('local')]
        bp, slope, n, why = peak(local, lo, hi)
        maxima = maxima_of(local, lo, hi, factor)
        rows.append(dict(sample=sample, condition=condition, peak_bp=bp, peak_slope=slope, low_bp=float(lo),
                         high_bp=float(hi), n_points=n, not_evaluable=why, n=n, min_n=MIN_POINTS, **reliability_of_selected(maxima)))
        every.append(maxima.assign(sample=sample, condition=condition))
    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values('sample', kind='stable').reset_index(drop=True)
    frame = frame.drop(columns=['low_bp', 'high_bp'])
    frame = frame[[c for c in frame if c not in RELIABILITY] + RELIABILITY].assign(search_low_bp=float(lo), search_high_bp=float(hi))
    every = pd.concat(every, ignore_index=True) if every else empty_maxima().assign(sample=None, condition=None)
    every = every[['sample', 'condition'] + [c for c in every if c not in ('sample', 'condition')]]
    every = every.sort_values(['sample', 'observed_bp'], kind='stable').reset_index(drop=True)
    seed = params.get('depth_seed')
    dest = replace(ctx, staging=ctx.staging / 'result/loop_size_from_decay' / (f'depth_seed{seed}' if seed is not None else ''))
    facts = {'quantity': 'distance of the highest local maximum of the P(s) log-log derivative (combined balanced curve)'}
    path = write_table(dest, 'peaks.parquet', with_identity(frame, identity({'depth_seed': seed})), facts, tsv=True)
    every_facts = {'quantity': 'every strict interior local maximum of the P(s) log-log derivative with its prominence, the noise of the slope '
                               'and whether the prominence is at least reliability_factor times that noise (reliable)'}
    every_path = write_table(dest, 'maxima.parquet', with_identity(every, identity({'depth_seed': seed})), every_facts, tsv=True)
    return outputs({'peaks': path, 'maxima': every_path}, facts={'peaks': facts, 'maxima': every_facts},
                   stats={'n_samples': len(frame), 'n_missing': int(frame.peak_bp.isna().sum())})
