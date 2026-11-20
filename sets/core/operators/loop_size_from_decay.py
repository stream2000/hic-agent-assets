"""Measurement verb: the loop size P(s) shows, the distance where the log-log derivative of P(s) peaks.

Reads each sample's cis expected table (the one its loop strength reads, at the loop resolution; the condition from
the sample's matrix) and computes the
local slope of P(s) as contact_decay does (cooltools logbin_expected + combine_binned_expected on the balanced
curve, chromosomes combined weighted by n_valid). Cohesin-extruded loops raise P(s) at distances up to the loop size
and bend it down beyond, so the derivative has a local maximum near the mean loop size (Gassler 2017, Gibcus 2018).
peak_bp is the distance of the highest local maximum of the derivative inside peak_range, placed between log bins by
a parabola through the top log bin and its two neighbours (in log10 distance); empty when the highest value sits at an end of the range (no peak in
the range). A shape of the balanced curve, so it does not count loops and depends little on depth."""
from dataclasses import replace

import numpy as np
import pandas as pd

from .contact_decay import slopes
from ._common import identity, outputs, read_table, with_identity, write_table

COLUMNS = ['sample', 'condition', 'peak_bp', 'peak_slope', 'low_bp', 'high_bp', 'n_points', 'not_evaluable']


def peak(local, lo, hi):
    """(peak_bp, slope, n_points, why) of one sample's combined local slopes inside [lo, hi]."""
    local = local.assign(mid=np.sqrt(local.low_bp * local.high_bp)).sort_values('mid')
    inside = local.loc[local.mid.ge(lo) & local.mid.le(hi) & local.slope.notna()].reset_index(drop=True)
    if len(inside) < 3:
        return np.nan, np.nan, len(inside), f'fewer than 3 log bins of P(s) in {lo:g}-{hi:g} bp'
    top = int(inside.slope.idxmax())
    if top in (0, len(inside) - 1):
        return np.nan, np.nan, len(inside), 'the P(s) derivative has no local maximum inside the range (highest at an end)'
    # the maximum between log bins: a parabola through the top bin and its two neighbours in log10 distance
    # (the derivative is smooth there; without it every sample's peak sits on a log bin, 26% apart at 10 per decade)
    x = np.log10(inside.mid.to_numpy()[top - 1:top + 2])
    y = inside.slope.to_numpy()[top - 1:top + 2]
    a, b, c = np.polyfit(x, y, 2)
    vertex = -b / (2 * a) if a < 0 else x[1]
    vertex = min(max(vertex, x[0]), x[2])
    return float(10 ** vertex), float(np.polyval([a, b, c], vertex)), len(inside), ''


def run(ctx, inputs, params):
    lo, hi = params['peak_range']
    rows = []
    condition_of = {m.facts['sample']: m.facts['condition'] for m in inputs['matrices']}
    for obj in inputs['expected']:
        table, meta = read_table(obj.path)
        sample = obj.facts['sample']
        condition = condition_of[sample]
        local = slopes(table, meta, sample, condition, [], params['bins_per_decade'], [])
        local = local.loc[local.region.eq('combined') & local.kind.eq('local')]
        bp, slope, n, why = peak(local, lo, hi)
        rows.append(dict(sample=sample, condition=condition, peak_bp=bp, peak_slope=slope, low_bp=float(lo),
                         high_bp=float(hi), n_points=n, not_evaluable=why))
    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values('sample', kind='stable').reset_index(drop=True)
    frame = frame.drop(columns=['low_bp', 'high_bp']).assign(search_low_bp=float(lo), search_high_bp=float(hi))
    seed = params.get('depth_seed')
    dest = replace(ctx, staging=ctx.staging / 'result/loop_size_from_decay' / (f'depth_seed{seed}' if seed is not None else ''))
    facts = {'quantity': 'distance of the highest local maximum of the P(s) log-log derivative (combined balanced curve)'}
    path = write_table(dest, 'peaks.parquet', with_identity(frame, identity({'depth_seed': seed})), facts, tsv=True)
    return outputs({'peaks': path}, facts={'peaks': facts},
                   stats={'n_samples': len(frame), 'n_missing': int(frame.peak_bp.isna().sum())})
