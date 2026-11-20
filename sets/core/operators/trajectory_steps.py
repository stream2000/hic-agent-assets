"""Measurement verb: the step-by-step course of a quantity over ordered conditions, each step judged against replicate
variation.

pairs: sample pair tables (sample_pair_difference: sample_a, condition_a, sample_b, condition_b, value_a, value_b,
difference). For each adjacent pair of conditions in `order` (previous -> next) the step is pair_contrast's rule
with the previous condition as reference (pair_contrast.judge: distance, both within sets, the seed rule): beyond
replicate variation -> up or down by the sign of the change of the replicate means, within -> flat, else
not_evaluable / uncertain. Overall per analysis: every non-flat step the same sign -> increasing / decreasing
(monotonic), all flat -> flat, mixed -> not_monotonic, any step not judged -> not_evaluable.

Beside every step (the table's own scale, named in difference_unit): the step difference, the mean of the pair
table's `difference` over the sample pairs across the two conditions, and the same number for the replicate pairs of
the ruler condition (param ruler_condition, the control by default in the generated templates): ruler_min and
ruler_max, n_ruler_pairs, so that "how far did this step move" and "how far do two replicates of the control differ"
are one scale, read off one table. `change` is the plain difference of the two condition means (the quantity's own
unit, linear) and change_log2 their log2 ratio (both means positive); neither is on the scale of the ruler unless
the pair table's rule is abs_difference (change) or abs_log2_ratio (change_log2) and the step is one sample pair.
step_vs_ruler is a reading, not a verdict: the single-sample steps that get no verdict (no_replicates) still show it,
with the control's replicates as the only ruler there is (their own replicate variation is not seen).

Each step carries pair_contrast's noise and strength (clear / marginal / not_clear). The summary adds the course's
shape, one of three classes plus two for no reading: `monotonic` (every step moves, all one way), `plateau` (the
moving steps all one way, at least one step flat: the change levels off, or starts late), `non_monotonic` (steps
move both ways), `no_change` (every step flat), `not_evaluable` (a step not judged or seeds disagree); and its
strength: `marginal` when a step that decides the shape is marginal (a marginal move could be flat, a marginal flat
step could be a move, so the class could change), `not_clear` for not_evaluable, `weak` when a step is weak (a condition with a single sample),
else `clear` (for no_change: clearly no step beyond replicate variation)."""
from itertools import product

import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from .pair_contrast import BEYOND_RULER, WITHIN_RULER, DIFFERENCE_UNITS, GROUPS, RULER_COLUMNS, beside_ruler, judge
from .replicate_noise import NO_REPLICATES

STEP_COLUMNS = ['step', 'from_condition', 'to_condition', 'mean_from', 'mean_to', 'change', 'change_log2', 'verdict',
                'margin', 'noise', 'strength', 'call'] + RULER_COLUMNS
SUMMARY_COLUMNS = ['order', 'n_steps', 'calls', 'course', 'shape', 'strength']
# the time points against the reference (endpoints()): one row per time point, and one row per analysis
ENDPOINT_COLUMNS = ['time_point', 'n_samples', 'reference_condition', 'scale', 'scale_unit', 'mean_value', 'reference_mean',
                    'effect', 'effect_pairs', 'ruler_min', 'ruler_max', 'n_ruler_pairs', 'effect_vs_ruler',
                    'fraction_of_endpoint', 'fraction_min', 'fraction_max', 'fraction_status', 'evidence']
ENDPOINT_SUMMARY_COLUMNS = ['reference_condition', 'endpoint', 'n_points', 'scale', 'scale_unit', 'onset', 'onset_threshold',
                            'onset_evidence', 'endpoint_effect', 'endpoint_vs_ruler', 'fractions', 'fraction_status',
                            'last_step', 'last_step_difference', 'ruler_max', 'last_step_vs_ruler', 'onset_agreement',
                            'fraction_agreement', 'last_step_agreement', 'evidence']
SAMPLE_COLUMNS = ['sample', 'condition', 'position', 'value', 'quantity', 'value_unit', 'sample_set']
LINEAR, LOG2 = 'linear', 'log2'
LOG2_UNIT = 'absolute log2 ratio (|log2(b/a)|, unitless)'
SAME, DEPENDS, ONE_SCALE, NOT_JUDGED = 'same', 'depends_on_scale', 'one_scale_only', 'not_judged'
RELIABLE, UNRELIABLE, NO_RULER = 'ok', 'unreliable', 'no_ruler'


def shape_of(calls, strengths):
    """(shape, strength) of a course from its step calls and the steps' strengths (module docstring)."""
    moving = {c for c in calls if c in ('up', 'down')}
    if not calls or any(c not in ('up', 'down', 'flat') for c in calls):
        return 'not_evaluable', 'not_clear'
    if not moving:
        shape = 'no_change'
    elif len(moving) == 2:
        shape = 'non_monotonic'
    else:
        shape = 'monotonic' if all(c in moving for c in calls) else 'plateau'
    # a step on a single-sample condition is weak at most (pair_contrast): so is the course it decides
    return shape, 'marginal' if 'marginal' in strengths else 'weak' if 'weak' in strengths else 'clear'


def sample_values(table, condition):
    """{sample: value} of one condition's samples, from the pair table's value_a / value_b."""
    a = table.loc[table.condition_a.eq(condition)].drop_duplicates('sample_a')
    b = table.loc[table.condition_b.eq(condition)].drop_duplicates('sample_b')
    values = pd.concat([pd.Series(a.value_a.to_numpy(), index=a.sample_a.to_numpy()),
                        pd.Series(b.value_b.to_numpy(), index=b.sample_b.to_numpy())]).astype(float)
    return values[~values.index.duplicated()]


def means(table, condition):
    return float(sample_values(table, condition).mean())


def log2_change(m_from, m_to):
    """log2(mean_to / mean_from) when both means are positive, else empty."""
    return float(np.log2(m_to / m_from)) if m_from > 0 and m_to > 0 else np.nan


def linear_unit(unit):
    return f"absolute difference (|b - a|, {unit or 'the quantity unit'})"


def pair_values(part, scale):
    """The number each sample pair of the table has on one scale, from the samples' own values (value_a, value_b):
    linear = |b - a| in the quantity's unit; log2 = |log2(b / a)|, which a pair with a value that is not positive has
    no number on (it is left out). The ruler and the step are both read on the same column, so the change and the
    ruler it is set against are on one scale whichever scale the pair table itself was made on."""
    va, vb = (pd.to_numeric(part[c], errors='coerce') for c in ('value_a', 'value_b'))
    if scale == LINEAR:
        return (vb - va).abs()
    ok = (va > 0) & (vb > 0)
    return pd.Series(np.where(ok, np.abs(np.log2(vb.where(ok, 1.0) / va.where(ok, 1.0))), np.nan), index=part.index)


def beside_scale(part, first, second, ruler, scale):
    """beside_ruler on one scale: the mean pair value across `first` and `second`, the smallest and largest pair value
    inside the ruler condition, and whether the step is larger than every ruler pair (a reading, not a verdict)."""
    values = pair_values(part, scale)
    a, b = part['condition_a'], part['condition_b']
    across = values[((a == first) & (b == second)) | ((a == second) & (b == first))].dropna()
    own = (values[(a == ruler) & (b == ruler)] if ruler else values[:0]).dropna()
    step = float(across.mean()) if len(across) else np.nan
    return dict(step=step, ruler_min=float(own.min()) if len(own) else np.nan, ruler_max=float(own.max()) if len(own) else np.nan,
                n_ruler_pairs=len(own),
                vs_ruler='' if not (len(across) and len(own)) else BEYOND_RULER if step > own.max() else WITHIN_RULER)


def effect_of(scale, ref, value):
    """Signed effect of a value against the reference value on one scale (linear: value - ref; log2: log2(value / ref))."""
    if scale == LINEAR:
        return value - ref
    return float(np.log2(value / ref)) if value > 0 and ref > 0 else np.nan


def endpoints(part, order, reference, unit):
    """(rows per time point and scale, summary rows per scale) of one analysis: each time point of the order after the
    reference, set against the reference and the reference's own replicate fluctuation, on two scales, because a
    conclusion about a count or a ratio near zero can flip with the scale (the linear difference of a small step may
    sit inside the control's pair differences while its log2 ratio is far outside, and the other way round):
    - linear: the difference in the quantity's own unit; log2: the log2 ratio. Each row names its scale and unit, and
      the change and the ruler are on that one scale. log2 is given only when every mean and some pairs are positive.
    - effect: the time point's mean against the reference mean on the scale (signed: linear mean - reference mean,
      log2 log2(mean / reference mean)); effect_pairs: the mean pair value between the reference's samples and the
      time point's on the same scale (absolute, the number set against the ruler); ruler_min / ruler_max: the smallest
      and largest pair value inside the reference condition (its replicate fluctuation); effect_vs_ruler:
      beyond_ruler_pairs when effect_pairs is larger than every reference pair, else within_ruler_pairs (empty without
      a ruler pair). A reading, not a verdict.
    - onset: the first time point of the order whose effect is beyond the reference's fluctuation.
    - fraction_of_endpoint: the ratio of effects, (effect of the time point) / (effect of the endpoint), on the scale
      (linear: (t - reference) / (endpoint - reference), the loop_recovery fraction's form (recovery_range); log2: the
      log2 ratios' quotient, never a ratio of raw values), with its min / max over every combination of one reference
      sample, one sample of the time point and one of the endpoint. fraction_status: ok; unreliable when the endpoint's
      own effect is within the reference's fluctuation (a ratio with a denominator that small is noise: the number is
      given, not to be read); no_ruler without a reference replicate pair.
    - last step: the last two time points' difference on the scale against the same ruler.
    - onset_agreement / fraction_agreement / last_step_agreement: same when the two scales conclude alike,
      depends_on_scale when they do not (the card then gives both numbers and does not choose), one_scale_only when
      only the linear scale exists. The onset and the last step conclude differently when one is beyond the control
      pairs and the other within them; the fraction when its reliability differs or, at some time point, the ranges of
      the two scales over the sample combinations do not overlap.
    A time point with a single sample is weak evidence (evidence says so): its own replicate variation is not seen."""
    points = [c for c in order if c != reference]
    values = {c: sample_values(part, c) for c in [reference, *points]}
    if not points or values[reference].empty or any(values[c].empty for c in points):
        return [], []
    end, base = points[-1], values[reference]
    previous = points[-2] if len(points) > 1 else reference
    means_ = {c: float(values[c].mean()) for c in [reference, *points]}
    scales = [(LINEAR, linear_unit(unit))]
    if all(m > 0 for m in means_.values()) and np.isfinite(pair_values(part, LOG2)).any():
        scales.append((LOG2, LOG2_UNIT))
    rows, finals = [], []
    for scale, scale_unit in scales:
        mine = []
        for c in points:
            beside = beside_scale(part, reference, c, reference, scale)
            mine.append(dict(time_point=c, n_samples=len(values[c]), reference_condition=reference, scale=scale,
                             scale_unit=scale_unit, mean_value=means_[c], reference_mean=means_[reference],
                             effect=effect_of(scale, means_[reference], means_[c]), effect_pairs=beside['step'],
                             ruler_min=beside['ruler_min'], ruler_max=beside['ruler_max'],
                             n_ruler_pairs=beside['n_ruler_pairs'], effect_vs_ruler=beside['vs_ruler']))
        last = mine[-1]
        status = (NO_RULER if not last['effect_vs_ruler'] else RELIABLE if last['effect_vs_ruler'] == BEYOND_RULER
                  else UNRELIABLE)
        if last['effect'] == 0:
            status = UNRELIABLE
        for row in mine:
            with np.errstate(divide='ignore', invalid='ignore'):
                point = row['effect'] / last['effect'] if last['effect'] else np.nan
                # a sample combination whose endpoint effect is exactly 0 has no fraction (python floats raise on / 0,
                # np.errstate does not cover them: a boundary count equal to the control's)
                combos = np.array([np.float64(effect_of(scale, r, t)) / np.float64(effect_of(scale, r, e))
                                   for r, t, e in product(base, values[row['time_point']], values[end])], float)
            combos = combos[np.isfinite(combos)]
            single = len(values[row['time_point']]) == 1
            row.update(fraction_of_endpoint=float(point), fraction_min=float(combos.min()) if len(combos) else np.nan,
                       fraction_max=float(combos.max()) if len(combos) else np.nan, fraction_status=status,
                       evidence=('weak: a single sample at this time point (its own replicate variation is not seen)'
                                 if single else ''))
        first = next((r for r in mine if r['effect_vs_ruler'] == BEYOND_RULER), None)
        last_step = beside_scale(part, previous, end, reference, scale)
        single = [c for c in (previous, end) if len(values[c]) == 1]
        finals.append(dict(
            reference_condition=reference, endpoint=end, n_points=len(points), scale=scale, scale_unit=scale_unit,
            onset=(NO_RULER if not last['n_ruler_pairs'] else first['time_point'] if first else 'none'),
            onset_threshold=last['ruler_max'],
            onset_evidence=('weak: a single sample at the onset time point' if first and first['n_samples'] == 1 else
                            'weak: every time point before and at it is a single sample' if not first and
                            all(r['n_samples'] == 1 for r in mine) else ''),
            endpoint_effect=last['effect'], endpoint_vs_ruler=last['effect_vs_ruler'],
            fractions=' > '.join(f"{r['time_point']} {r['fraction_of_endpoint']:.2f}" for r in mine),
            fraction_status=status, last_step=f'{previous} -> {end}', last_step_difference=last_step['step'],
            ruler_max=last_step['ruler_max'], last_step_vs_ruler=last_step['vs_ruler'],
            evidence=(f"weak: single sample at {', '.join(single)} (the last step's own replicate variation is not seen)"
                      if single else '')))
        rows += mine
    # do the two scales conclude alike? (only said where there are two)
    pair = {f['scale']: f for f in finals}
    for f in finals:
        other = pair.get(LOG2 if f['scale'] == LINEAR else LINEAR)
        for key, field in (('onset_agreement', 'onset'), ('fraction_agreement', 'fraction_status'),
                           ('last_step_agreement', 'last_step_vs_ruler')):
            f[key] = (ONE_SCALE if other is None else NOT_JUDGED if NO_RULER in (f[field], other[field]) or not f[field]
                      or not other[field] else SAME if f[field] == other[field] else DEPENDS)
        # the fraction also depends on the scale when, at some time point, the ranges over the sample combinations
        # (fraction_min..fraction_max) of the two scales do not overlap: the fraction of the endpoint's effect reached
        # is then a different number on each, not a difference the choice of samples could make
        if other is not None and f['fraction_agreement'] == SAME:
            a = {r['time_point']: r for r in rows if r['scale'] == LINEAR}
            b = {r['time_point']: r for r in rows if r['scale'] == LOG2}
            if any(a[t]['fraction_max'] < b[t]['fraction_min'] or b[t]['fraction_max'] < a[t]['fraction_min'] for t in a if t != end):
                f['fraction_agreement'] = DEPENDS
    return rows, finals


def sample_rows(part, order, reference, quantity, unit):
    """One row per sample of the reference and the order's conditions: its own value of the quantity, with what the
    quantity is, its unit and the set of samples the course reads (the same set on every row)."""
    conditions = [reference, *[c for c in order if c != reference]]
    out = []
    for position, c in enumerate(conditions):
        for sample, value in sample_values(part, c).items():
            out.append(dict(sample=sample, condition=c, position=position, value=float(value), quantity=quantity,
                            value_unit=unit))
    names = ', '.join(r['sample'] for r in out)
    for r in out:
        r['sample_set'] = f"{len(out)} samples: {names}"
    return out


def run(ctx, inputs, params):
    tables = []
    for o in inputs['pairs']:
        frame = read_table(o.path)[0]
        # the difference rule that made the pair table (sample_pair_difference records it): the scale of `difference`
        frame['difference_unit'] = DIFFERENCE_UNITS.get((o.facts or {}).get('difference'), '')
        tables.append(frame)
    table = pd.concat(tables, ignore_index=True)
    ruler = params.get('ruler_condition') or ''
    order = list(params['order'])
    groups = [c for c in GROUPS if c in table]
    steps, summary, points, finals, samples = [], [], [], [], []
    reference = ruler or order[0]
    for key, part in (table.groupby(groups, sort=False, dropna=False) if groups else [((), table)]):
        key = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
        calls, strengths = [], []
        for k, (prev, nxt) in enumerate(zip(order, order[1:]), 1):
            sub = part.loc[part.condition_a.isin([prev, nxt]) & part.condition_b.isin([prev, nxt])]
            judged = judge(sub, dict(value='difference', reference_condition=prev, direction='distance',
                                     directional=False, within='both', orientation='reference_to_condition'))
            row = next((r for r in judged if r['condition'] == nxt and 'n_seeds' in r), None) or \
                next((r for r in judged if r['condition'] == nxt), None)
            verdict = row['verdict'] if row else 'not_evaluable'
            m_from, m_to = means(sub, prev), means(sub, nxt)
            units = part['difference_unit'].dropna().unique()
            beside = beside_ruler(part, prev, nxt, ruler, units[0] if len(units) == 1 else '')
            call = {'beyond_replicate_variation': 'up' if m_to > m_from else 'down',
                    'within_replicate_variation': 'flat'}.get(verdict, verdict)
            calls.append(call)
            strengths.append(row['strength'] if row else 'not_clear')
            steps.append(dict(key, step=k, from_condition=prev, to_condition=nxt, mean_from=m_from, mean_to=m_to,
                              change=m_to - m_from, change_log2=log2_change(m_from, m_to), verdict=verdict,
                              margin=row['margin'] if row else np.nan, noise=row['noise'] if row else np.nan,
                              strength=strengths[-1], call=call, **beside))
        moving = {c for c in calls if c in ('up', 'down')}
        if any(c not in ('up', 'down', 'flat') for c in calls):
            course = NO_REPLICATES if NO_REPLICATES in calls else 'not_evaluable'
        elif not moving:
            course = 'flat'
        elif len(moving) == 1:
            course = 'increasing' if moving == {'up'} else 'decreasing'
        else:
            course = 'not_monotonic'
        shape, strength = shape_of(calls, strengths)
        summary.append(dict(key, order=' > '.join(order), n_steps=len(calls), calls=' '.join(calls), course=course,
                            shape=shape, strength=strength))
        units = part['difference_unit'].dropna().unique()
        rows, final = endpoints(part, order, reference, params.get('value_unit') or '')
        points += [dict(key, **r) for r in rows]
        finals += [dict(key, **f) for f in final]
        samples += [dict(key, **r) for r in sample_rows(part, order, reference, params.get('quantity') or '',
                                                         params.get('value_unit') or '')]
    facts = {'order': order}
    ident = {k: v for k, v in identity(params).items() if k not in groups}
    where = ('result/trajectory_steps/' + (params['result_key'] + '/' if params['result_key'] else '')
             + (f"depth_seed{params['depth_seed']}/" if params.get('depth_seed') is not None else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    files = {'steps': write_table(ctx, where + 'steps.parquet',
                                  with_identity(pd.DataFrame(steps, columns=groups + STEP_COLUMNS), ident), facts, tsv=True),
             'summary': write_table(ctx, where + 'summary.parquet',
                                    with_identity(pd.DataFrame(summary, columns=groups + SUMMARY_COLUMNS), ident), facts, tsv=True),
             'endpoints': write_table(ctx, where + 'endpoints.parquet',
                                      with_identity(pd.DataFrame(points, columns=groups + ENDPOINT_COLUMNS), ident), facts, tsv=True),
             'endpoint_summary': write_table(ctx, where + 'endpoint_summary.parquet',
                                             with_identity(pd.DataFrame(finals, columns=groups + ENDPOINT_SUMMARY_COLUMNS), ident),
                                             facts, tsv=True),
             'sample_values': write_table(ctx, where + 'sample_values.parquet',
                                          with_identity(pd.DataFrame(samples, columns=groups + SAMPLE_COLUMNS), ident),
                                          facts, tsv=True)}
    return outputs(files, facts={name: facts for name in files}, stats={'n_steps': len(steps)})
