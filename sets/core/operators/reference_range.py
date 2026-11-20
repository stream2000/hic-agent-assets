"""The reference-range comparison (compare_to_reference): each condition's readouts against the reference
condition's member range, each sample against its paired control, and P(s) per log bin by the same rule.

From the core set's contrast.py (the retired contrast verb), unchanged; only the part compare_to_reference uses."""
from itertools import product
import numpy as np
import pandas as pd
from ._common import COORDS
from ._comparison import boundary_difference, ratios


SAMPLE_COLUMNS = ['sample', 'condition', 'metric', 'value', 'paired_control',
                  'paired_value', 'difference_vs_paired', 'relative_change_vs_paired', 'log2_ratio_vs_paired']


CONTRAST_COLUMNS = ['condition', 'metric', 'value', 'n', 'comparison', 'reference_value',
                    'difference', 'relative_change', 'log2_ratio', 'reference_min', 'reference_max',
                    'reference_range_width', 'effect_over_range',
                    'reference_range_basis', 'reference_range_position', 'reference_range_reason',
                    'member_min', 'member_max']


DECAY_CONDITION_COLUMNS = ['condition', 'logbin', 'low_bp', 'high_bp', 'probability', 'reference_value',
    'reference_min', 'reference_max', 'relative_change', 'log2_ratio', 'reference_range_width',
    'effect_over_range', 'reference_range_position', 'reference_range_reason']


def over_range(difference, low, high):
    """Reference range width (max - min) and |difference| / width; undefined when the width is not positive."""
    width = np.asarray(high, float) - np.asarray(low, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        effect = np.where(width > 0, np.abs(np.asarray(difference, float)) / width, np.nan)
    return width, effect


def reference_groups(facts, params):
    """Sample groups: by condition, or (group_by=sample) each non-reference sample on its own."""
    reference = params['reference_condition']
    groups = {}
    for sample, fact in facts.items():
        condition = fact['condition']
        key = sample if params['group_by'] == 'sample' and condition != reference else condition
        groups.setdefault(key, []).append(sample)
    return groups


def aligned_positions(measured, eligible='n_eligible'):
    """Per-position insulation depth (-log2 insulation score, higher = stronger boundary) by sample, only at
    positions evaluable in every compared sample."""
    aligned = -measured.pivot(index=COORDS, columns='sample', values='is')
    # Only positions evaluable in every compared sample, so all samples are read at the same boundaries.
    joint = measured.pivot(index=COORDS, columns='sample', values=eligible).fillna(0).gt(0).all(axis=1)
    return aligned.loc[joint.reindex(aligned.index).to_numpy()]


def reference_tables(facts, parts, aligned, pairs, params):
    """The per-sample and per-condition tables of the reference-range comparison.

    facts: sample -> facts (sample, condition, paired_control); parts: (sample, metric, value) frames;
    aligned: per-position insulation depth (aligned_positions) or None; pairs: compartment pairs frame (may be empty)."""
    def rule(metric):
        chosen = params['metric_rules'].get(metric, {})
        return (chosen.get('comparison','ratio'), chosen.get('aggregation','mean'),
                chosen.get('reference_range','members'))

    reference = params['reference_condition']
    groups = reference_groups(facts, params)
    parts = list(parts)
    if aligned is not None:
        base = aligned[groups[reference]].mean(axis=1, skipna=False)
        parts.append(pd.DataFrame([(s, metric, value) for s in aligned for metric, value in (
            ('median_insulation_depth', float(aligned[s].median())),
            ('delta_depth_vs_reference_median', float((aligned[s] - base).median())),
            ('insulation_positions', float(len(aligned))))],
            columns=['sample', 'metric', 'value']))
    table = pd.concat(parts, ignore_index=True)
    # A duplicated sample/metric indicates two callers for the same role, never average it away.
    values = table.pivot(index='sample', columns='metric', values='value')
    values = values.reindex([s for s in facts if s in values.index])
    samples, comparisons = [], []
    for sample, row in values.iterrows():
        paired = facts[sample].get('paired_control')
        for metric, value in row.items():
            comparison = rule(metric)[0]
            paired_value = values.at[paired, metric] if paired in values.index else np.nan
            relative, log2 = ratios(value, paired_value) if comparison == 'ratio' else (np.nan, np.nan)
            difference = value - paired_value if comparison != 'descriptive' else np.nan
            if comparison == 'coordinate_difference' and paired in values.index:
                difference = boundary_difference(aligned, [sample], [paired])
            samples.append(dict(sample=sample, condition=facts[sample]['condition'], metric=metric,
                                value=value, paired_control=paired, paired_value=paired_value,
                                difference_vs_paired=difference, relative_change_vs_paired=float(relative),
                                log2_ratio_vs_paired=float(log2)))
    reference_members = groups[reference]
    baseline = values.reindex(reference_members)
    boundary_range = (pd.Series([boundary_difference(aligned, [a], [b])
                                for a, b in product(reference_members, repeat=2)]) if aligned is not None else None)
    for condition, members in groups.items():
        own = values.reindex(members)
        for metric in values:
            comparison, aggregate, range_basis = rule(metric)
            value = float(own[metric].agg(aggregate))
            base = float(baseline[metric].agg(aggregate))
            reference_values = baseline[metric]
            if range_basis == 'boundary_pairs':
                value = boundary_difference(aligned, members, reference_members)
                base, reference_values = 0., boundary_range
            elif range_basis == 'switching_pairs':
                reference_values = pairs.loc[pairs.sample_a.isin(reference_members)
                                            & pairs.sample_b.isin(reference_members), 'label_difference']
            low, high = float(reference_values.min()), float(reference_values.max())
            reason = ('descriptive_metric' if comparison == 'descriptive' else
                      'fewer_than_two_reference_members' if len(reference_members) < 2 else
                      'missing_metric_value' if not np.isfinite(value) else
                      'missing_reference_range' if not np.isfinite(low + high) else '')
            position = '' if reason else 'below' if value < low else 'above' if value > high else 'within'
            relative, log2 = ratios(value, base) if comparison == 'ratio' else (np.nan, np.nan)
            if comparison == 'descriptive':
                base = low = high = np.nan
            width, effect = over_range(value - base, low, high)
            comparisons.append(dict(condition=condition, metric=metric, value=value, n=len(members),
                comparison=comparison, reference_value=base, difference=value-base,
                relative_change=float(relative), log2_ratio=float(log2), reference_min=low,
                reference_max=high, reference_range_width=float(width), effect_over_range=float(effect),
                reference_range_basis=range_basis,
                reference_range_position=position, reference_range_reason=reason,
                # The condition's own spread (one member: no range), beside the reference range.
                member_min=float(own[metric].min()) if range_basis == 'members' else np.nan,
                member_max=float(own[metric].max()) if range_basis == 'members' else np.nan))
    return (pd.DataFrame(samples, columns=SAMPLE_COLUMNS), pd.DataFrame(comparisons, columns=CONTRAST_COLUMNS),
            values, groups)


def decay_comparison(curve, groups, reference_members):
    """Each group's mean P(s) per log bin against the reference members' range at that bin (same
    position / reason rule as the per-condition table)."""
    curve_comparison = pd.DataFrame(columns=DECAY_CONDITION_COLUMNS)
    if len(curve):
        curve_comparison = pd.concat([curve.loc[curve['sample'].isin(members)].groupby(
            ['logbin','low_bp','high_bp'], as_index=False).probability.mean().assign(condition=name)
            for name, members in groups.items()], ignore_index=True)
        controls = curve.loc[curve['sample'].isin(reference_members)].groupby('logbin').probability.agg(['min','max'])
        baseline_curve = curve.loc[curve['sample'].isin(reference_members)].groupby('logbin').probability.mean()
        for col, source in [('reference_min','min'),('reference_max','max')]:
            curve_comparison[col] = curve_comparison.logbin.map(controls[source])
        curve_comparison['reference_value'] = curve_comparison.logbin.map(baseline_curve)
        curve_comparison['relative_change'], curve_comparison['log2_ratio'] = ratios(
            curve_comparison.probability, curve_comparison.reference_value)
        curve_comparison['reference_range_width'], curve_comparison['effect_over_range'] = over_range(
            curve_comparison.probability - curve_comparison.reference_value,
            curve_comparison.reference_min, curve_comparison.reference_max)
        # Same rule as the per-condition table: a reason leaves the position empty.
        value, low, high = (curve_comparison[c].to_numpy(float) for c in ('probability', 'reference_min', 'reference_max'))
        reason = np.select([np.full(len(value), len(reference_members) < 2), ~np.isfinite(value), ~np.isfinite(low + high)],
                           ['fewer_than_two_reference_members', 'missing_metric_value', 'missing_reference_range'], '')
        curve_comparison['reference_range_reason'] = reason
        curve_comparison['reference_range_position'] = np.where(reason != '', '', np.where(
            value < low, 'below', np.where(value > high, 'above', 'within')))
    return curve_comparison[DECAY_CONDITION_COLUMNS]
