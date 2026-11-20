"""Standard verb: each condition's readouts against the reference condition's member range, and each sample
against its registered paired control (the reference-range rule, reference_range.py).

values takes one-number-per-sample readouts (sample, metric, value; counts tables by their region_id == 'all'
rows), per-sample P(s) log bins (decay_sample_bins: one row per bin, the bin number as feature_id), and
compartment pairs (compartment_pairs: the reference range of the switching_pairs rule). positions takes each
sample's insulation at fixed positions (measure_boundaries), read as insulation depth (-log2 insulation score, higher
= stronger boundary): median_insulation_depth, delta_depth_vs_reference_median (positive = stronger) and
insulation_positions over the positions evaluable in every sample (the coordinate_difference and
boundary_pairs rules read them). Positions with a draw column (random_positions) give every row per draw."""
import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from ._comparison import ratios
from .contact_decay import DECAY_SAMPLE_COLUMNS
from .reference_range import (CONTRAST_COLUMNS, SAMPLE_COLUMNS as PAIRED_COLUMNS, aligned_positions,
                              decay_comparison, reference_groups, reference_tables)

COMPARISON_COLUMNS = ['condition', 'metric', 'feature_id'] + CONTRAST_COLUMNS[2:]
SAMPLE_COLUMNS = ['sample', 'condition', 'metric', 'feature_id'] + PAIRED_COLUMNS[3:]
BINNED = 'contact_probability'


def readouts(objects):
    parts = []
    for obj in objects:
        frame = read_table(obj.path)[0]
        if obj.type == 'feature_summary_table':
            frame = frame.loc[frame.region_id.eq('all')]
        parts.append(frame[['sample', 'metric', 'value']])
    return parts


def binned(curve, facts, groups, reference_members):
    """P(s) log bins: per condition against the reference members' range (reference_range's curve rule), and per
    sample against its paired control, in the comparison tables' columns (bin number as feature_id)."""
    curve = curve.sort_values(['sample', 'logbin'], kind='stable').reset_index(drop=True)
    table = decay_comparison(curve, groups, reference_members)
    spread = pd.concat([curve.loc[curve['sample'].isin(members)].groupby('logbin').probability.agg(['min', 'max'])
                        .assign(condition=name).reset_index() for name, members in groups.items()], ignore_index=True)
    table = table.merge(spread, on=['condition', 'logbin'], how='left')
    comparison = pd.DataFrame(dict(
        condition=table.condition, metric=BINNED, feature_id=table.logbin.astype(str), value=table.probability,
        n=table.condition.map({name: len(members) for name, members in groups.items()}), comparison='ratio',
        reference_value=table.reference_value, difference=table.probability - table.reference_value,
        relative_change=table.relative_change, log2_ratio=table.log2_ratio, reference_min=table.reference_min,
        reference_max=table.reference_max, reference_range_width=table.reference_range_width,
        effect_over_range=table.effect_over_range, reference_range_basis='members',
        reference_range_position=table.reference_range_position, reference_range_reason=table.reference_range_reason,
        member_min=table['min'], member_max=table['max']), columns=COMPARISON_COLUMNS)
    at = curve.set_index(['sample', 'logbin']).probability
    rows = []
    for sample in [s for s in facts if s in set(curve['sample'])]:
        paired = facts[sample].get('paired_control')
        own = curve.loc[curve['sample'].eq(sample)]
        paired_value = (at.reindex(pd.MultiIndex.from_arrays([[paired] * len(own), own.logbin])).to_numpy()
                        if paired in set(curve['sample']) else np.full(len(own), np.nan))
        relative, log2 = ratios(own.probability.to_numpy(), paired_value)
        rows.append(pd.DataFrame(dict(sample=sample, condition=facts[sample]['condition'], metric=BINNED,
            feature_id=own.logbin.astype(str).to_numpy(), value=own.probability.to_numpy(), paired_control=paired,
            paired_value=paired_value, difference_vs_paired=own.probability.to_numpy() - paired_value,
            relative_change_vs_paired=relative, log2_ratio_vs_paired=log2)))
    per_sample = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=SAMPLE_COLUMNS)
    return per_sample[SAMPLE_COLUMNS], comparison


def tables(facts, parts, measured, pairs, curve, params):
    aligned = (aligned_positions(measured.assign(n_eligible=measured.evaluable.astype(int)))
               if measured is not None else None)
    per_sample, comparison = [], []
    if parts or aligned is not None:
        samples, conditions, _, groups = reference_tables(facts, parts, aligned, pairs, params)
        per_sample.append(samples.assign(feature_id='')[SAMPLE_COLUMNS])
        comparison.append(conditions.assign(feature_id='')[COMPARISON_COLUMNS])
    if len(curve):
        groups = reference_groups(facts, params)
        samples, conditions = binned(curve, facts, groups, groups[params['reference_condition']])
        per_sample.append(samples)
        comparison.append(conditions)
    return (pd.concat(per_sample, ignore_index=True) if per_sample else pd.DataFrame(columns=SAMPLE_COLUMNS),
            pd.concat(comparison, ignore_index=True) if comparison else pd.DataFrame(columns=COMPARISON_COLUMNS))


def run(ctx, inputs, params):
    facts = {obj.facts['sample']: obj.facts for obj in inputs['samples']}
    kinds = {}
    for obj in inputs['values']:
        kinds.setdefault(obj.type, []).append(obj)
    pairs = (pd.concat([read_table(o.path)[0] for o in kinds.pop('compartment_pairs')], ignore_index=True)
             if 'compartment_pairs' in kinds else pd.DataFrame())
    curve = (pd.concat([read_table(o.path)[0][DECAY_SAMPLE_COLUMNS] for o in kinds.pop('decay_sample_bins')],
                       ignore_index=True) if 'decay_sample_bins' in kinds else pd.DataFrame(columns=DECAY_SAMPLE_COLUMNS))
    parts = readouts([o for group in kinds.values() for o in group])
    measured = (pd.concat([read_table(o.path)[0] for o in inputs['positions']], ignore_index=True)
                if inputs['positions'] else None)
    if measured is not None and 'draw' in measured:
        # Random positions: the same tables once per draw, each row tagged with its draw.
        per_sample, comparison = zip(*[[t.assign(draw=draw) for t in tables(facts, parts, part.drop(columns='draw'),
                                                                            pairs, curve, params)]
                                       for draw, part in measured.groupby('draw', sort=True)])
        per_sample, comparison = (pd.concat(t, ignore_index=True) for t in (per_sample, comparison))
    else:
        per_sample, comparison = tables(facts, parts, measured, pairs, curve, params)
    groups = reference_groups(facts, params)
    meta = dict(groups=groups, reference_condition=params['reference_condition'], parameters=params,
                sources={slot: [obj.object_id for obj in group] for slot, group in inputs.items()},
                reference_range='full reference condition; descriptive, not a significance test')
    derivation = next((o.facts['positions_derivation'] for o in inputs['positions']
                       if o.facts.get('positions_derivation')), None)
    if derivation:
        meta['positions_derivation'] = derivation
    where = 'result/compare_to_reference/' + (params['result_key'] + '/' if params['result_key'] else '')
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    ident = identity(params, window_bp=None if params.get('window') is None else int(params['window']))
    files = {'comparison': write_table(ctx, where + 'per_condition.parquet', with_identity(comparison, ident), meta, tsv=True),
             'per_sample': write_table(ctx, where + 'per_sample.parquet', with_identity(per_sample, ident), meta, tsv=True)}
    return outputs(files, {name: meta for name in files})
