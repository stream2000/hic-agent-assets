"""Align fixed-domain measurements and calculate same-domain reference changes."""
import numpy as np
import pandas as pd
from ._common import one, outputs, read_table, write_table
from ._sample_lineage import require_atomic_sample
from .reference_range import over_range

PER_CONDITION = ['condition', 'n', 'value', 'reference_value', 'difference', 'log2_ratio', 'member_min', 'member_max',
                 'reference_min', 'reference_max', 'reference_range_width', 'effect_over_range',
                 'reference_range_position', 'reference_range_reason']


def changes(annotation, values, samples, reference_condition):
    for facts in samples.to_dict('records'):
        require_atomic_sample(facts)
    if len(set(samples['sample'])) != len(samples):
        raise ValueError('sample identities must be unique for each measurement branch')
    # An empty reference_condition is no baseline: the measurements are read on their own (a processed signal that is
    # already an effect, e.g. -log10 p of a depletion against its control, has no control track).
    if reference_condition and not samples.condition.eq(reference_condition).any():
        raise ValueError('no measured reference members')
    if values.metric.nunique() != 1:
        raise ValueError('each comparison branch requires a single metric')
    if values.duplicated(['sample', 'feature_id']).any():
        raise ValueError('each sample must have one measurement per fixed domain')
    if not set(values.feature_id) <= set(annotation.feature_id):
        raise ValueError('measurement feature identities do not match fixed domains')
    if not set(values['sample']) <= set(samples['sample']):
        raise ValueError('measurement sample identity absent from selected sample facts')
    # A complete grid retains missing domains, samples, chromosome ends and excluded view domains.
    grid = annotation.merge(samples, how='cross').merge(
        values[['feature_id', 'sample', 'value', 'n_valid', 'n_total']],
        on=['feature_id', 'sample'], how='left', validate='one_to_one')
    finite = grid.pivot(index='feature_id', columns='sample', values='value').reindex(columns=samples['sample'])
    joint = np.isfinite(finite).all(axis=1)
    grid['common_support'] = grid.feature_id.map(joint)
    references = list(samples.loc[samples.condition.eq(reference_condition), 'sample']) if reference_condition else []
    baseline = finite[references].mean(axis=1, skipna=False) if references else pd.Series(np.nan, index=finite.index)
    grid['reference_value'] = grid.feature_id.map(baseline)
    grid['difference'] = grid.value - grid.reference_value
    with np.errstate(divide='ignore', invalid='ignore'):
        grid['log2_ratio'] = np.where((grid.value > 0) & (grid.reference_value > 0),
                                     np.log2(grid.value / grid.reference_value), np.nan)
    grid['metric'] = values.metric.iloc[0] if len(values) else 'measurement'
    return grid


def per_condition(grid, samples, reference_condition):
    """Each fixed domain x condition: the condition's member mean against the reference-member mean and range at that
    same domain (the reference-range rule of compare_to_reference, one domain at a time). A member missing at a
    domain leaves that domain's mean, range and position missing."""
    order = grid.feature_id.drop_duplicates()
    finite = grid.pivot(index='feature_id', columns='sample', values='value').reindex(order)
    references = list(samples.loc[samples.condition.eq(reference_condition), 'sample']) if reference_condition else []
    if references:
        base = finite[references]
        reference_value = base.mean(axis=1, skipna=False)
        low, high = base.min(axis=1, skipna=False), base.max(axis=1, skipna=False)
    else:
        reference_value = low = high = pd.Series(np.nan, index=finite.index)
    per_sample = set(samples.columns) | {'value', 'n_valid', 'n_total', 'reference_value', 'difference', 'log2_ratio'}
    domains = grid.drop_duplicates('feature_id').drop(columns=[c for c in grid if c in per_sample])
    parts = []
    for condition, members in samples.groupby('condition', sort=False)['sample']:
        own = finite[list(members)]
        value = own.mean(axis=1, skipna=False)
        difference = value - reference_value
        with np.errstate(divide='ignore', invalid='ignore'):
            log2 = np.where((value > 0) & (reference_value > 0), np.log2(value / reference_value), np.nan)
        reason = np.where(not references, 'no_baseline', np.where(len(references) < 2, 'fewer_than_two_reference_members',
                          np.where(~np.isfinite(value), 'missing_metric_value',
                                   np.where(~np.isfinite(low + high), 'missing_reference_range', ''))))
        position = np.where(reason != '', '', np.where(value < low, 'below', np.where(value > high, 'above', 'within')))
        width, effect = over_range(difference, low, high)
        parts.append(pd.DataFrame(dict(feature_id=finite.index, condition=condition, n=len(members), value=value.to_numpy(),
            reference_value=reference_value.to_numpy(), difference=difference.to_numpy(), log2_ratio=log2,
            member_min=own.min(axis=1, skipna=False).to_numpy(), member_max=own.max(axis=1, skipna=False).to_numpy(),
            reference_min=low.to_numpy(), reference_max=high.to_numpy(), reference_range_width=width,
            effect_over_range=effect, reference_range_position=position, reference_range_reason=reason)))
    table = pd.concat(parts, ignore_index=True)
    out = domains.merge(table, on='feature_id', how='right', validate='one_to_many')
    return out[[c for c in domains if c != 'common_support'] + ['common_support'] + PER_CONDITION]


def run(ctx, inputs, params):
    ref = one(inputs, 'annotations')
    objects = inputs['values']
    kinds = {o.facts.get('signal_unit') for o in objects if o.facts.get('signal_unit')}
    normalizations = {o.facts.get('signal_normalization') for o in objects if o.facts.get('signal_unit')}
    names = {o.facts.get('signal_name', 'signal') for o in objects if o.facts.get('signal_unit')}
    if len(kinds) > 1 or len(names) > 1 or len(normalizations) > 1:
        raise ValueError('signal comparison requires one signal_name, signal_unit and signal_normalization; compare marks separately')
    parts = []
    for obj in objects:
        frame = read_table(obj.path)[0]
        if not {'chrom','start','end'} <= set(frame):
            anchors = read_table(obj.path.parent / 'anchors.parquet')[0]
            coordinates = anchors[['feature_id','chrom1','start1','end1']].rename(
                columns={'chrom1':'chrom','start1':'start','end1':'end'})
            frame = frame.merge(coordinates, on='feature_id', validate='many_to_one')
        frame['feature_id'] = (frame.chrom.astype(str) + ':' + frame.start.astype(str)
                               + '-' + frame.end.astype(str))
        parts.append(frame)
    values = pd.concat(parts, ignore_index=True)
    samples = pd.DataFrame([dict(sample=o.facts['sample'], condition=o.facts['condition'],
                                members=o.facts.get('members', []), source_samples=o.facts.get('source_samples', []),
                                pooled=o.facts.get('pooled', False)) for o in inputs['samples']])
    grid = changes(read_table(ref.path)[0], values, samples, params['reference_condition'])
    where = 'result/compartment_domain_changes/' + params['result_key']
    (ctx.staging / where).mkdir(parents=True)
    meta = dict(parameters=params, reference_set=ref.facts['reference_set'],
                source_scores=[o.object_id for o in objects], signal_units=sorted(kinds), signal_names=sorted(names), signal_normalizations=sorted(normalizations),
                summary_support='fixed domains finite in every selected sample, equal domain weight',
                reference_rule='arithmetic mean of atomic reference members at each same fixed domain; missing remains missing')
    table = per_condition(grid, samples, params['reference_condition'])
    condition_meta = dict(meta, per_condition_rule='each condition\'s member mean at each fixed domain against the '
                          'reference-member mean and min/max at that domain; descriptive, not a significance test')
    return outputs({'values': write_table(ctx, where + '/domains.parquet', grid, meta, tsv=True),
                    'per_condition': write_table(ctx, where + '/per_condition.parquet', table, condition_meta, tsv=True)},
                   {'values': meta, 'per_condition': condition_meta})
