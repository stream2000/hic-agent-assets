"""Measurement verb: the per-feature values of a sample pooled into one number per sample, each feature weighted by its
count of valid pixels (n_valid), not equally.

A feature's `value` is the mean of its finite pixels and `n_valid` is how many there were, so the weighted mean of the
values is the mean of every finite pixel of every feature taken together (a block of many pixels counts for more than a
block of few). The equal-weight mean of the same values is what measure_domains writes beside it. The output is a summary
table in the layout of a measure's per-sample summary (identity columns, sample, condition, replicate, metric, value,
n_features, n_eligible, n_valid), so sample_pair_difference reads it unchanged."""
import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table

GROUPS = ('branch', 'depth_seed', 'analysis', 'window_bp', 'tolerance_bp', 'flank_bp', 'low_bp', 'high_bp', 'motif_class')
COLUMNS = ['sample', 'condition', 'replicate', 'metric', 'value', 'n_features', 'n_eligible', 'n_valid']


def pooled(values, weights):
    """The weighted mean over the features with a finite value and a positive weight; NaN where there is none."""
    use = np.isfinite(values) & (weights > 0)
    return float(np.sum(values[use] * weights[use]) / np.sum(weights[use])) if use.any() else np.nan


def run(ctx, inputs, params):
    metric, weight = params['metric'], params['weight']
    table = pd.concat([read_table(obj.path)[0] for obj in inputs['values']], ignore_index=True)
    table = table.loc[table['metric'] == metric]
    if table.empty:
        raise ValueError(f'no feature value has the metric {metric!r}')
    if weight not in table:
        raise ValueError(f'the feature values have no column {weight!r} to weight by')
    table = table.loc[table['sample'].notna() & table['sample'].astype(str).ne('')]
    groups = [c for c in GROUPS if c in table]
    keys = groups + ['sample', 'condition', 'replicate']
    rows = []
    for key, part in table.groupby(keys, sort=False, dropna=False):
        values = pd.to_numeric(part['value'], errors='coerce').to_numpy(float)
        weights = pd.to_numeric(part[weight], errors='coerce').fillna(0).to_numpy(float)
        value = pooled(values, weights)
        rows.append(dict(zip(keys, key), metric=params['as_metric'], value=value, n_features=len(part),
                         n_eligible=int((np.isfinite(values) & (weights > 0)).sum()), n_valid=int(weights.sum())))
    frame = pd.DataFrame(rows, columns=keys[:len(groups)] + COLUMNS)
    # the pooled rows are another analysis than the equal-weight rows they were made from: they carry the result_key as their
    # analysis, so the pair tables and the verdicts of the two readings stay apart
    label = identity(params).get('analysis')
    if label:
        frame = with_identity(frame, {'analysis': label})
    labels = [f'{prefix}{int(float(frame[column].iloc[0]))}' for column, prefix in (('window_bp', 'w'), ('depth_seed', 'depth_seed'))
              if column in frame and len(frame) and frame[column].nunique() == 1 and pd.notna(frame[column].iloc[0])
              and str(frame[column].iloc[0]) != '']
    where = ('result/pooled_feature_mean/' + (params['result_key'] + '/' if params['result_key'] else '')
             + ''.join(label + '/' for label in labels))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    facts = {'metric': metric, 'as_metric': params['as_metric'], 'weight': weight}
    path = write_table(ctx, where + 'summary.parquet', frame, facts, tsv=True)
    return outputs({'summary': path}, facts={'summary': facts}, stats={'n_rows': len(frame)})
