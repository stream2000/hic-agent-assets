"""Measurement verb: one number per sample becomes the difference of every pair of samples.

A wide table gives the number in the column `value`; a long table (metric, value) in the rows whose metric is
`value`. Rows without a sample (condition summaries) are left out; sample and condition come from the table, else
from the object's facts. Samples are paired only within one analysis (the identity columns the table carries),
and those columns are kept. The output is a pair table for pair_contrast (sample_a, condition_a, sample_b,
condition_b, difference). Without an analysis column in the values, the result_key is written as `analysis`.
A pair with a sample without a value has no difference (NaN) and says why in not_evaluable (the sample's own
not_evaluable reason when its table gives one), so the verdict counts it as missing instead of dropping it."""
from itertools import combinations

import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from ._filters import same_value

GROUPS = ('branch', 'depth_seed', 'analysis', 'window_bp', 'tolerance_bp', 'flank_bp', 'low_bp', 'high_bp', 'motif_class')
COLUMNS = ['metric', 'sample_a', 'condition_a', 'sample_b', 'condition_b', 'value_a', 'value_b', 'difference',
           'not_evaluable']


def abs_log2_ratio(a, b):
    """|log2(b / a)|; two equal values (0 and 0 too: two samples calling no loops) differ by 0, and 0 against a
    positive count is infinitely apart (every loop lost or gained), a value pair_contrast judges as any other."""
    if a == b:
        return 0.0
    with np.errstate(divide='ignore'):
        return float(abs(np.log2(np.float64(b) / np.float64(a)))) if a else np.inf


DIFFERENCES = {'abs_difference': lambda a, b: abs(b - a), 'abs_log2_ratio': abs_log2_ratio}


def values_of(obj, value):
    table = read_table(obj.path)[0]
    if value not in table and {'metric', 'value'} <= set(table):
        table = table.loc[table.metric == value].drop(columns='metric').rename(columns={'value': value})
    for column in ('sample', 'condition'):
        if column not in table:
            table[column] = obj.facts[column]
    return table


def run(ctx, inputs, params):
    value = params['value']
    value_columns = params.get('value_columns') or {}
    if value_columns and value not in value_columns:
        raise ValueError(f'{value!r}: choose one of {", ".join(value_columns)}')
    value = value_columns.get(value, value)
    carried = list(dict.fromkeys(value_columns.values()))
    carried_columns = [f'{column}_{side}' for column in carried for side in ('a', 'b')]
    table = pd.concat([values_of(obj, value) for obj in inputs['values']], ignore_index=True)
    for column, wanted in params['filter'].items():
        table = table.loc[same_value(table[column], wanted)]
    table = table.loc[table['sample'].notna() & table['sample'].astype(str).ne('')]
    groups = [c for c in GROUPS if c in table]
    difference = DIFFERENCES[params['difference']]
    rows = []
    for key, part in (table.groupby(groups, sort=False, dropna=False) if groups else [((), table)]):
        key = key if isinstance(key, tuple) else (key,)
        repeated = part['sample'][part['sample'].duplicated()]
        if len(repeated):
            raise ValueError(f'{value}: more than one row for sample {repeated.iloc[0]!r} in one analysis; '
                             'choose one row with filter')
        values = pd.to_numeric(part[value], errors='coerce').astype(float)
        # why a sample has no value: its own reason (not_evaluable) when the table gives one
        why = (part['not_evaluable'].fillna('').astype(str) if 'not_evaluable' in part else pd.Series('', part.index))
        samples = list(zip(part['sample'], part['condition'], values, why, part.index))
        for (sample_a, condition_a, a, why_a, i), (sample_b, condition_b, b, why_b, j) in combinations(samples, 2):
            reason = '; '.join(f"{s}: {w or f'no {value}'}" for s, x, w in ((sample_a, a, why_a), (sample_b, b, why_b))
                               if np.isnan(x))
            rows.append(dict(zip(groups, key), metric=value, sample_a=sample_a, condition_a=condition_a, sample_b=sample_b,
                             condition_b=condition_b, value_a=a, value_b=b,
                             difference=np.nan if reason else float(difference(a, b)), not_evaluable=reason,
                             **{f'{column}_{side}': part.at[index, column]
                                for column in carried for side, index in (('a', i), ('b', j))}))
    frame = pd.DataFrame(rows, columns=groups + COLUMNS + carried_columns)
    # The result_key is the analysis label when the values carry none (e.g. loop strength on the fixed positions),
    # so the pair tables of several analyses merge by identity on delivery.
    label = identity(params).get('analysis')
    if label and 'analysis' not in frame:
        frame = with_identity(frame, {'analysis': label})
    # One subdirectory per window and seed the table carries, as replicate_retention: the same analysis on several
    # windows or depth seeds would otherwise write one file and the delivery would keep only the last.
    labels = [f'{prefix}{int(float(frame[column].iloc[0]))}' for column, prefix in (('window_bp', 'w'), ('depth_seed', 'depth_seed'))
              if column in frame and len(frame) and frame[column].nunique() == 1 and pd.notna(frame[column].iloc[0])
              and str(frame[column].iloc[0]) != '']
    where = ('result/sample_pair_difference/' + (params['result_key'] + '/' if params['result_key'] else '')
             + ''.join(label + '/' for label in labels))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    facts = {'value': value, 'difference': params['difference']}
    path = write_table(ctx, where + 'pairs.parquet', frame, facts, tsv=True)
    return outputs({'pairs': path}, facts={'pairs': facts}, stats={'n_pairs': len(frame)})
