"""Signed change between two condition means on exact object keys."""
import numpy as np
import pandas as pd

from ._common import finite, outputs, two_conditions, write_table
from .sample_pair_difference import values_of


def run(ctx, inputs, params):
    objects = inputs['values']
    keys, value = params['delta_keys'], params['delta_value']
    if not keys:
        raise ValueError('delta_keys must name the columns identifying one object')
    table = pd.concat([values_of(obj, value) for obj in objects], ignore_index=True)
    table = table.loc[table['sample'].notna() & table['sample'].astype(str).ne(''), [*keys, 'sample', 'condition', value]]
    reference, comparison = two_conditions(table['condition'], params['reference_condition'])
    if table[keys + ['condition']].isna().any().any():
        raise ValueError('Every sample row must have an object key and condition')
    if table.duplicated([*keys, 'sample', 'condition']).any():
        raise ValueError('Find one row per sample, condition and object key before computing a condition delta')

    result = table[keys].drop_duplicates().set_index(keys)
    for side, condition in [('reference', reference), ('comparison', comparison)]:
        selected = table.loc[table['condition'].eq(condition)]
        samples = selected['sample'].nunique()
        groups = finite(selected.set_index(keys)[value]).groupby(level=keys, observed=True)
        count = groups.count().reindex(result.index, fill_value=0)
        result[f'n_{side}'] = count
        result[f'{side}_mean'] = groups.mean().where(count.eq(samples))

    before, after = result['reference_mean'], result['comparison_mean']
    mode = params['delta_mode']
    if mode == 'log2_ratio':
        before, after = np.log2(before.where(before > 0)), np.log2(after.where(after > 0))
    result['delta'] = after - before
    result = result.assign(reference_condition=reference, condition=comparison, delta_mode=mode).reset_index()
    facts = {'value': value, 'delta_mode': mode, 'reference_condition': reference, 'comparison_condition': comparison}
    for name in ('reference', 'binning'):
        common = objects[0].facts.get(name)
        if common is not None and all(obj.facts.get(name) == common for obj in objects):
            facts[name] = common
    path = write_table(ctx, 'result/condition_delta/delta.parquet', result, facts, tsv=True)
    return outputs({'delta': path}, {'delta': facts}, {'n_objects': len(result), 'n_valid': int(result.delta.count())})
