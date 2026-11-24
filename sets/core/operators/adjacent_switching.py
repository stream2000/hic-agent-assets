"""Measurement verb: A/B switching between each two adjacent conditions of an ordered series (switch_reference=adjacent).

pairs: the pair table of compartment_compare (every pair of samples, label_difference = the fraction of bins whose A/B
labels differ, bins valid on both sides). For each adjacent pair of conditions in `order` (earlier -> later) the step is
pair_contrast's rule with the earlier condition as the reference (pair_contrast.judge: distance, both within-condition sets,
the seed rule), read on the same bins and the same sample pairs as the verdict against the control: beyond replicate
variation, within it, or not evaluable. Beside the verdict, the mean fraction switched across the two conditions
(switching_fraction, with its range and the number of sample pairs) and the replicate-pair fractions of each side.
This is a second reading beside the default one (every condition against the control): it changes no row of that."""
import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from .pair_contrast import GROUPS, judge

STEP_COLUMNS = ['step', 'from_condition', 'to_condition', 'switching_fraction', 'switching_min', 'switching_max', 'n_pairs',
                'within_from_max', 'within_to_max', 'verdict', 'margin', 'noise', 'strength']
VALUE = 'label_difference'


def run(ctx, inputs, params):
    table = pd.concat([read_table(o.path)[0] for o in inputs['pairs']], ignore_index=True)
    order = list(params['order'])
    groups = [c for c in GROUPS if c in table]
    steps = []
    for key, part in (table.groupby(groups, sort=False, dropna=False) if groups else [((), table)]):
        key = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
        for k, (prev, nxt) in enumerate(zip(order, order[1:]), 1):
            sub = part.loc[part.condition_a.isin([prev, nxt]) & part.condition_b.isin([prev, nxt])]
            judged = judge(sub, dict(value=VALUE, reference_condition=prev, direction='distance', directional=False,
                                     within='both', orientation='reference_to_condition'))
            row = next((r for r in judged if r['condition'] == nxt and 'n_seeds' in r), None) or \
                next((r for r in judged if r['condition'] == nxt), None)
            steps.append(dict(key, step=k, from_condition=prev, to_condition=nxt,
                              switching_fraction=row['across_mean'] if row else np.nan,
                              switching_min=row['across_min'] if row else np.nan,
                              switching_max=row['across_max'] if row else np.nan,
                              n_pairs=row['n_across'] if row else 0,
                              within_from_max=row['within_reference_max'] if row else np.nan,
                              within_to_max=row['within_condition_max'] if row else np.nan,
                              verdict=row['verdict'] if row else 'not_evaluable',
                              margin=row['margin'] if row else np.nan, noise=row['noise'] if row else np.nan,
                              strength=row['strength'] if row else 'not_clear'))
    facts = {'order': order}
    ident = {k: v for k, v in identity(params).items() if k not in groups}
    where = 'result/adjacent_switching/'
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    files = {'steps': write_table(ctx, where + 'steps.parquet',
                                  with_identity(pd.DataFrame(steps, columns=groups + STEP_COLUMNS), ident), facts, tsv=True)}
    return outputs(files, facts={'steps': facts}, stats={'n_steps': len(steps)})
