"""Measurement verb: how much of a loss the recovery condition makes up, (recovery - treated) / (reference - treated),
for every combination of one replicate of each of the three conditions, and its range.

values: per-sample table (wide: the column `metric`; long: rows whose metric is it). One row per combination (a
reference replicate, a treated replicate, a recovery replicate) and one summary row per analysis (identity columns
the table carries): min, max, n and the fraction from the condition means (the point estimate other tools give).
The range comes from the replicates, not a test; an end difference near zero makes the fraction unstable.

How far to trust the fraction is given beside it (user 2026-11-16: the number is given and the reader is told whether to read
it): the denominator (reference mean - treated mean) is set against the control's own replicate fluctuation, the largest
difference between two reference replicates of the same quantity (ruler_max, the same linear scale as the denominator).
fraction_status is `ok` when the denominator is larger than every reference pair, `unreliable` when it is not (the loss is
within what two control replicates differ by: the ratio of two numbers of that size is not to be read), `no_ruler` when there
is no pair of reference replicates. With fewer than two reference samples in a group (a quantity measured at each control
replicate's own positions leaves one) the pairs come from the optional input ruler_pairs: its rows `pair == within_reference`
of the same analysis, the column ruler_column."""
from itertools import combinations, product

import numpy as np
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table

GROUPS = ('branch', 'depth_seed', 'analysis', 'window_bp', 'tolerance_bp', 'flank_bp', 'positions_from', 'low_bp', 'high_bp')
PAIR_GROUPS = ('branch', 'depth_seed', 'analysis', 'window_bp', 'tolerance_bp', 'flank_bp', 'low_bp', 'high_bp')
OK, UNRELIABLE, NO_RULER = 'ok', 'unreliable', 'no_ruler'   # as trajectory_steps fraction_status
COMBO_COLUMNS = ['metric', 'reference_sample', 'treated_sample', 'recovery_sample', 'reference_value', 'treated_value',
                 'recovery_value', 'recovery_fraction']
SUMMARY_COLUMNS = ['metric', 'reference_condition', 'treated_condition', 'recovery_condition', 'n_combinations',
                   'recovery_fraction_min', 'recovery_fraction_max', 'recovery_fraction_of_means', 'denominator', 'ruler_max',
                   'n_ruler_pairs', 'denominator_vs_ruler', 'fraction_status']
BEYOND, WITHIN = 'beyond_ruler_pairs', 'within_ruler_pairs'


def recover(table, metric, conditions, ruler_rows=None, ruler_column='abs_delta'):
    """(combinations, summary, group columns) of a per-sample table: one fraction per combination of a reference, a treated and a
    recovery sample, one summary row per group, the denominator set against the reference samples' own differences."""
    groups = [c for c in GROUPS if c in table]
    combos, summary = [], []
    for key, part in (table.groupby(groups, sort=False, dropna=False) if groups else [((), table)]):
        key = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
        sets = [part.loc[part.condition.eq(c)].set_index('sample')[metric].astype(float) for c in conditions]
        rows = []
        for r, t, v in product(*(s.items() for s in sets)):
            with np.errstate(divide='ignore', invalid='ignore'):
                fraction = (v[1] - t[1]) / (r[1] - t[1])
            rows.append(dict(key, metric=metric, reference_sample=r[0], treated_sample=t[0], recovery_sample=v[0],
                             reference_value=r[1], treated_value=t[1], recovery_value=v[1], recovery_fraction=fraction))
        combos += rows
        f = np.array([row['recovery_fraction'] for row in rows], float)
        f = f[np.isfinite(f)]
        m = [s.mean() for s in sets]
        with np.errstate(divide='ignore', invalid='ignore'):
            of_means = (m[2] - m[1]) / (m[0] - m[1])
        pairs = [abs(x - y) for x, y in combinations(sets[0].dropna().to_numpy(float), 2)]
        if not pairs and ruler_rows is not None:
            here = ruler_rows.loc[ruler_rows['pair'].eq('within_reference')]
            for column in PAIR_GROUPS:
                if column in key and column in here:
                    here = here.loc[here[column].eq(key[column])]
            pairs = list(pd.to_numeric(here[ruler_column], errors='coerce').dropna().abs())
        denominator = m[0] - m[1]
        ruler_max = max(pairs) if pairs else np.nan
        beside = '' if not pairs or not np.isfinite(denominator) else BEYOND if abs(denominator) > ruler_max else WITHIN
        summary.append(dict(key, metric=metric, reference_condition=conditions[0], treated_condition=conditions[1],
                            recovery_condition=conditions[2], n_combinations=len(f),
                            recovery_fraction_min=float(f.min()) if len(f) else np.nan,
                            recovery_fraction_max=float(f.max()) if len(f) else np.nan,
                            recovery_fraction_of_means=float(of_means), denominator=float(denominator),
                            ruler_max=float(ruler_max), n_ruler_pairs=len(pairs), denominator_vs_ruler=beside,
                            fraction_status=NO_RULER if not beside else OK if beside == BEYOND else UNRELIABLE))
    return combos, summary, groups


def run(ctx, inputs, params):
    metric = params['metric']
    table = pd.concat([read_table(o.path)[0] for o in inputs['values']], ignore_index=True)
    if metric not in table:
        table = table.loc[table.metric.eq(metric)].rename(columns={'value': metric})
    table = table.loc[table['sample'].notna() & table['sample'].astype(str).ne('')]
    ruler_rows = None
    if inputs.get('ruler_pairs'):
        ruler_rows = pd.concat([read_table(o.path)[0] for o in inputs['ruler_pairs']], ignore_index=True)
    conditions = (params['reference_condition'], params['treated_condition'], params['recovery_condition'])
    combos, summary, groups = recover(table, metric, conditions, ruler_rows, params['ruler_column'])
    facts = {'metric': metric, 'conditions': list(conditions)}
    ident = {k: v for k, v in identity(params).items() if k not in groups}
    where = ('result/recovery_range/' + (params['result_key'] + '/' if params['result_key'] else '')
             + (f"depth_seed{params['depth_seed']}/" if params.get('depth_seed') is not None else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    files = {'combinations': write_table(ctx, where + 'combinations.parquet',
                                         with_identity(pd.DataFrame(combos, columns=groups + COMBO_COLUMNS), ident), facts, tsv=True),
             'summary': write_table(ctx, where + 'summary.parquet',
                                    with_identity(pd.DataFrame(summary, columns=groups + SUMMARY_COLUMNS), ident), facts, tsv=True)}
    return outputs(files, facts={name: facts for name in files}, stats={'n_combinations': len(combos)})
