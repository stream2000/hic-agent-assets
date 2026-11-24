"""Standard verb: an observed summary against the same summary at random positions.

`observed` is one or more summary tables an action computed on the real position set; `random` is the same
action's summary on random_positions output (one block per draw, a `draw` column), in the same order. With one
observed table and several random tables (e.g. one random set per sample A, each scored by set_retention), the
random tables are read as one. For every observed row and every listed metric the table has, the random values
of the rows with the same keys (one per draw) give the chance level: mean, central 95% range, the observed
value's quantile among the draws, the fold over the random mean and the empirical p on each side
(random_positions.baseline_row). keys and metrics are lists of column names both tables share, or mappings
{observed column: random column} when the two tables name them differently (a pair table's sample_a against
set_retention's reference_sample). The verb does not know which quantity it compares."""
import pandas as pd

from ._common import identity, outputs, read_table, with_identity, write_table
from ._columns import column_of
from .random_positions import BASELINE_COLUMNS, baseline_row, drawn_from

# Identity columns a summary carries (COLUMNS.md); constant within a table, they name the analysis.
IDENTITY = ('branch', 'depth_seed', 'analysis', 'window_bp', 'tolerance_bp', 'flank_bp')


def mapping(value):
    return dict(value) if isinstance(value, dict) else {k: k for k in value}


def wide(table, keys):
    """A long summary (metric, value) as one column per metric, rows by the keys it has (and draw)."""
    if 'metric' not in table or 'value' not in table:
        return table
    index = [k for k in keys if k in table] + (['draw'] if 'draw' in table else [])
    return table.pivot(index=index, columns='metric', values='value').reset_index()


def run(ctx, inputs, params):
    keys, metrics = mapping(params['keys']), mapping(params['metrics'])
    if len(inputs['observed']) == 1:
        pairs = [(inputs['observed'][0], inputs['random'])]
    elif len(inputs['observed']) == len(inputs['random']):
        pairs = [(o, [r]) for o, r in zip(inputs['observed'], inputs['random'])]
    else:
        raise ValueError('observed and random need the same number of tables (pairwise in the same order), '
                         'or one observed table against any number of random tables')
    rows, ident, universe = [], {}, None
    for observed_obj, random_objs in pairs:
        observed = read_table(observed_obj.path)[0]
        random = pd.concat([read_table(r.path)[0] for r in random_objs], ignore_index=True)
        for column in IDENTITY:
            if column in observed and observed[column].nunique() == 1:
                ident.setdefault(column, observed[column].iloc[0])
        universe = drawn_from({'derivation': random_objs[0].facts['positions_derivation']})
        if observed.empty:
            continue   # 0 observed features: nothing to set against chance (the table keeps its columns)
        observed, random = wide(observed, list(keys)), wide(random, list(keys.values()))
        used = [k for k in keys if k in observed]
        # 0 random positions (e.g. an empty position set drawn from): every chance level reads n_draws 0, NaN
        by_key = ({} if random.empty else
                  {key: part for key, part in random.sort_values('draw', kind='stable')
                   .groupby([keys[k] for k in used], sort=False, dropna=False)})
        for _, row in observed.iterrows():
            draws = by_key[tuple(row[k] for k in used)] if by_key else None
            for metric, random_metric in metrics.items():
                if metric not in observed:
                    continue
                values = draws[random_metric].to_numpy(float) if draws is not None else []
                rows.append(baseline_row(row[metric], values, metric=metric,
                                         against=params['against'].format(**row.to_dict()),
                                         n=row[column_of(observed.columns, params['n_column'])], universe=universe,
                                         **{k: row[k] for k in used}))
    names = list(dict.fromkeys(k for k in keys if any(k in r for r in rows)))
    rows = [{**{k: '' for k in names}, **row} for row in rows]
    table = pd.DataFrame(rows, columns=names + [c for c in BASELINE_COLUMNS if c not in names])
    ident = {**ident, **identity(params)}
    facts = {'observed': [o.object_id for o in inputs['observed']], 'random': [o.object_id for o in inputs['random']],
             'metrics': metrics, 'universe': universe}
    window, seed = ident.get('window_bp'), ident.get('depth_seed')
    # one file name per analysis: the delivery merges same-named files across windows and seeds, and the
    # analyses' tables have different key columns
    where = ('result/chance_baseline/' + (f'w{window}/' if window is not None else '')
             + (f'depth_seed{seed}/' if seed is not None and seed == seed else ''))
    (ctx.staging / where).mkdir(parents=True, exist_ok=True)
    name = (params['result_key'] or 'baseline') + '.parquet'
    path = write_table(ctx, where + name, with_identity(table, ident), facts, tsv=True)
    return outputs({'baseline': path}, facts={'baseline': facts}, stats={'n_rows': len(table)})
