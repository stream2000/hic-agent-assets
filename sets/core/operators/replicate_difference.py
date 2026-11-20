"""Within-condition replicate differences of per-sample metrics, with their direction."""
from collections import defaultdict

import numpy as np
import pandas as pd

from ._common import read_table, write_table
from hicagent.asset_api import StepOutput

COLUMNS = ['condition', 'metric', 'sample_a', 'sample_b', 'replicate_a', 'replicate_b',
           'value_a', 'value_b', 'difference', 'direction']
CONSISTENCY = ['metric', 'replicate_a', 'replicate_b', 'n_conditions', 'n_higher', 'n_lower', 'n_other',
               'same_direction']


def values(inputs):
    """{sample: {metric: value}} from long metric tables and the whole-curve range slopes."""
    found = defaultdict(dict)
    for obj in inputs.get('metrics', []):
        frame, _ = read_table(obj.path)
        for row in frame.itertuples():
            found[row.sample][row.metric] = float(row.value)
    for obj in inputs.get('slopes', []):
        frame, _ = read_table(obj.path)
        fitted = frame.loc[frame.kind.eq('range') & frame.region.eq('combined')]
        for row in fitted.itertuples():
            found[row.sample][f'slope_{int(row.low_bp)}_{int(row.high_bp)}'] = float(row.slope)
    return found


def direction(difference):
    if not np.isfinite(difference):
        return 'undetermined'
    return 'higher' if difference > 0 else 'lower' if difference < 0 else 'equal'


def run(ctx, inputs, params):
    found = values(inputs)
    members = defaultdict(list)
    for obj in inputs['matrices']:
        members[obj.facts['condition']].append((obj.facts.get('replicate'), obj.facts['sample']))
    rows = []
    for condition, group in sorted(members.items()):
        group = sorted(group, key=lambda m: (m[0] is None, str(m[0]) if m[0] is not None else '', m[1]))
        for i, (rep_a, a) in enumerate(group):
            for rep_b, b in group[i + 1:]:
                for metric in sorted(set(found[a]) & set(found[b])):
                    diff = found[b][metric] - found[a][metric]
                    rows.append(dict(condition=condition, metric=metric, sample_a=a, sample_b=b,
                                     replicate_a=rep_a, replicate_b=rep_b, value_a=found[a][metric],
                                     value_b=found[b][metric], difference=diff, direction=direction(diff)))
    table = pd.DataFrame(rows, columns=COLUMNS)
    summary = []
    for (metric, rep_a, rep_b), part in table.groupby(['metric', 'replicate_a', 'replicate_b'], sort=True, dropna=False):
        counts = part.direction.value_counts()
        higher, lower = int(counts.get('higher', 0)), int(counts.get('lower', 0))
        summary.append(dict(metric=metric, replicate_a=rep_a, replicate_b=rep_b, n_conditions=len(part),
                            n_higher=higher, n_lower=lower, n_other=len(part) - higher - lower,
                            same_direction=bool(len(part) >= 2 and (higher == len(part) or lower == len(part)))))
    facts = dict(quantity='value_b - value_a within one condition; a is the lower replicate number',
                 metrics=sorted(table.metric.unique().tolist()),
                 depth_matched=all(bool(obj.facts.get('sampling')) for obj in inputs['matrices']))
    (ctx.staging / 'result/replicate_difference').mkdir(parents=True)
    path = write_table(ctx, 'result/replicate_difference/differences.parquet', table, facts, tsv=True)
    write_table(ctx, 'result/replicate_difference/consistency.parquet',
                pd.DataFrame(summary, columns=CONSISTENCY), facts, tsv=True)
    return StepOutput(files={'differences': path}, facts={'differences': facts},
                      stats={'n_pairs': len(table)})
