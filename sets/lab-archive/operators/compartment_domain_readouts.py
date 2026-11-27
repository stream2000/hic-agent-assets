"""One computation: equal-weight class summaries on joint fixed-domain support, each sample's own class distribution, and
Mann-Whitney tests between adjacent classes."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from ._common import one, outputs, read_table, write_table
from .compartment_reference_classes import CLASSES

ANNOTATIONS = CLASSES + ('Perturbated', 'ambiguous')
ADJACENT = tuple(zip(CLASSES[:-1], CLASSES[1:]))   # StrongA-WeakA, WeakA-WeakB, WeakB-StrongB
ALTERNATIVES = ('two-sided', 'less', 'greater')


def summarise(grid):
    samples = grid[['sample','condition']].drop_duplicates()
    rows = []
    for s in samples.itertuples(index=False):
        for label in ANNOTATIONS:
            part = grid.loc[grid['sample'].eq(s.sample) & grid.annotation.eq(label)]
            used = part.loc[part.common_support]
            rows.append(dict(sample=s.sample, condition=s.condition, annotation=label,
                metric=json.dumps([grid.metric.iloc[0] if len(grid) else 'measurement', label], separators=(',', ':')),
                value=float(used.value.mean()), n_features=len(part), n_eligible=int(np.isfinite(part.value).sum()),
                n_common=len(used), common_feature_ids=json.dumps(sorted(used.feature_id)),
                mean_difference=float(used.difference.mean())))
    return pd.DataFrame(rows)


def distribution(grid):
    """Each sample's values in each annotation class, on that sample's own finite domains (not the domains finite in
    every sample): n, mean, median, quartiles, extremes, standard deviation."""
    metric = grid.metric.iloc[0] if len(grid) else 'measurement'
    rows = []
    for s in grid[['sample', 'condition']].drop_duplicates().itertuples(index=False):
        for label in ANNOTATIONS:
            part = grid.loc[grid['sample'].eq(s.sample) & grid.annotation.eq(label)]
            v = part.value.to_numpy(float)
            v = v[np.isfinite(v)]
            q = np.quantile(v, [0.25, 0.5, 0.75]) if len(v) else [np.nan] * 3
            rows.append(dict(sample=s.sample, condition=s.condition, annotation=label, metric=metric,
                             n_domains=len(part), n=len(v), mean=float(v.mean()) if len(v) else np.nan,
                             median=float(q[1]), q25=float(q[0]), q75=float(q[2]),
                             min=float(v.min()) if len(v) else np.nan, max=float(v.max()) if len(v) else np.nan,
                             sd=float(v.std(ddof=1)) if len(v) > 1 else np.nan))
    return pd.DataFrame(rows)


def adjacent_tests(grid, alternative='two-sided'):
    """Mann-Whitney U (scipy.stats.mannwhitneyu, its defaults: continuity correction, exact or asymptotic by size and
    ties) between adjacent classes StrongA-WeakA, WeakA-WeakB, WeakB-StrongB, per sample on its own finite domains.
    A domain belongs to one class, so the two groups are independent. Descriptive: the domains of a class are neighbours
    in one genome and not independent draws."""
    if alternative not in ALTERNATIVES:
        raise ValueError(f'alternative must be one of {ALTERNATIVES}')
    metric = grid.metric.iloc[0] if len(grid) else 'measurement'
    rows = []
    for s in grid[['sample', 'condition']].drop_duplicates().itertuples(index=False):
        own = grid.loc[grid['sample'].eq(s.sample)]
        for a, b in ADJACENT:
            x = own.loc[own.annotation.eq(a), 'value'].to_numpy(float)
            y = own.loc[own.annotation.eq(b), 'value'].to_numpy(float)
            x, y = x[np.isfinite(x)], y[np.isfinite(y)]
            row = dict(sample=s.sample, condition=s.condition, metric=metric, class_a=a, class_b=b, n_a=len(x), n_b=len(y),
                       median_a=float(np.median(x)) if len(x) else np.nan, median_b=float(np.median(y)) if len(y) else np.nan,
                       alternative=alternative, U=np.nan, p_value=np.nan, rank_biserial=np.nan, not_evaluable='')
            row['median_difference'] = row['median_a'] - row['median_b']
            if len(x) and len(y):
                u, p = stats.mannwhitneyu(x, y, alternative=alternative)
                row.update(U=float(u), p_value=float(p), rank_biserial=float(2 * u / (len(x) * len(y)) - 1))
            else:
                row['not_evaluable'] = 'a class has no finite domain'
            rows.append(row)
    return pd.DataFrame(rows)


def run(ctx, inputs, params):
    obj = one(inputs, 'changes')
    grid = read_table(obj.path)[0]
    summary = summarise(grid)
    where = 'result/compartment_domain_readouts/' + params['result_key']
    (ctx.staging / where).mkdir(parents=True)
    meta = dict(obj.facts)
    return outputs({'summary': write_table(ctx, where + '/summary.parquet', summary, obj.facts, tsv=True),
                    'distribution': write_table(ctx, where + '/distribution.parquet', distribution(grid), meta, tsv=True),
                    'tests': write_table(ctx, where + '/adjacent_tests.parquet', adjacent_tests(grid, params['alternative']),
                                         dict(meta, test='scipy.stats.mannwhitneyu, adjacent classes'), tsv=True)},
                   {'summary': dict(obj.facts), 'distribution': meta, 'tests': meta})
