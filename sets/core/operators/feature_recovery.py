"""Per-feature recovery after a treatment: how far each feature's reading came back toward the untreated level at each
recovery time, a score that ranks the features, and the tails of that ranking.

values: per-feature readings (feature_values: feature_id, sample, condition, metric, value), one metric. For each
feature the reading of a condition is the mean over its samples. With baseline B (the untreated condition), depleted D
(the fully treated condition) and V_t (the reading at recovery time t):

    loss        = B - D
    recovery_t  = (V_t - D) / (B - D)                       Rao 2017: (obs - 6 h obs) / (untreated obs - 6 h obs)
    score       = sum over the ranking times t of (recovery_t - median over the ranked features of recovery_t)
                                                            Rao 2017: the summed difference from the median domain
    fast / slow = score above the (1 - tail) quantile / below the tail quantile (Rao 2017: 95th and 5th percentile)

A feature takes part in the ranking when its baseline, depleted and every ranking-time reading are finite and its loss
is positive (the ratio has no meaning where nothing was lost; those features are counted, not ranked). Values from
different samples are put on one depth only for count readings (value_kind counts): each sample's counts are scaled to
the shallowest sample's contact total (Rao 2017), which needs the matrices. A ratio reading (O/E, a share) is not scaled:
a depth factor cancels in it. The depth ratio of the samples used is reported either way when the matrices are given.

groups: the tail groups with n, the selection statistic named in words, the cuts, and the median baseline, depleted
level, loss and recovery of each group (group_medians). groups_set: the feature intervals of each group (read from the
anchors table that sits beside the values) for a null that moves the group along the genome (association_null).

The operator does not know what the features are or what the groups are compared with."""
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import contact_sum, identity, outputs, read_table, short_of, with_identity, write_table

GROUPS = ('fast', 'slow', 'middle', 'all')
SCORE_COLUMNS = ['feature_id', 'chrom', 'start', 'end', 'baseline', 'depleted', 'loss', 'score', 'rank_fraction', 'group',
                 'n_times', 'not_evaluable']
RECOVERY_COLUMNS = ['feature_id', 'condition', 'baseline', 'depleted', 'loss', 'value', 'recovery', 'median_recovery',
                    'difference', 'ranked']
GROUP_COLUMNS = ['group', 'n', 'n_ranked', 'n_no_loss', 'n_missing', 'tail_fraction', 'rank_conditions', 'selected_by',
                 'score_low', 'score_high', 'median_baseline', 'median_depleted', 'median_loss', 'median_score',
                 'n_min', 'min_n', 'not_evaluable']
MEDIAN_COLUMNS = ['group', 'quantity', 'condition', 'median', 'n']
DEPTH_COLUMNS = ['sample', 'condition', 'contacts', 'scale_factor', 'depth_ratio', 'scaled', 'depth_note']
SET_COLUMNS = ['feature_id', 'chrom', 'start', 'end', 'group']
MIN_FEATURES = 3   # a median and two tails need at least three ranked features (min_n of the operator)


def selection_text(rank_conditions, tail, metric):
    """The statistic that selects the groups, in words (it is the one the groups are then described by)."""
    times = ', '.join(str(c) for c in rank_conditions)
    return (f"score = sum over {times} of (recovery - median recovery of the ranked features), recovery = "
            f"(reading - depleted) / (baseline - depleted) of {metric}; fast = score above the {1 - tail:.4g} quantile, "
            f"slow = score below the {tail:.4g} quantile")


def condition_values(values, samples, scale):
    """{condition: {feature: mean over its samples of the (scaled) reading}} as a frame with one column per condition."""
    frame = values[['feature_id', 'sample', 'condition', 'value']].copy()
    frame['value'] = pd.to_numeric(frame['value'], errors='coerce') * frame['sample'].map(scale).fillna(1.0)
    per_sample = frame.groupby(['feature_id', 'condition'], sort=False)['value'].mean().unstack('condition')
    return per_sample


def contact_totals(inputs, samples):
    """{sample: total raw contacts} of the matrices given, as the cooler's own count; a sample with no matrix is absent."""
    import cooler
    totals = {}
    for obj in inputs.get('matrices') or []:
        total, _ = contact_sum(cooler.Cooler(obj.uri))
        totals[str(obj.facts.get('sample'))] = int(total)
    return {s: totals[s] for s in samples if s in totals}


def anchors_of(path, reference_samples, reference_condition):
    """feature_id -> (chrom, start, end) from the anchors table that sits beside the values table (measure_domains), read at
    the samples of the baseline condition (every sample measures the same fixed positions unless domains are called per
    condition); an empty frame when there is no such table or it has no one-interval coordinates."""
    for name in ('anchors.parquet', 'anchors.tsv'):
        file = Path(path).with_name(name)
        if file.exists():
            anchors = read_table(file)[0]
            break
    else:
        return pd.DataFrame(columns=['feature_id', 'chrom', 'start', 'end'])
    if not {'feature_id', 'chrom1', 'start1', 'end1'} <= set(anchors.columns):
        return pd.DataFrame(columns=['feature_id', 'chrom', 'start', 'end'])
    if 'sample' in anchors and anchors['sample'].isin(reference_samples).any():
        anchors = anchors[anchors['sample'].isin(reference_samples)]
    anchors = anchors.drop_duplicates('feature_id')
    return anchors[['feature_id', 'chrom1', 'start1', 'end1']].set_axis(['feature_id', 'chrom', 'start', 'end'], axis=1)


def check_conditions(have, params):
    asked = [params['reference_condition'], params['treated_condition'], *params['recovery_conditions']]
    if any(c is None for c in asked) or not params['recovery_conditions']:
        raise ValueError('feature_recovery needs reference_condition, treated_condition and at least one recovery condition '
                         '(recovery_conditions); they are given by the caller, never guessed from the condition names')
    missing = [c for c in asked if c not in have]
    if missing:
        raise ValueError(f"feature_recovery: condition {missing} has no reading in the values table (conditions there: "
                         f"{sorted(have)})")
    if len(set(asked)) != len(asked):
        raise ValueError('feature_recovery: the reference, treated and recovery conditions must be different conditions')
    rank = list(params['rank_conditions']) or list(params['recovery_conditions'])
    stray = [c for c in rank if c not in params['recovery_conditions']]
    if stray:
        raise ValueError(f"feature_recovery: rank_conditions {stray} are not among recovery_conditions "
                         f"{list(params['recovery_conditions'])}")
    return rank


def depth_table(values, params, totals):
    """(scale per sample, depth rows): counts are scaled to the shallowest sample's total when value_kind is counts."""
    used = values[values['condition'].isin([params['reference_condition'], params['treated_condition'],
                                            *params['recovery_conditions']])]
    samples = list(dict.fromkeys(used['sample'].astype(str)))
    condition = used.drop_duplicates('sample').assign(sample=lambda t: t['sample'].astype(str)).set_index('sample')['condition']
    kind, mode = params['value_kind'], params['depth_scaling']
    scale = {}
    if kind == 'counts' and mode == 'shallowest':
        missing = [s for s in samples if s not in totals]
        if missing:
            raise ValueError(f"feature_recovery: value_kind counts with depth_scaling shallowest needs the contact total of "
                             f"every sample used; no matrix given for {missing}. Give the matrices, or depth_scaling none "
                             "to read the counts as they are")
    shallow = min(totals.values()) if totals else None
    rows = []
    for s in samples:
        total = totals.get(s)
        factor = shallow / total if (kind == 'counts' and mode == 'shallowest' and total) else 1.0
        scale[s] = factor
        ratio = max(totals.values()) / shallow if totals and shallow else np.nan
        if kind == 'counts' and mode == 'shallowest':
            note = 'counts scaled to the shallowest sample (Rao 2017)'
        elif kind == 'ratio':
            note = 'ratio reading: a depth factor cancels, not applied'
        else:
            note = 'depth_scaling none: the readings are used as given'
        rows.append(dict(sample=s, condition=condition.get(s), contacts=total if total is not None else np.nan,
                         scale_factor=factor, depth_ratio=ratio, scaled=bool(factor != 1.0 or (kind == 'counts' and mode == 'shallowest')),
                         depth_note=note))
    return scale, pd.DataFrame(rows, columns=DEPTH_COLUMNS)


def rank_features(wide, params, rank):
    """(per-feature table, long recovery table, ranked mask, cuts) from the condition means in `wide`."""
    base, dep = wide[params['reference_condition']], wide[params['treated_condition']]
    loss = base - dep
    times = {t: (wide[t] - dep) / loss.where(loss > 0) for t in params['recovery_conditions']}
    finite = np.isfinite(base) & np.isfinite(dep)
    for t in rank:
        finite &= np.isfinite(wide[t])
    ranked = finite & (loss > 0)
    medians = {t: float(times[t][ranked].median()) if ranked.any() else np.nan for t in params['recovery_conditions']}
    score = sum((times[t] - medians[t]) for t in rank).where(ranked)
    return loss, times, medians, score, ranked, finite


def run(ctx, inputs, params):
    obj = inputs['values'][0]
    values = pd.concat([read_table(o.path)[0] for o in inputs['values']], ignore_index=True)
    metrics = list(dict.fromkeys(values['metric'].astype(str))) if 'metric' in values else []
    metric = params['metric'] or (metrics[0] if len(metrics) == 1 else '')
    if metric not in metrics:
        raise ValueError(f"feature_recovery: metric {metric or '(none given)'} is not the one metric of the values table "
                         f"(metrics there: {metrics}); give metric")
    values = values[values['metric'].astype(str).eq(metric)].copy()
    values['sample'] = values['sample'].astype(str)
    rank = check_conditions(set(values['condition']), params)
    tail = float(params['tail_fraction'])
    if not 0 < tail < 0.5:
        raise ValueError(f'feature_recovery: tail_fraction {tail} must lie between 0 and 0.5')
    used_samples = list(dict.fromkeys(values.loc[values['condition'].isin(
        [params['reference_condition'], params['treated_condition'], *params['recovery_conditions']]), 'sample']))
    totals = contact_totals(inputs, used_samples)
    scale, depth = depth_table(values, params, totals)
    wide = condition_values(values, used_samples, scale)
    for c in [params['reference_condition'], params['treated_condition'], *params['recovery_conditions']]:
        if c not in wide:
            wide[c] = np.nan
    loss, times, medians, score, ranked, finite = rank_features(wide, params, rank)
    n_all, n_ranked = int(len(wide)), int(ranked.sum())
    n_no_loss = int((finite & ~(loss > 0)).sum())
    n_missing = n_all - int(finite.sum())
    refs = list(values.loc[values['condition'].eq(params['reference_condition']), 'sample'].drop_duplicates())
    where = anchors_of(obj.path, refs, params['reference_condition']).set_index('feature_id')
    cut_low = cut_high = np.nan
    group = pd.Series('', index=wide.index, dtype=object)
    short = short_of(n_ranked, MIN_FEATURES, 'features', 'a median and two tails')
    if short is None:
        cut_low, cut_high = (float(v) for v in np.quantile(score[ranked], [tail, 1 - tail]))
        group[ranked] = 'middle'
        group[ranked & (score > cut_high)] = 'fast'
        group[ranked & (score < cut_low)] = 'slow'
    rank_fraction = score.rank(pct=True, method='average')
    why = pd.Series('', index=wide.index, dtype=object)
    why[~finite] = 'a reading of the baseline, the depleted condition or a ranking time is missing'
    why[finite & ~(loss > 0)] = 'no loss (baseline is not above the depleted reading): recovery has no meaning'
    scores = pd.DataFrame(dict(feature_id=wide.index.to_numpy(), baseline=wide[params['reference_condition']].to_numpy(),
                               depleted=wide[params['treated_condition']].to_numpy(), loss=loss.to_numpy(),
                               score=score.to_numpy(), rank_fraction=rank_fraction.to_numpy(), group=group.to_numpy(),
                               n_times=len(rank), not_evaluable=why.to_numpy()))
    scores = scores.merge(where.reset_index(), on='feature_id', how='left')[SCORE_COLUMNS]
    recovery = pd.concat([pd.DataFrame(dict(
        feature_id=wide.index.to_numpy(), condition=t, baseline=wide[params['reference_condition']].to_numpy(),
        depleted=wide[params['treated_condition']].to_numpy(), loss=loss.to_numpy(), value=wide[t].to_numpy(),
        recovery=times[t].to_numpy(), median_recovery=medians[t], difference=(times[t] - medians[t]).to_numpy(),
        ranked=ranked.to_numpy())) for t in params['recovery_conditions']], ignore_index=True)[RECOVERY_COLUMNS]
    statistic = selection_text(rank, tail, metric)
    rows, median_rows = [], []
    for name in GROUPS:
        mask = ranked if name == 'all' else (group == name)
        n = int(mask.sum())
        reason = '' if short is None else short['not_evaluable']
        if short is None and name in ('fast', 'slow') and n == 0:
            reason = f'no feature beyond the {name} cut (ties at the cut go to neither tail)'
        row = dict(group=name, n=n, n_ranked=n_ranked, n_no_loss=n_no_loss, n_missing=n_missing, tail_fraction=tail,
                   rank_conditions=', '.join(str(c) for c in rank), selected_by=statistic, score_low=cut_low, score_high=cut_high,
                   median_baseline=float(wide.loc[mask, params['reference_condition']].median()) if n else np.nan,
                   median_depleted=float(wide.loc[mask, params['treated_condition']].median()) if n else np.nan,
                   median_loss=float(loss[mask].median()) if n else np.nan,
                   median_score=float(score[mask].median()) if n else np.nan,
                   n_min=(short or {}).get('n'), min_n=(short or {}).get('min_n'), not_evaluable=reason)
        rows.append(row)
        for quantity, series in (('baseline', wide[params['reference_condition']]), ('depleted', wide[params['treated_condition']]),
                                 ('loss', loss), ('score', score)):
            median_rows.append(dict(group=name, quantity=quantity, condition='', n=n,
                                    median=float(series[mask].median()) if n else np.nan))
        for t in params['recovery_conditions']:
            median_rows.append(dict(group=name, quantity='recovery', condition=t, n=n,
                                    median=float(times[t][mask].median()) if n else np.nan))
    groups = pd.DataFrame(rows, columns=GROUP_COLUMNS)
    medians = pd.DataFrame(median_rows, columns=MEDIAN_COLUMNS)
    in_set = scores[scores['group'].isin(['fast', 'slow', 'middle']) & scores['chrom'].notna()]
    group_set = in_set[SET_COLUMNS].astype({'start': 'int64', 'end': 'int64'}).reset_index(drop=True)
    ident = identity(params, **{})
    out_dir = 'result/feature_recovery/' + (f"depth_seed{params['depth_seed']}/" if params['depth_seed'] is not None else '') \
        + (params['result_key'] or 'recovery')
    meta = dict(parameters=params, metric=metric, source=obj.object_id, rank_conditions=rank, statistic=statistic,
                recovery='(reading at the recovery time - depleted) / (baseline - depleted), condition means',
                depth=('counts scaled to the shallowest sample' if params['value_kind'] == 'counts' and params['depth_scaling'] == 'shallowest'
                       else 'readings not scaled'))
    facts = {name: dict(meta) for name in ('scores', 'recovery', 'groups', 'medians', 'depth', 'groups_set')}
    reference = obj.facts.get('reference')
    if reference:
        facts['groups_set']['reference'] = reference
    files = {}
    for name, frame in (('scores', scores), ('recovery', recovery), ('groups', groups), ('medians', medians), ('depth', depth),
                        ('groups_set', group_set)):
        files[name] = write_table(ctx, f'{out_dir}/{name}.parquet', with_identity(frame, ident), facts[name], tsv=True)
    stats = dict(n_features=n_all, n_ranked=n_ranked, n_no_loss=n_no_loss, n_missing=n_missing,
                 depth_ratio=float(depth['depth_ratio'].iloc[0]) if len(depth) and depth['depth_ratio'].notna().any() else None)
    return outputs(files, facts, stats)
