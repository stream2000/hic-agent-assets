"""loop_recovery: how far the loops came back toward the untreated level at each recovery time. Two readings, from one
per-loop table (loop_strength's values.tsv) or one per-sample table (loop_strength's summary.tsv):

Per sample and condition (old loop_recovery: recovery_range operator):
    recovered_fraction = (mean of V - mean of D) / (mean of B - mean of D)
with B the reference, D the treated and V a recovery condition, the means of the samples' own values. From a per-loop
table a sample's value is read over the loops with a value in every sample as loop_strength reads center_oe: the
pileup aggregate (summed observed / summed expected) when the table has the sums, else the median (per_sample). One fraction per combination of one sample of each of the three
conditions (combinations.tsv), its range per recovery condition (range.tsv, with the denominator beside the largest
difference between two reference samples), and per sample the fraction of its own value against the condition means
(summary.tsv, for compare).

Per loop (old feature_recovery operator; Rao et al. 2017), only from a per-loop table: the reading of a condition is the
mean over its samples, then
    loss = B - D;  recovery_t = (V_t - D) / (B - D)
    score = sum over the ranking times of (recovery_t - median over the ranked loops of recovery_t)
A loop is ranked when B, D and every ranking-time reading are finite and the loss is positive. The loops above the
(1 - tail) quantile and below the tail quantile of the score are the upper and lower tails (scores.tsv, recovery.tsv,
groups.tsv)."""
from itertools import combinations, product

import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result
from _loops import BEDPE

# a per-loop ratio and the summed observed / expected it is read from (loop_strength values.tsv)
SUMS = {'center_oe': ('center_obs', 'center_exp'), 'donut_oe': ('donut_obs', 'donut_exp')}


def fraction(v, d, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return float((v - d) / (b - d)) if b != d else np.nan


def per_loop(values, col, ref, treated, recovery, rank, tail, out):
    """The old feature_recovery on a long per-loop table; writes scores, recovery and groups; returns (facts, notes)."""
    wide = values.groupby(['feature_id', 'condition'], sort=False)[col].mean().unstack('condition')
    base, dep = wide[ref], wide[treated]
    loss = base - dep
    times = {t: (wide[t] - dep) / loss.where(loss > 0) for t in recovery}
    finite = np.isfinite(base) & np.isfinite(dep)
    for t in rank:
        finite &= np.isfinite(wide[t])
    ranked = finite & (loss > 0)
    n_ranked = int(ranked.sum())
    medians = {t: float(times[t][ranked].median()) if n_ranked else np.nan for t in recovery}
    score = sum((times[t] - medians[t]) for t in rank).where(ranked)
    group = pd.Series('', index=wide.index, dtype=object)
    cut_low = cut_high = np.nan
    if tail is not None and n_ranked >= 3:
        cut_low, cut_high = (float(v) for v in np.quantile(score[ranked], [float(tail), 1 - float(tail)]))
        group[ranked] = 'middle'
        group[ranked & (score > cut_high)] = 'upper_tail'
        group[ranked & (score < cut_low)] = 'lower_tail'
    why = pd.Series('', index=wide.index, dtype=object)
    why[~finite] = 'a reading of the reference, the treated condition or a ranking time is missing'
    why[finite & ~(loss > 0)] = 'no loss (reference not above treated): recovery has no meaning'
    coords = values.drop_duplicates('feature_id').set_index('feature_id')
    coords = coords[[c for c in BEDPE if c in coords.columns]]
    scores = pd.DataFrame(dict(feature_id=wide.index, reference_value=base.to_numpy(), treated_value=dep.to_numpy(),
                               loss=loss.to_numpy(), score=score.to_numpy(),
                               rank_fraction=score.rank(pct=True, method='average').to_numpy(), group=group.to_numpy(),
                               not_evaluable=why.to_numpy())).join(coords, on='feature_id')
    scores = scores[[*coords.columns, 'feature_id', 'reference_value', 'treated_value', 'loss', 'score', 'rank_fraction',
                     'group', 'not_evaluable']]
    scores.to_csv(out / 'scores.tsv', sep='\t', index=False)
    rec = pd.concat([pd.DataFrame(dict(feature_id=wide.index, condition=t, value=wide[t].to_numpy(),
                                       recovery=times[t].to_numpy(), median_recovery=medians[t],
                                       difference=(times[t] - medians[t]).to_numpy(), ranked=ranked.to_numpy()))
                     for t in recovery], ignore_index=True)
    rec.to_csv(out / 'recovery.tsv', sep='\t', index=False)
    groups = []
    for name in ('upper_tail', 'lower_tail', 'middle', 'all'):
        mask = ranked if name == 'all' else (group == name)
        n = int(mask.sum())
        med = (lambda s: float(s[mask].median()) if n else np.nan)
        groups.append(dict(group=name, n=n, tail_fraction=tail, score_low=cut_low, score_high=cut_high,
                           median_reference=med(base), median_treated=med(dep), median_loss=med(loss),
                           median_score=med(score), **{f'median_recovery_{t}': med(times[t]) for t in recovery}))
    pd.DataFrame(groups).to_csv(out / 'groups.tsv', sep='\t', index=False)
    n_no_loss = int((finite & ~(loss > 0)).sum())
    facts = {'n_loops': int(len(wide)), 'n_ranked': n_ranked, 'n_no_loss': n_no_loss, 'n_missing': int((~finite).sum()),
             'median_recovery': medians, 'tail_cuts': [cut_low, cut_high],
             'score': ('sum over ' + ', '.join(map(str, rank)) + ' of (recovery - median recovery of the ranked loops)')}
    notes = [f'{n_no_loss} loops lost nothing between {ref} and {treated} and are not ranked'] if n_no_loss else []
    if tail is not None and n_ranked < 3:
        notes.append(f'only {n_ranked} loops are ranked: no tails formed')
    return facts, notes


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    col = p['value']
    values = pd.read_csv(job['inputs']['values'], sep='\t')
    need = {'sample', 'condition', col}
    if not need <= set(values.columns):
        raise ValueError(f'the values table needs columns {sorted(need)} (it has {list(values.columns)}); give '
                         "loop_strength's values (per loop) or its summary (per sample)")
    ref, treated, recovery = p.get('reference'), p.get('treated'), list(p.get('recovery') or [])
    if ref is None or treated is None or not recovery:
        raise ValueError('loop_recovery needs reference=, treated= and recovery= (conditions in time order); they are '
                         f'given by the caller, never guessed from names (conditions here: {sorted(values.condition.unique())})')
    asked = [ref, treated, *recovery]
    missing = [c for c in asked if c not in set(values.condition)]
    if missing:
        raise ValueError(f'conditions {missing} have no values (conditions here: {sorted(values.condition.unique())})')
    if len(set(asked)) != len(asked):
        raise ValueError('reference, treated and recovery conditions must be different conditions')
    rank = list(p.get('rank_conditions') or recovery)
    stray = [c for c in rank if c not in recovery]
    if stray:
        raise ValueError(f'rank_conditions {stray} are not among the recovery conditions {recovery}')
    tail = p.get('tail_fraction')
    if tail is not None and not 0 < float(tail) < 0.5:
        raise ValueError(f'tail_fraction {tail} must lie between 0 and 0.5')
    values = values[values.condition.isin(asked)].copy()
    values[col] = pd.to_numeric(values[col], errors='coerce')
    looped = 'feature_id' in values.columns
    facts = {'value': col, 'reference': ref, 'treated': treated, 'recovery': recovery,
             'input': 'per loop' if looped else 'per sample'}
    notes = []
    # per-sample value over the loops with a value in every sample: the pileup aggregate (summed observed / summed
    # expected, as loop_strength's center_oe) when the table carries the value's two sums, else the median
    if looped:
        wide = values.pivot_table(index='feature_id', columns='sample', values=col, aggfunc='mean')
        common = wide.dropna()
        if not len(common):
            raise ValueError(f'no loop has a {col} value in every sample')
        how = p.get('per_sample') or 'aggregate'
        sums = SUMS.get(col)
        if how not in ('aggregate', 'median', 'mean'):
            raise ValueError(f'per_sample is aggregate, median or mean, got {how!r}')
        if how == 'aggregate' and not (sums and set(sums) <= set(values.columns)):
            how = 'median'
            notes.append(f'{col} has no observed and expected sums in the table: the per-sample value is the median '
                         'over the common loops')
        if how == 'aggregate':
            ob = values.pivot_table(index='feature_id', columns='sample', values=sums[0], aggfunc='sum').loc[common.index]
            ex = values.pivot_table(index='feature_id', columns='sample', values=sums[1], aggfunc='sum').loc[common.index]
            sample_value = ob.sum() / ex.sum()
        else:
            sample_value = common.median() if how == 'median' else common.mean()
        facts['n_common_loops'] = int(len(common))
        facts['per_sample'] = (f'{how}: ' + {'aggregate': f'sum of {sums[0]} / sum of {sums[1]} over the common loops '
                                                         '(loop_strength center_oe)' if sums else '',
                                             'median': 'median over the common loops',
                                             'mean': 'plain mean over the common loops (the former reading)'}[how])
    else:
        sample_value = values.groupby('sample', sort=False)[col].mean()
    cond_of = values.drop_duplicates('sample').set_index('sample').condition
    by_cond = {c: sample_value[[s for s in sample_value.index if cond_of[s] == c]].dropna() for c in asked}
    mean_b, mean_d = float(by_cond[ref].mean()), float(by_cond[treated].mean())
    ruler = [abs(x - y) for x, y in combinations(by_cond[ref].to_numpy(float), 2)]
    combos, ranges = [], []
    for v_cond in recovery:
        rows = []
        for (bs, b), (ds, d), (vs, v) in product(by_cond[ref].items(), by_cond[treated].items(), by_cond[v_cond].items()):
            rows.append(dict(recovery_condition=v_cond, reference_sample=bs, treated_sample=ds, recovery_sample=vs,
                             reference_value=b, treated_value=d, recovery_value=v, recovered_fraction=fraction(v, d, b)))
        combos += rows
        f = np.array([r['recovered_fraction'] for r in rows], float)
        f = f[np.isfinite(f)]
        ranges.append(dict(reference_condition=ref, treated_condition=treated, recovery_condition=v_cond,
                           n_combinations=int(len(f)), recovered_fraction_min=float(f.min()) if len(f) else np.nan,
                           recovered_fraction_max=float(f.max()) if len(f) else np.nan,
                           recovered_fraction_of_means=fraction(float(by_cond[v_cond].mean()), mean_d, mean_b),
                           denominator=mean_b - mean_d, reference_pair_max=max(ruler) if ruler else np.nan,
                           n_reference_pairs=len(ruler)))
    pd.DataFrame(combos).to_csv(out / 'combinations.tsv', sep='\t', index=False)
    pd.DataFrame(ranges).to_csv(out / 'range.tsv', sep='\t', index=False)
    summary = pd.DataFrame([dict(sample=s, condition=cond_of[s], value=float(sample_value[s]),
                                 recovered_fraction=fraction(float(sample_value[s]), mean_d, mean_b))
                            for s in sample_value.index if cond_of[s] in asked])
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    tables = {'summary': out / 'summary.tsv', 'range': out / 'range.tsv', 'combinations': out / 'combinations.tsv'}
    if ranges and ruler and abs(mean_b - mean_d) <= max(ruler):
        notes.append(f'the loss {mean_b - mean_d:.4g} is not larger than the largest difference between two {ref} samples '
                     f'({max(ruler):.4g}); the fraction divides by a number of that size')
    if not ruler:
        notes.append(f'{ref} has one sample: no difference between reference samples to set the loss against')
    if looped:
        f2, n2 = per_loop(values, col, ref, treated, recovery, rank, tail, out)
        facts.update(per_loop=f2, rank_conditions=rank, tail_fraction=tail)
        notes += n2
        tables.update(scores=out / 'scores.tsv', recovery=out / 'recovery.tsv', groups=out / 'groups.tsv')
    else:
        notes.append('per-sample input: no per-loop recovery (give loop_strength values for it)')
    facts['seconds'] = timer.seconds()
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
