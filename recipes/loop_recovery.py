"""loop_recovery: how far the loops came back toward the untreated level at each recovery time. Two readings, from one
per-loop table (loop_strength's values.tsv) or one per-sample table (loop_strength's summary.tsv):

Per sample and condition:
    recovered_fraction = (mean of V - mean of D) / (mean of B - mean of D)
with B the reference, D the treated and V a recovery condition, the means of the samples' own values. From a per-loop
table a sample's value is read over the loops with a value in every sample as loop_strength reads center_oe: the
pileup aggregate (summed observed / summed expected) when the table has the sums, else the median (per_sample). One fraction per combination of one sample of each of the three
conditions (combinations.tsv), its range per recovery condition (range.tsv, with the denominator beside the largest
difference between two reference samples), and per sample the fraction of its own value against the condition means
(summary.tsv, for compare).

Per loop, only from a per-loop table: the reading of a condition is the
mean over its samples, then
    loss = B - D;  recovery_t = (V_t - D) / (B - D)
    score = sum over the ranking times of (recovery_t - median over the ranked loops of recovery_t)
A loop is ranked when B, D and every ranking-time reading are finite and the loop moved from B to D the way the
set's mean did (B - D of the sign of the condition means' B - D: a loss when the treatment weakened the set, a gain when
it strengthened it). The loops above the (1 - tail) quantile and below the tail quantile of the score are the upper and
lower tails (scores.tsv, recovery.tsv, groups.tsv).

Per loop, how many came back (shares.tsv): at each recovery time, of the loops that moved the set's way, those with
recovery > 0 (back toward B at all), >= 0.5 (at least half way) and >= 1 (all the way or past), over two denominators:
the loops that moved, and every loop of the set with B, D and V finite (a loop that did not move counts as not back).
Each share has a chromosome-block interval. With B the map before a gain and D after it, recovery > 0 at V is a loop
that lost some of its gain at V.

From a per-loop table with the sums (center_obs, center_exp), range.tsv gives the fraction of the condition means of
center_oe with a chromosome-block interval (_stats.block_interval: chromosomes drawn with replacement, every loop of a
drawn chromosome entering its sums; 1000 draws, seed 0, 95 % percentile).

The shares count loops chosen and read on the same maps (a loop that moved, then whether it came back, both on these
maps): the selection of each loop's own noise stays in them; the selected_on gate does not reach it (the counting of
loops against a no-change floor is to come with the per-loop change). The loops' selection is set against the maps
read as loop_strength does (_selection): a per-loop table's selected_on column (loop_strength's values; with loop_set=,
the class's selected_on_<class>), unknown without one; a per-sample table's count columns (loop_strength's summary),
judged again over the samples read."""
from itertools import combinations, product

import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result
from _loops import BEDPE
from _selection import UNKNOWN, attach, describe, from_summary, join, selection_read, unknown_choice
from _stats import block_interval

# a per-loop ratio and the summed observed / expected it is read from (loop_strength values.tsv)
SUMS = {'center_oe': ('center_obs', 'center_exp')}


def reading_sums(values, name, samples):
    """(per-chromosome sums, sample order, loops) of a reading with its two sums over the loops it can be read at in
    every sample: a frame indexed by chromosome with, per sample, the summed observed and expected. None when the
    table lacks the columns."""
    cols = list(SUMS.get(name) or ())
    if not cols or not set(cols) <= set(values.columns) or 'chrom1' not in values.columns:
        return None
    v = values[['feature_id', 'chrom1', 'sample', *cols]].copy()
    for c in cols:
        v[c] = pd.to_numeric(v[c], errors='coerce')
    ok = v[cols].notna().all(axis=1) & (v[cols[1]] > 0)
    good = v[ok].groupby('feature_id')['sample'].nunique()
    common = good.index[good == len(samples)]
    if not len(common):
        return None
    v = v[v.feature_id.isin(common)]
    table = v.groupby(['chrom1', 'sample'])[cols].sum().unstack('sample').fillna(0.0)
    return np.column_stack([table[(c, smp)].to_numpy(float) for smp in samples for c in cols]), list(table.index), \
        int(len(common))


def reading_fraction(totals, samples, cond_of, ref, treated, v_cond):
    """(draws,) fractions (V - D) / (B - D) of the condition means of the per-sample reading, from (draws, 2 x samples)
    totals: each sample's summed observed, then expected."""
    vals = {}
    for k, smp in enumerate(samples):
        with np.errstate(divide='ignore', invalid='ignore'):
            vals[smp] = totals[:, 2 * k] / totals[:, 2 * k + 1]
    mean = lambda c: np.mean([vals[s] for s in vals if cond_of[s] == c], axis=0)
    b, d, v = mean(ref), mean(treated), mean(v_cond)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(b != d, (v - d) / (b - d), np.nan)


def fraction(v, d, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return float((v - d) / (b - d)) if b != d else np.nan


def per_loop(values, col, ref, treated, recovery, rank, tail, out, sign=1.0):
    """The per-loop recovery score on a long per-loop table; writes scores, recovery, groups and shares; returns (facts,
    notes, the On these data sentence). sign: of the condition means' B - D (the way the set moved)."""
    wide = values.groupby(['feature_id', 'condition'], sort=False)[col].mean().unstack('condition')
    base, dep = wide[ref], wide[treated]
    loss = base - dep
    moved = (loss * (1.0 if sign >= 0 else -1.0)) > 0          # moved from B to D the way the set's mean did
    times = {t: (wide[t] - dep) / loss.where(moved) for t in recovery}
    finite = np.isfinite(base) & np.isfinite(dep)
    for t in rank:
        finite &= np.isfinite(wide[t])
    ranked = finite & moved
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
    why[finite & ~moved] = (f'did not move from {ref} to {treated} the way the set did (the set\'s mean '
                            f'{"fell" if sign >= 0 else "rose"}): recovery has no meaning')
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
    n_no_loss = int((finite & ~moved).sum())
    shares, said = back_shares(wide, coords, times, moved, ref, treated, recovery, sign, out)
    facts = {'n_loops': int(len(wide)), 'n_ranked': n_ranked, 'n_no_loss': n_no_loss, 'n_missing': int((~finite).sum()),
             'median_recovery': medians, 'tail_cuts': [cut_low, cut_high], 'set_moved': 'fell' if sign >= 0 else 'rose',
             'score': ('sum over ' + ', '.join(map(str, rank)) + ' of (recovery - median recovery of the ranked loops)')}
    notes = [f'{n_no_loss} loops did not move from {ref} to {treated} the way the set did and are not ranked'] \
        if n_no_loss else []
    if tail is not None and n_ranked < 3:
        notes.append(f'only {n_ranked} loops are ranked: no tails formed')
    return facts, notes, said


CUTS = (('at all', 0.0, False), ('at least half way', 0.5, True), ('all the way', 1.0, True))


def back_shares(wide, coords, times, moved, ref, treated, recovery, sign, out):
    """shares.tsv: per recovery time and cut, the loops back toward B (recovery > 0, >= 0.5, >= 1) over the loops that
    moved and over every loop with B, D and V finite, each with a chromosome-block interval; and the On these data
    sentence (None without loops that moved)."""
    chrom = coords['chrom1'].reindex(wide.index) if 'chrom1' in coords.columns else pd.Series('all', index=wide.index)
    base, dep = wide[ref], wide[treated]
    rows, parts = [], []
    for t in recovery:
        valid = np.isfinite(base) & np.isfinite(dep) & np.isfinite(wide[t])
        mv = valid & moved
        r = times[t]
        cols = {'set': valid, 'moved': mv}
        for name, cut, closed in CUTS:
            cols[name] = mv & ((r >= cut) if closed else (r > cut))
        per = pd.DataFrame({k: v.astype(float) for k, v in cols.items()}).groupby(chrom.to_numpy()).sum()
        keys = list(cols)
        S = per[keys].to_numpy(float)
        counts = {}
        for name, _, _ in CUTS:
            k = keys.index(name)
            ivm = block_interval(S, lambda T, k=k: T[:, k] / T[:, 1], blocks=list(per.index))
            ivs = block_interval(S, lambda T, k=k: T[:, k] / T[:, 0], blocks=list(per.index))
            n = int(cols[name].sum())
            counts[name] = (n, ivm['estimate'], ivs['estimate'])
            rows.append(dict(recovery_condition=t, back=name, recovery_at_least=cut, n_back=n, n_moved=int(mv.sum()),
                             share_of_moved=ivm['estimate'], share_of_moved_block_low=ivm['low'],
                             share_of_moved_block_high=ivm['high'], n_set=int(valid.sum()), share_of_set=ivs['estimate'],
                             share_of_set_block_low=ivs['low'], share_of_set_block_high=ivs['high'],
                             n_blocks=ivm['n_blocks']))
        if mv.sum():
            way = 'fell' if sign >= 0 else 'rose'
            parts.append(f'at {t}, ' + '; '.join(
                f'{n:,} back toward {ref} {name} ({m:.0%} of those that {way}; {a:.0%} of every loop)'
                for name, (n, m, a) in counts.items()) + f' (of {int(mv.sum()):,} that {way}, {int(valid.sum()):,} in all)')
    pd.DataFrame(rows).to_csv(out / 'shares.tsv', sep='\t', index=False)
    if not parts:
        return rows, None
    way = 'fell' if sign >= 0 else 'rose'
    said = (f'loop by loop, the loops whose strength {way} from {ref} to {treated} as the set\'s did, and how many of them '
            f'came back toward {ref}: ' + '. '.join(parts[:4]) + '. These are three definitions of a loop that came back '
            '(at all counts a move of any size, noise included) over two denominators (the loops that moved, every loop); '
            'they can stand on either side of a half. Give the share in the answer with its definition and its '
            'denominator named, and where two definitions stand on either side of a half, give both.')
    return rows, said


def selection(summary, values, loops, p, facts, notes):
    """The summary with the gate of the loops read (_selection): per loop, the table's selected_on (with loop_set=, its
    class's selected_on_<class>, which carries the class's own selection), unknown without one; per sample, the
    count columns of loop_strength's summary judged again over the samples read, or unknown with what is missing."""
    rows, samples, given = summary.to_dict('records'), list(summary['sample']), p.get('selected_on')
    if loops is not None:
        column = next((c for c in (f'selected_on_{p.get("loop_set")}', 'selected_on') if c in values), None)
        if given not in (None, 'auto'):
            marks, how = {f: join(given) for f in loops}, 'given'
        elif column:
            mark = values.drop_duplicates('feature_id').set_index('feature_id')[column]
            marks, how = {f: mark.get(f) for f in loops}, 'table'
        else:
            marks, how = {f: UNKNOWN for f in loops}, 'unknown'
        attach(rows, marks, samples, facts, notes, how=how)
        return pd.DataFrame(rows)
    of = int(values['n_eligible'].max()) if 'n_eligible' in values else None
    read = selection_read({i: join(given) for i in range(of or 1)}, samples) if given not in (None, 'auto') else \
        from_summary(values, samples)
    if read is None:
        facts['choices'] = {'selected_on': dict(unknown_choice(len(samples), len(samples), 'samples'), means=(
            'the per-sample table does not carry where its loops were selected (loop_strength\'s summary writes '
            'n_selected_high, n_selected_low, n_selected_on_read and n_selected_unknown): give loop_strength\'s values '
            '(per loop, with selected_on), or selected_on='))}
        return summary
    for r in rows:
        r.update(read[r['sample']])
    describe(read, of, facts, notes)
    return pd.DataFrame(rows)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    col = p['value']
    values = pd.read_csv(job['inputs']['values'], sep='\t')
    if col not in values.columns and col in SUMS and set(SUMS[col]) <= set(values.columns):
        o, e = (pd.to_numeric(values[c], errors='coerce') for c in SUMS[col])
        values[col] = (o / e).where(e > 0)          # the loop's own ratio from its sums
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
    loop_set = p.get('loop_set')
    if loop_set:
        if 'classes' not in values.columns:
            raise ValueError(f'loop_set={loop_set!r} reads one class of a loop_strength call with classes=; this table '
                             'has no classes column')
        named = sorted({c for x in values.classes.dropna().astype(str) for c in x.split(';') if c})
        if loop_set not in named:
            raise ValueError(f'loop_set {loop_set!r} is not a class of this table (classes: {named})')
        values = values[values.classes.fillna('').astype(str).str.split(';').map(lambda x: loop_set in x)]
    values = values[values.condition.isin(asked)].copy()
    values[col] = pd.to_numeric(values[col], errors='coerce')
    looped = 'feature_id' in values.columns
    facts = {'value': col, 'reference': ref, 'treated': treated, 'recovery': recovery,
             'input': 'per loop' if looped else 'per sample', 'loop_set': loop_set or 'every loop of the table'}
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
    got = reading_sums(values, col, list(sample_value.index)) if looped and \
        (p.get('per_sample') or 'aggregate') == 'aggregate' else None
    if got is not None:
        # the main reading's chromosome-block interval (center_oe from its sums)
        S, blocks, _ = got
        samples = list(sample_value.index)
        for r in ranges:
            iv = block_interval(S, lambda T, v=r['recovery_condition']: reading_fraction(T, samples, cond_of, ref,
                                                                                          treated, v), blocks=blocks)
            r.update(recovered_fraction_of_means_block_low=iv['low'], recovered_fraction_of_means_block_high=iv['high'],
                     n_blocks=int(iv['n_blocks']))
        facts['interval'] = ('chromosome-block bootstrap: chromosomes drawn with replacement, every loop of a drawn '
                             'chromosome entering its sums, 1000 draws, seed 0, 95 % percentile; none with fewer '
                             'than 3 chromosomes')
    pd.DataFrame(combos).to_csv(out / 'combinations.tsv', sep='\t', index=False)
    pd.DataFrame(ranges).to_csv(out / 'range.tsv', sep='\t', index=False)
    summary = pd.DataFrame([dict(sample=s, condition=cond_of[s], value=float(sample_value[s]),
                                 recovered_fraction=fraction(float(sample_value[s]), mean_d, mean_b))
                            for s in sample_value.index if cond_of[s] in asked])
    summary = selection(summary, values, common.index if looped else None, p, facts, notes)
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    tables = {'summary': out / 'summary.tsv', 'range': out / 'range.tsv', 'combinations': out / 'combinations.tsv'}
    if ranges and ruler and abs(mean_b - mean_d) <= max(ruler):
        notes.append(f'the loss {mean_b - mean_d:.4g} is not larger than the largest difference between two {ref} samples '
                     f'({max(ruler):.4g}); the fraction divides by a number of that size')
    if not ruler:
        notes.append(f'{ref} has one sample: no difference between reference samples to set the loss against')
    if looped:
        f2, n2, said = per_loop(values, col, ref, treated, recovery, rank, tail, out,
                                sign=1.0 if not np.isfinite(mean_b - mean_d) or mean_b >= mean_d else -1.0)
        facts.update(per_loop=f2, rank_conditions=rank, tail_fraction=tail)
        if said:
            facts['on_these_data'] = [said]
        notes += n2
        tables.update(scores=out / 'scores.tsv', recovery=out / 'recovery.tsv', groups=out / 'groups.tsv',
                      shares=out / 'shares.tsv')
    else:
        notes.append('per-sample input: no per-loop recovery (give loop_strength values for it)')
    facts['seconds'] = timer.seconds()
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
