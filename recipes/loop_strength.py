"""loop_strength: centre O/E of one fixed loop set on every map, with the loops' local-background readings.

Inputs: maps [{label, path, group}] (cooler URIs at one resolution); loops: a BEDPE file (first six columns; header and
'#' lines skipped).
Params: chroms, view, weight, flank, center_window, min_distance, max_distance, shift_controls, min_shift, max_shift,
shift_seed, backgrounds, expected_value_col, scaled_total.

Steps:
1. the loops are spelled as the maps spell chromosomes, exact duplicate coordinates kept once, and filtered to cis loops
   on the analysed chromosomes within the distance range;
2. per map: cooltools expected_cis (unsmoothed), O/E pileup at the loops (+-flank), shifted controls, donut and Juicer
   APA P2LL;
3. joint support: a loop counts where its centre_window^2 centre is finite in every map; each map's center_oe = the
   pileup aggregate over those loops: sum of balanced observed over sum of expected at their centre pixels (Juicer APA
   and coolpup.py --not_ooe sum before dividing), so a loop weighs by its expected count; center_oe_median = median of
   the per-loop centre O/E; center_oe_loop_mean = their plain mean (a few loops tens of Mb long, with
   an expected near zero, can carry it). The donut, shifted-control and centre-over-donut readings aggregate the same
   way.

4. who called the loops: when the loops table names its callers (a `samples` column, as reference_loops writes), each
   map is flagged self_called when it called any of them, and held out: for every caller other than the map, the
   map's aggregate center_oe and center_over_donut over that caller's loops (same common support), averaged over those callers
   (held_out_center_oe, held_out_center_over_donut; by_caller.tsv). A map that is the only caller is read at its own
   calls (held_out_self_called). The values add no pileup: they are subsets of values.tsv.

5. the share of the whole map (scaled_total, as loop_anchor_pair_contacts): the balanced observed at the same centre
   pixels of the same loops, per pixel, times scaled_total over the map's balanced cis total on the analysed
   chromosomes (scaled_contacts); unlike center_oe it keeps a change of the contact decay.

Outputs: summary.tsv (one row per map: held-out readings when the callers are known, center_over_donut, center_oe,
n_eligible, shifted control and centre over it, donut_oe, apa_p2ll, the medians and the plain means); values.tsv (per loop
and map, with the summed observed and expected at its centre and donut); pileup.tsv (the O/E window per map over the
jointly finite pixels: value_aggregate = summed observed / summed expected per pixel, value_mean = mean O/E); loops.tsv (the measured loops with their identities and
callers); by_caller.tsv (held out: one row per caller and map)."""
import numpy as np
import pandas as pd

from _hic import Timer, arms_view, read_job, write_result
from _loops import (BEDPE, check_window, chroms_of, distance_filter, feature_ids, joint_pileup, read_bedpe, same_bins,
                    spelled)

import cooler


def callers_of(path, kept, mapping):
    """{feature_id: [caller samples]} from a `samples` column of the loops table (reference_loops: the samples that
    called these exact coordinates), or None when the table does not name its callers."""
    try:
        table = pd.read_csv(path, sep='\t', comment='#', dtype={'chrom1': str, 'chrom2': str})
    except Exception:
        return None
    if 'samples' not in table.columns or not set(BEDPE) <= set(table.columns):
        return None
    table = table.assign(chrom1=table.chrom1.map(lambda c: mapping.get(c, c)), chrom2=table.chrom2.map(lambda c: mapping.get(c, c)))
    keyed = {tuple(r[:6]): str(r[6]) for r in table[BEDPE + ['samples']].itertuples(index=False)}
    out = {}
    for fid, *row in kept[['feature_id'] + BEDPE].itertuples(index=False):
        names = keyed.get(tuple(row), '')
        out[fid] = sorted({x.strip() for x in names.replace(';', ',').split(',') if x.strip() and names != 'nan'})
    return out


def mean_over(values, mask, ids):
    """center_oe and center_over_donut of every map over the loops `ids` (the common support as in the summary), as
    the summary aggregates them: summed observed over summed expected."""
    sub = values[values.feature_id.isin(ids)]
    out = {}
    for s, g in sub.groupby('sample', sort=False):
        g = g.set_index('feature_id')
        ok = mask.reindex(g.index).fillna(False).to_numpy(bool)
        both = g.index.isin(mask.index[mask & mask.attrs['donut']]) if 'donut_oe' in g else np.zeros(len(g), bool)
        e = g.center_exp[ok].sum()
        centre = float(g.center_obs[ok].sum() / e) if ok.any() and e > 0 else np.nan
        ratio = np.nan
        if both.any():
            d = g.donut_obs[both].sum() / g.donut_exp[both].sum()
            ratio = float(g.center_obs[both].sum() / g.center_exp[both].sum() / d) if d > 0 else np.nan
        out[s] = dict(n=int(ok.sum()), center_oe=centre, center_over_donut=ratio)
    return out


def held_out(values, callers, groups):
    """Per map: self_called, and its readings over the loops of every other caller, averaged (by_caller rows)."""
    piv = values.pivot_table(index='feature_id', columns='sample', values='center_oe', aggfunc='first')
    support = piv.notna().all(axis=1)
    if 'donut_oe' in values:
        dpiv = values.pivot_table(index='feature_id', columns='sample', values='donut_oe', aggfunc='first')
        support.attrs['donut'] = (dpiv.reindex(support.index).notna().all(axis=1) & support)
    else:
        support.attrs['donut'] = pd.Series(False, index=support.index)
    names = sorted({c for v in callers.values() for c in v})
    by = []
    for c in names:
        ids = [f for f, v in callers.items() if c in v]
        for s, r in mean_over(values, support, ids).items():
            by.append(dict(calling_sample=c, calling_condition=groups.get(c, ''), sample=s, condition=groups.get(s, ''),
                           n_called=len(ids), n_eligible=r['n'], center_oe=r['center_oe'],
                           center_over_donut=r['center_over_donut'], self_called=s == c))
    by = pd.DataFrame(by, columns=['calling_sample', 'calling_condition', 'sample', 'condition', 'n_called',
                                   'n_eligible', 'center_oe', 'center_over_donut', 'self_called'])
    rows = {}
    for s in values['sample'].unique():
        mine = by[by['sample'] == s]
        others = mine[~mine.self_called]
        use = others if len(others) else mine
        rows[s] = dict(held_out_center_over_donut=float(use.center_over_donut.mean()) if len(use) else np.nan,
                       held_out_center_oe=float(use.center_oe.mean()) if len(use) else np.nan,
                       held_out_callers=';'.join(use.calling_sample), held_out_self_called=bool(len(use) and not len(others)),
                       self_called=s in names)
    return by, rows, names


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    maps = job['inputs']['maps']
    size = same_bins(maps)
    clr = cooler.Cooler(maps[0]['path'])
    chroms = chroms_of(clr, p['chroms'])
    check_window(int(p['flank']), size, int(p['center_window']))
    given = read_bedpe(job['inputs']['loops'])
    loops, n_unknown, mapping = spelled(given, clr)
    n_rows = len(loops)
    loops = loops.drop_duplicates(BEDPE).reset_index(drop=True)
    kept, filt = distance_filter(loops, size, chroms, p.get('min_distance'), p.get('max_distance'))
    kept['feature_id'] = feature_ids(kept)
    arms = None
    if p['view'] == 'arms':
        arms = arms_view(clr, job['references'].get('arms'), chroms, 'arms')
    backgrounds = set(p.get('backgrounds') or [])
    unknown = backgrounds - {'donut', 'p2ll'}
    if unknown:
        raise ValueError(f'backgrounds: unknown {sorted(unknown)}; choose from donut, p2ll')
    q = dict(chroms=chroms, weight=p['weight'], flank=int(p['flank']), center_window=int(p['center_window']),
             min_diag=None, expected_value_col=p['expected_value_col'], shift_controls=int(p['shift_controls']),
             min_shift=int(p['min_shift']), max_shift=int(p['max_shift']), shift_seed=int(p['shift_seed']),
             donut='donut' in backgrounds, p2ll='p2ll' in backgrounds,
             scaled_total=float(p['scaled_total']) if p.get('scaled_total') else None)
    if not len(kept):
        raise ValueError(f'no loop left to measure: {filt}')
    rows, values, cells, facts = joint_pileup(maps, kept, q, nproc=int(job.get('nproc', 1)), arms=arms)
    groups = {m['label']: m.get('group') or '' for m in maps}
    callers = callers_of(job['inputs']['loops'], kept, mapping)
    notes = []
    tables = {}
    if callers and any(callers.values()):
        by, extra, names = held_out(values, callers, groups)
        rows = [{**{k: v for k, v in extra[r['sample']].items()}, **r} for r in rows]
        by.to_csv(out / 'by_caller.tsv', sep='\t', index=False)
        tables['by_caller'] = out / 'by_caller.tsv'
        kept['callers'] = [';'.join(callers.get(f, [])) for f in kept.feature_id]
        conds = sorted({groups.get(c) or 'not among the maps' for c in names})
        facts['called_by'] = {'samples': {c: int(sum(c in v for v in callers.values())) for c in names},
                              'conditions': conds, 'n_loops_without_caller': int(sum(not v for v in callers.values()))}
        mine = [s for s in groups if s in names]
        notes.append(f'the loops were called on {", ".join(names)} ({", ".join(conds)}): '
                     + (f'{", ".join(mine)} {"reads its" if len(mine) == 1 else "read their"} own calls '
                        '(self_called) and ' + ('is' if len(mine) == 1 else 'are') + ' favoured there; ' if mine else '')
                     + ('held_out_* score each map on loops called by another sample' if len(names) > 1 else
                        f'with one caller, held_out_* of {names[0]} are its own calls (held_out_self_called)')
                     + ('' if len(conds) > 1 else '; for a set no condition chose alone, measure reference_loops '
                        'set=union too'))
    else:
        facts['called_by'] = 'not named in the loops table (no samples column)'
        notes.append('who called these loops is not in the table: if they are one condition\'s calls, that condition is '
                     'favoured; give reference_loops\' table (it names the callers) for held-out readings')
    summary = pd.DataFrame(rows)
    # how many of the given loops the readings are over: given (spelled, distinct), measured (cis, analysed
    # chromosomes, distance range), eligible (centre finite in every map)
    summary['n_loops_given'] = int(len(loops))
    summary['n_loops_left_out'] = int(len(loops)) - summary['n_eligible']
    lead = [c for c in ('sample', 'condition', 'held_out_center_over_donut', 'held_out_center_oe', 'center_over_donut',
                        'center_over_donut_median', 'center_oe', 'center_oe_median') if c in summary.columns]
    summary = summary[lead + [c for c in summary.columns if c not in lead]]
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    values.to_csv(out / 'values.tsv', sep='\t', index=False)
    cells.to_csv(out / 'pileup.tsv', sep='\t', index=False)
    kept[['feature_id'] + BEDPE + (['callers'] if 'callers' in kept else [])].to_csv(out / 'loops.tsv', sep='\t', index=False)
    facts.update(filt)
    facts.update({'chroms': chroms, 'view': p['view'], 'n_rows_read': int(len(given)),
                  'n_rows_on_unknown_chromosome': n_unknown, 'n_duplicate_coordinates': int(n_rows - len(loops)),
                  'chromosome_names': {k: v for k, v in mapping.items() if k != v} or 'as given',
                  'seconds': timer.seconds()})
    if 'donut' in backgrounds and facts.get('donut_kernel') is None:
        notes.append(f'no HiCCUPS donut at {size} bp bins (cooltools recommends kernels for 4-28 kb bins only, and the '
                     f'donut must fit in the +-{p["flank"]} bp window); donut columns are missing')
    order = summary.sort_values('center_oe')['sample'].tolist()
    if len(summary) > 1 and order != summary.sort_values('center_oe_loop_mean')['sample'].tolist():
        piv = values.pivot_table(index='feature_id', columns='sample', values='center_oe', aggfunc='first').dropna()
        top = piv.max(axis=1).sort_values(ascending=False).head(max(1, len(piv) // 100)).index
        span = kept.set_index('feature_id').loc[top]
        length = ((span.start2 + span.end2 - span.start1 - span.end1) / 2).median()
        notes.append('the plain mean of per-loop centre O/E (center_oe_loop_mean) orders the maps differently from '
                     f'the aggregate center_oe: its top 1 % of loops ({len(top)}, median length {length / 1e6:.1f} Mb, '
                     f'centre O/E up to {piv.max().max():.0f}) carry it; center_oe and center_oe_median weigh them by '
                     'their expected count or not at all')
    if facts['n_measured'] and summary.n_eligible.iloc[0] < 0.5 * facts['n_measured']:
        notes.append(f'only {summary.n_eligible.iloc[0]} of {facts["n_measured"]} loops have a centre valid in every '
                     'map; the value is over those loops')
    write_result(job, tables={'summary': out / 'summary.tsv', 'values': out / 'values.tsv',
                              'pileup': out / 'pileup.tsv', 'loops': out / 'loops.tsv', **tables}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
