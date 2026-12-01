"""loop_strength: centre O/E of one fixed loop set on every map, with the loops' local-background readings.

Inputs: maps [{label, path, group}] (cooler URIs at one resolution); loops: a BEDPE file (first six columns; header and
'#' lines skipped); classes (optional): named BEDPE files {class: path}, loop sets read side by side on every map.
Params: chroms, view, weight, flank, center_window, min_distance, max_distance, shift_controls, min_shift, max_shift,
shift_seed, backgrounds, expected_value_col, scaled_total.

Steps:
1. the loops are spelled as the maps spell chromosomes, exact duplicate coordinates kept once, and filtered to cis loops
   on the analysed chromosomes within the distance range;
2. per map: cooltools expected_cis (unsmoothed), O/E pileup at the loops (+-flank), shifted controls, donut and Juicer
   APA P2LL;
3. joint support: a loop counts where its centre_window^2 centre is finite in every map (center_oe_pixel: the same
   aggregate at the single centre pixel, written when center_window > 1, and center_pixel_over_ring: that pixel over
   its 8 neighbours, from which the facts' on_these_data says what the window and the pixel read on these maps);
   each map's center_oe = the
   pileup aggregate over those loops: sum of balanced observed over sum of expected at their centre pixels (Juicer APA
   and coolpup.py --not_ooe sum before dividing), so a loop weighs by its expected count; center_oe_median = median of
   the per-loop centre O/E (a plain mean of the per-loop O/E is not written: a few loops tens of Mb long, with an
   expected near zero, carry it). The donut, shifted-control and centre-over-donut readings aggregate the same way.

4. who called the loops: when the loops table names its callers (a `samples` column, as reference_loops writes), each
   map is flagged self_called when it called any of them, and held out: for every caller other than the map, the
   map's aggregate center_oe and center_over_donut over that caller's loops (same common support), averaged over those callers
   (held_out_center_oe, held_out_center_over_donut). A map that is the only caller is read at its own
   calls (held_out_self_called). Each map's held-out value is over its own choice of callers, so two maps' held-out
   values are over different loops; by_set.tsv gives every map on each caller's loops (one set for every map) beside
   the whole set (loop_set 'all', as the summary). The values add no pileup: they are subsets of values.tsv.

5. classes: the loops of every named class are measured with the loops (the main reading is over all of them); each
   class is read on every map over its loops in the common support, summed as the summary sums (center_oe,
   center_oe_pixel, center_pixel_over_ring, center_over_donut), as by_set.tsv rows; the facts' on_these_data says,
   per map, where each class sits against every loop (below or above by the block interval of center_oe_over_all),
   then the classes' order, and, per class, where the centre pixel is below its neighbours.

6. the share of the whole map (scaled_total, as loop_anchor_pair_contacts): the balanced observed at the same centre
   pixels of the same loops, per pixel, times scaled_total over the map's balanced cis total on the analysed
   chromosomes (scaled_contacts); unlike center_oe it keeps a change of the contact decay.

Outputs: summary.tsv (one row per map: held-out readings when the callers are known, center_over_donut, center_oe,
n_eligible, shifted control and centre over it, donut_oe, apa_p2ll, the medians); values.tsv (per loop
and map, with the summed observed and expected at its centre and donut); pileup.tsv (the O/E window per map over the
jointly finite pixels: value_aggregate = summed observed / summed expected per pixel, value_mean = mean O/E); loops.tsv (the measured loops with their identities and
callers); by_set.tsv (every map on the whole set and on each caller's loops, or with classes on the whole set and each
class; every row with the chromosome-block interval of center_oe, and a caller's or class's center_oe over every loop's
with its interval)."""
import numpy as np
import pandas as pd

from _hic import Timer, arms_view, read_job, write_result
from _loops import (BEDPE, check_window, chroms_of, class_order, distance_filter, feature_ids, joint_pileup, read_bedpe,
                    same_bins, set_intervals, set_reading, spelled, window_criterion)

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
    """Per map: self_called, and its readings over the loops of every other caller, averaged (one row per caller and map)."""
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
    named = job['inputs'].get('classes') or {}
    if named and not isinstance(named, dict):
        raise ValueError('classes takes named files: {class: BEDPE path}')
    if 'all' in named:
        raise ValueError("a class may not be named 'all' (the whole set's row of by_set.tsv)")
    members = {}
    for name, path in named.items():
        part, _, _ = spelled(read_bedpe(path), clr)
        members[str(name)] = part.drop_duplicates(BEDPE)
    if members:
        given = pd.concat([given, *[m[BEDPE] for m in members.values()]], ignore_index=True)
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
        # every map on one set: the whole set (loop_set 'all', the main reading's) and each caller's loops (by_set.tsv,
        # the table the across reading reads; own_calls 1 where the map called the set's loops)
        sets = [pd.DataFrame(dict(loop_set='all', sample=[r['sample'] for r in rows],
                                  condition=[r.get('condition') or '' for r in rows], n_loops=[r['n_eligible'] for r in rows],
                                  center_oe=[r['center_oe'] for r in rows],
                                  center_over_donut=[r.get('center_over_donut', np.nan) for r in rows],
                                  own_calls=[int(r['sample'] in names) for r in rows])),
                pd.DataFrame(dict(loop_set=by.calling_sample, sample=by['sample'], condition=by.condition,
                                  n_loops=by.n_eligible, center_oe=by.center_oe, center_over_donut=by.center_over_donut,
                                  own_calls=by.self_called.astype(int)))]
        pd.concat(sets, ignore_index=True).to_csv(out / 'by_set.tsv', sep='\t', index=False)
        tables['by_set'] = out / 'by_set.tsv'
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
    if members:
        ids = dict(zip(map(tuple, kept[BEDPE].itertuples(index=False, name=None)), kept.feature_id))
        class_ids = {c: [ids[t] for t in map(tuple, m[BEDPE].itertuples(index=False, name=None)) if t in ids]
                     for c, m in members.items()}
        class_rows = []
        for c, fids in class_ids.items():
            for smp, r in set_reading(values, fids).items():
                class_rows.append(dict(loop_set=c, sample=smp, condition=groups.get(smp, ''), n_loops=r['n'],
                                       center_oe=r['center_oe'], center_over_donut=r['center_over_donut'],
                                       center_oe_pixel=r['center_oe_pixel'],
                                       center_pixel_over_ring=r['center_pixel_over_ring'], own_calls=0))
        class_rows = pd.DataFrame(class_rows)
        of = {}
        for c, fids in class_ids.items():
            for f in fids:
                of.setdefault(f, []).append(c)
        values['classes'] = values.feature_id.map(lambda f: ';'.join(of.get(f, [])))     # loop_recovery loop_set=
        facts['classes'] = {c: {'n_given': int(len(members[c])), 'n_measured': int(len(class_ids[c])),
                                'n_eligible': int(class_rows.loc[class_rows.loop_set == c, 'n_loops'].max())
                                if len(class_rows) else 0} for c in members}
        prior = pd.read_csv(tables['by_set'], sep='\t') if 'by_set' in tables else None
        if prior is not None:       # with classes, by_set holds the whole set and the classes; a call without classes
            prior = prior[prior.loop_set == 'all']      # reads each caller's loops
        if prior is None:
            prior = pd.DataFrame(dict(loop_set='all', sample=[r['sample'] for r in rows],
                                      condition=[r.get('condition') or '' for r in rows],
                                      n_loops=[r['n_eligible'] for r in rows], center_oe=[r['center_oe'] for r in rows],
                                      center_over_donut=[r.get('center_over_donut', np.nan) for r in rows], own_calls=0))
        pd.concat([prior, class_rows], ignore_index=True).to_csv(out / 'by_set.tsv', sep='\t', index=False)
        tables['by_set'] = out / 'by_set.tsv'
    if 'by_set' in tables:      # the pixel readings of every set, summed as the summary's
        by_set = pd.read_csv(tables['by_set'], sep='\t')
        if 'center_oe_pixel' not in by_set or by_set.center_oe_pixel.isna().any():
            whole = {r['sample']: r for r in rows}
            for k, r in by_set.iterrows():
                if pd.notna(r.get('center_oe_pixel', np.nan)):
                    continue
                if r.loop_set == 'all':
                    got = whole.get(r['sample'], {})
                else:
                    fids = [f for f, v in (callers or {}).items() if r.loop_set in v]
                    got = set_reading(values, fids).get(r['sample'], {})
                by_set.loc[k, 'center_oe_pixel'] = got.get('center_oe_pixel', np.nan)
                by_set.loc[k, 'center_pixel_over_ring'] = got.get('center_pixel_over_ring', np.nan)
        # each row's chromosome-block interval of center_oe; a caller's or a class's center_oe over every loop's in the
        # same draws (center_oe_over_all, the class line's below / above)
        chrom_of = dict(zip(kept.feature_id, kept.chrom1.astype(str)))
        every_id = list(kept.feature_id)
        ids_of = {'all': every_id}
        for name in by_set.loop_set.unique():
            if name in members:
                ids_of[name] = class_ids[name]
            elif name != 'all':
                ids_of[name] = [f for f, v in (callers or {}).items() if name in v]
        for name, ids in ids_of.items():
            got = set_intervals(values, chrom_of, ids, None if name == 'all' else every_id)
            for k in by_set.index[by_set.loop_set == name]:
                for col, v in got.get(by_set.at[k, 'sample'], {}).items():
                    by_set.loc[k, col] = np.nan if v is None else v
        by_set.to_csv(tables['by_set'], sep='\t', index=False)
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
    by_class = None
    if members:
        b = pd.read_csv(tables['by_set'], sep='\t')
        by_class = b[b.loop_set.isin(list(members))]
    # printed under the main reading of the Result (facts on_these_data); with classes their line comes first, so a
    # reader who stops after the first line has where each class sat
    said = [window_criterion(rows, by_class)]
    if by_class is not None:
        said.insert(0, class_order(by_class, b[b.loop_set == 'all']))
    shifts = facts.get('shifted_controls')
    if shifts and shifts['n_control_windows'] and rows and \
            rows[0].get('n_control_eligible', shifts['n_control_windows']) < 0.5 * shifts['n_control_windows']:
        said.append(f'only {rows[0]["n_control_eligible"]:,} of {shifts["n_control_windows"]:,} shifted copies lie on the '
                    f'chromosomes and are finite in every map: shifts of {shifts["min_shift"]:,}-{shifts["max_shift"]:,} bp '
                    'are long for these chromosomes or loops; center_oe_over_shifted_control is over those copies (set '
                    'min_shift and max_shift to the loops\' scale), and no other reading uses them.')
    if any(said):
        facts['on_these_data'] = [x for x in said if x]
    if facts['n_measured'] and summary.n_eligible.iloc[0] < 0.5 * facts['n_measured']:
        notes.append(f'only {summary.n_eligible.iloc[0]} of {facts["n_measured"]} loops have a centre valid in every '
                     'map; the value is over those loops')
    write_result(job, tables={'summary': out / 'summary.tsv', 'values': out / 'values.tsv',
                              'pileup': out / 'pileup.tsv', 'loops': out / 'loops.tsv', **tables}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
