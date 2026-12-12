"""loop_strength: centre O/E of one fixed loop set on every map, with the readings beside it.

Inputs: maps [{label, path, group}] (cooler URIs at one resolution); loops: a BEDPE file (first six columns; header and
'#' lines skipped); classes (optional): named BEDPE files {class: path}, loop sets read side by side on every map.
Params: chroms, view, weight, flank, center_window, min_distance, max_distance, expected_value_col, scaled_total,
selected_on.

Steps:
1. the loops are spelled as the maps spell chromosomes, exact duplicate coordinates kept once, and filtered to cis loops
   on the analysed chromosomes within the distance range (no lower limit by default: a loop too near the diagonal has
   no finite centre and leaves through the common support);
2. per map: cooltools expected_cis (unsmoothed), O/E pileup at the loops (+-flank) and Juicer APA P2LL on the loops at
   least 30 bins apart;
3. joint support: a loop counts where its centre_window^2 centre is finite in every map; each map's center_oe = the
   pileup aggregate over those loops: sum of balanced observed over sum of expected at their centre pixels (Juicer APA;
   coolpup.py 0.9.5 with --expected and 1.1.0 with --not_ooe sum before dividing; 1.1.0's default divides each window
   first), so a loop weighs by its expected count and a long loop with an expected near zero cannot carry it;
   center_oe_median = median of the per-loop centre O/E; center_over_donut = center_oe over the donut's summed O
   / summed E at the same loops (_loops.donut_size: up to 28 kb bins). center_oe_ge30bins: the same aggregate over the loops whose
   anchor midpoints are at least 30 bins apart (rounded; the loops Juicer APA -n 30 reads, and apa_p2ll's).
4. who called the loops: when the loops table names its callers (a `samples` column, as reference_loops writes), every
   map is read on each caller's loops (by_set.tsv, the across reading; own_calls 1 where the map is the caller).
5. classes: the loops of every named class are measured with the loops (the main reading is over all of them); each
   class is read on every map over its loops in the common support, summed as the summary sums, as by_set.tsv rows;
   the facts' on_these_data says, per map, where each class sits against every loop (below or above by the block
   interval of center_oe_over_all), then the classes' order.
6. the share of the whole map (scaled_total, as loop_anchor_pair_contacts): the balanced observed at the same centre
   pixels of the same loops, per pixel, times scaled_total over the map's balanced cis total beyond the diagonal mask on the analysed
   chromosomes (scaled_contacts); unlike center_oe it keeps a change of the contact decay.
7. selected_on (_selection): which maps each loop was selected on (selected_on=, else the loops table's selected_on
   column, unknown without one; a loop only in classes takes its classes'), set against the maps read: per map the
   loops selected on it high and low, and whether the read maps were selected alike (selected_on_read_mixed, the
   definition's problem). A class's loops carry the whole set's selection and the class file's (object_change writes
   it): each by_set row is judged on its own set, and n_classes_selected_mixed counts per map the classes mixed there.

Outputs: summary.tsv (one row per map); values.tsv (per loop and map, with the summed observed and expected at its
centre, its selected_on and with classes selected_on_<class>); pileup.tsv (the O/E window per map over the jointly finite pixels: value_aggregate =
summed observed / summed expected per pixel, value_mean = mean O/E); loops.tsv (the measured loops with their
identities, callers and selected_on); by_set.tsv (every map on the whole set and on each caller's loops, or with
classes on the whole set and each class; every row with the chromosome-block interval of center_oe, and a caller's or
class's center_oe over every loop's with its interval)."""
import numpy as np
import pandas as pd

from _hic import Timer, arms_view, read_job, write_result
from _loops import (BEDPE, apa_apart, by_set_strength_directions, chroms_of, flank_of, class_order,
                    distance_filter, feature_ids, joint_pileup, read_bedpe, same_bins, selection_shares_text,
                    set_intervals, set_reading, spelled)
from _selection import attach, clean_maps, clean_said, join, parse, same_map, selected_on_of, selection_read

import cooler



def callers_of(path, kept, mapping):
    """{feature_id: [caller samples]} from a `samples` column of the loops table (reference_loops: the samples that
    called these exact coordinates), or None when the table does not name its callers."""
    try:
        table = pd.read_csv(path, sep='\t', comment='#', dtype={'chrom1': str, 'chrom2': str})
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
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


def whole_rows(rows, own=None):
    """The whole set's by_set rows (loop_set all, as the summary)."""
    return pd.DataFrame(dict(loop_set='all', set_kind='all', caller_condition='', sample=[r['sample'] for r in rows],
                             condition=[r.get('condition') or '' for r in rows], n_loops=[r['n_eligible'] for r in rows],
                             center_oe=[r['center_oe'] for r in rows],
                             own_calls=[int(r['sample'] in (own or ())) for r in rows]))


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    maps = job['inputs']['maps']
    size = same_bins(maps)
    clr = cooler.Cooler(maps[0]['path'])
    chroms = chroms_of(clr, p['chroms'])
    choice = {}
    flank = flank_of(p['flank'], size, int(p['center_window']), choice)
    given = read_bedpe(job['inputs']['loops']).assign(_in_loops=True)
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
        given = pd.concat([given, *[m[BEDPE].assign(_in_loops=False) for m in members.values()]], ignore_index=True)
    loops, n_unknown, mapping = spelled(given, clr)
    n_rows = len(loops)
    loops = loops.drop_duplicates(BEDPE).reset_index(drop=True)
    kept, filt = distance_filter(loops, size, chroms, p.get('min_distance'), p.get('max_distance'))
    kept['feature_id'] = feature_ids(kept)
    arms = None
    if p['view'] == 'arms':
        arms = arms_view(clr, job['references'].get('arms'), chroms, 'arms')
    q = dict(chroms=chroms, weight=p['weight'], flank=flank, center_window=int(p['center_window']),
             min_diag=None, expected_value_col=p['expected_value_col'], p2ll=True,
             scaled_total=float(p['scaled_total']) if p.get('scaled_total') else None, center_pixel=False,
             donut_size=p.get('donut_size'))
    if not len(kept):
        raise ValueError(f'no loop left to measure: {filt}')
    rows, values, cells, facts = joint_pileup(maps, kept, q, nproc=int(job.get('nproc', 1)), arms=arms)
    groups = {m['label']: m.get('group') or '' for m in maps}
    # Juicer APA's loop set (-n 30) in the common support: center_oe there, beside the whole set's
    apart = dict(zip(kept.feature_id, apa_apart(kept, size)))
    for smp, r in set_reading(values, [f for f, a in apart.items() if a]).items():
        row = next(x for x in rows if x['sample'] == smp)
        row['center_oe_ge30bins'], row['n_ge30bins'] = r['center_oe'], r['n']
    # selection: the whole set's from the loops table (a loop only in classes: its classes'), each class's with it
    labels, notes = [m['label'] for m in maps], []
    marks, how = selected_on_of([job['inputs']['loops']], kept, BEDPE, p.get('selected_on'), mapping)
    marks = dict(zip(kept.feature_id, marks))
    in_class = {str(c): dict(zip(kept.feature_id, selected_on_of([path], kept, BEDPE, None, mapping)[0]))
                for c, path in named.items()}
    fid_of = dict(zip(map(tuple, kept[BEDPE].itertuples(index=False, name=None)), kept.feature_id))
    class_ids = {c: [fid_of[t] for t in map(tuple, m[BEDPE].itertuples(index=False, name=None)) if t in fid_of]
                 for c, m in members.items()}
    for f in kept.feature_id[~kept._in_loops.astype(bool)]:
        marks[f] = join(*[in_class[c][f] for c, fids in class_ids.items() if f in fids])
    class_marks = {c: {f: join(marks[f], in_class[c][f]) for f in fids} for c, fids in class_ids.items()}
    values['selected_on'] = values.feature_id.map(marks)
    for c, got in class_marks.items():            # loop_recovery loop_set=<class> reads its class's selection
        values[f'selected_on_{c}'] = values.feature_id.map(got)
    kept['selected_on'] = kept.feature_id.map(marks)
    eligible = set(values.loc[values.center_oe.notna(), 'feature_id'])
    attach(rows, {f: marks[f] for f in kept.feature_id if f in eligible}, labels, facts, notes, how=how)
    if 'lowest_anchor_coverage' in facts:            # a fact of the call (CARD.md), no threshold
        notes.append(facts['lowest_anchor_coverage']['line'])
    callers = callers_of(job['inputs']['loops'], kept, mapping)
    tables = {}
    names = sorted({c for v in (callers or {}).values() for c in v})
    sets = [whole_rows(rows, names)]        # own_calls 1 on the whole set where the map called some of its loops
    if names and not members:
        # every map on each caller's loops (one set for every map); explicit provenance (set_kind, caller_condition)
        parsed_marks = {f: parse(marks.get(f))[0] for f in kept.feature_id}
        caller_conds = {}
        all_own = set()
        for c in names:
            ids = [f for f, v in callers.items() if c in v]
            if c in groups:
                own_maps = {c}
                c_cond = groups.get(c, '')
            else:
                excl = [f for f, v in callers.items() if v == [c]]
                probe = excl or ids
                own_maps = {
                    m for m in labels
                    if probe and all(any(way == 'high' and same_map(lbl, m) for lbl, way in parsed_marks.get(f, ()))
                                     for f in probe)}
                conds = sorted({groups.get(m, '') for m in own_maps} - {''})
                if len(conds) == 1:
                    c_cond = conds[0]
                elif len(conds) > 1:
                    own_maps = set()
                    c_cond = (f'unresolved: pooled caller has no unique loops (shared across {", ".join(conds)})'
                              if not excl else f'unresolved: multiple conditions ({", ".join(conds)})')
                else:
                    any_maps = {
                        m for m in labels
                        if any(any(way == 'high' and same_map(lbl, m) for lbl, way in parsed_marks.get(f, ()))
                               for f in ids)}
                    any_conds = sorted({groups.get(m, '') for m in any_maps} - {''})
                    if not excl and any_maps:
                        c_cond = ('unresolved: pooled caller has no unique loops'
                                  + (f' (shared across {", ".join(any_conds)})' if any_conds else ''))
                    else:
                        c_cond = 'not among the maps'
            caller_conds[c] = c_cond
            all_own |= own_maps
            sets.append(pd.DataFrame([dict(loop_set=c, set_kind='caller', caller_condition=c_cond, sample=smp,
                                           condition=groups.get(smp, ''), n_loops=r['n'],
                                           center_oe=r['center_oe'], own_calls=int(smp in own_maps))
                                      for smp, r in set_reading(values, ids).items()]))
        if all_own:
            sets[0]['own_calls'] = [int(r['sample'] in all_own) for r in rows]
        kept['callers'] = [';'.join(callers.get(f, [])) for f in kept.feature_id]
        facts['called_by'] = {'samples': {c: int(sum(c in v for v in callers.values())) for c in names},
                              'conditions': sorted({caller_conds.get(c) or 'not among the maps' for c in names}),
                              'n_loops_without_caller': int(sum(not v for v in callers.values()))}
    elif names:
        kept['callers'] = [';'.join(callers.get(f, [])) for f in kept.feature_id]
    if members:
        class_rows = pd.DataFrame([dict(loop_set=c, set_kind='class', caller_condition='', sample=smp,
                                        condition=groups.get(smp, ''), n_loops=r['n'],
                                        center_oe=r['center_oe'], own_calls=0)
                                   for c, fids in class_ids.items() for smp, r in set_reading(values, fids).items()])
        sets.append(class_rows)
        of = {}
        for c, fids in class_ids.items():
            for f in fids:
                of.setdefault(f, []).append(c)
        values['classes'] = values.feature_id.map(lambda f: ';'.join(of.get(f, [])))     # loop_recovery loop_set=
        facts['classes'] = {c: {'n_given': int(len(members[c])), 'n_measured': int(len(class_ids[c])),
                                'n_eligible': int(class_rows.loc[class_rows.loop_set == c, 'n_loops'].max())
                                if len(class_rows) else 0} for c in members}
    if len(sets) > 1:
        by_set = pd.concat(sets, ignore_index=True)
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
        gates = []        # each set's own selection against the maps read (a class's, the whole set's otherwise)
        classes_said = []      # per class selected on some maps read: where, or the maps it reads clean between
        for name, ids in ids_of.items():
            got = set_intervals(values, chrom_of, ids, None if name == 'all' else every_id)
            for k in by_set.index[by_set.loop_set == name]:
                for col, v in got.get(by_set.at[k, 'sample'], {}).items():
                    by_set.loc[k, col] = np.nan if v is None else v
            read = selection_read({f: class_marks.get(name, marks)[f] for f in ids if f in eligible}, labels)
            gates += [dict(loop_set=name, sample=smp, **cols) for smp, cols in read.items()]
            if name in members and any(c['selected_on_read_mixed'] for c in read.values()):
                classes_said.append(clean_said(clean_maps(read), name) or
                                    f'{name} was selected on ' + ', '.join(m for m, c in read.items()
                                                                           if c['n_selected_on_read']))
        by_set = by_set.merge(pd.DataFrame(gates), on=['loop_set', 'sample'], how='left')
        mixed = by_set[by_set.loop_set.isin(list(members))].groupby('sample').selected_on_read_mixed.sum()
        for r in rows if members else []:
            r['n_classes_selected_mixed'] = int(mixed.get(r['sample'], 0))
            r['classes_selected_said'] = '; '.join(classes_said)
        by_set.to_csv(out / 'by_set.tsv', sep='\t', index=False)
        tables['by_set'] = out / 'by_set.tsv'
        if members:
            # printed under the main reading of the Result (facts on_these_data): where each class sat
            said = class_order(by_set[by_set.loop_set.isin(list(members))], by_set[by_set.loop_set == 'all'])
            if said:
                facts['on_these_data'] = [said]
        elif not any(r.get('selected_on_read_mixed') for r in rows):
            # union of callers' sets: test each condition contrast on both callers' own sets (no threshold)
            got_dir = by_set_strength_directions(by_set, groups)
            on_lines = []
            shares = selection_shares_text(rows, int(rows[0]['n_eligible']) if rows else 0)
            if shares:
                on_lines.append(shares)
            if got_dir is not None:
                dir_df, dir_line = got_dir
                dir_df.to_csv(out / 'by_set_directions.tsv', sep='\t', index=False)
                tables['by_set_directions'] = out / 'by_set_directions.tsv'
                facts['by_set_directions'] = {
                    'n_contrasts': int(len(dir_df)),
                    'n_agree': int((dir_df.state == 'agree').sum()),
                    'n_depends_on_set': int((dir_df.state == 'depends on the selected set').sum()),
                    'n_not_available': int((dir_df.state == 'not available').sum()),
                }
                on_lines.append(dir_line)
            if on_lines:
                facts['on_these_data'] = on_lines
    elif not members and not any(r.get('selected_on_read_mixed') for r in rows):
        shares = selection_shares_text(rows, int(rows[0]['n_eligible']) if rows else 0)
        if shares:
            facts['on_these_data'] = [shares]
    summary = pd.DataFrame(rows)
    # how many of the given loops the readings are over: given (spelled, distinct), measured (cis, analysed
    # chromosomes, distance range), eligible (centre finite in every map)
    summary['n_loops_given'] = int(len(loops))
    summary['n_loops_left_out'] = int(len(loops)) - summary['n_eligible']
    lead = [c for c in ('sample', 'condition', 'center_oe', 'center_oe_median') if c in summary.columns]
    summary = summary[lead + [c for c in summary.columns if c not in lead]]
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    values.to_csv(out / 'values.tsv', sep='\t', index=False)
    cells.to_csv(out / 'pileup.tsv', sep='\t', index=False)
    kept[['feature_id'] + BEDPE + [c for c in ('callers', 'selected_on') if c in kept]].to_csv(
        out / 'loops.tsv', sep='\t', index=False)
    facts.update(filt)
    facts.update({'chroms': chroms, 'view': p['view'], 'n_rows_read': int(len(given)),
                  'n_rows_on_unknown_chromosome': n_unknown, 'n_duplicate_coordinates': int(n_rows - len(loops)),
                  'chromosome_names': {k: v for k, v in mapping.items() if k != v} or 'as given',
                  'flank': flank, 'seconds': timer.seconds()})
    if choice:
        facts.setdefault('choices', {}).update(choice['choices'])
    if facts['n_measured'] and summary.n_eligible.iloc[0] < 0.5 * facts['n_measured']:
        notes.append(f'only {summary.n_eligible.iloc[0]} of {facts["n_measured"]} loops have a centre valid in every '
                     'map; the value is over those loops')
    write_result(job, tables={'summary': out / 'summary.tsv', 'values': out / 'values.tsv',
                              'pileup': out / 'pileup.tsv', 'loops': out / 'loops.tsv', **tables}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
