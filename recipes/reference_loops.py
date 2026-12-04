"""reference_loops: one fixed loop set, for loop_strength, loop_retention, loop_recovery and anchor_motif_orientation.

Inputs: maps ([{label, path, group}]: the samples' coolers at one resolution, group = condition; read with pool
full_depth or equal_depth); calls (pool none: loop_calls of the samples, [{label, path, group}], or {name: BEDPE});
domains (optional: a domain BED or an Arrowhead *_blocks.bedpe; the set is then cut to the loops at a domain corner,
Rao 2014 / 2017).
Params: set (reference | union | specific), reference (a condition), conditions (for specific), pool (full_depth |
equal_depth | none), caller, resolution, match_tolerance_bp, loop_domain_max_offset, loop_domain_length_fraction.

pool full_depth (default): each condition's maps summed into one map (_hic.pool_maps per_group, balanced again as the
members were) and called (_loops.call_map, as loop_calls: dots by default, or HiCCUPS merged 5/10/25 kb); equal_depth: every
condition first drawn binomially to the cis contacts of the shallowest (pool_maps equal_groups); none: the given loop
lists. The caller of a pooled map is its condition ("WT (pooled)"); selected_on holds its member labels (with
equal_depth each with its draw share, <label>~<share>).
- reference: the calls of the reference condition (pool none with several samples: their union);
- union: the calls of every condition (pool none: of every given list);
- specific: the calls of `conditions` (every non-reference condition by default) that match no call of the reference
  condition.
Near calls are united by the seed rule (_loops.seed_clusters: the finest loop first, then the one more sets called,
each seed taking the loops within the matching rule of itself not yet taken); a loop is written at its seed's
coordinates with the callers of every member (samples, n_sets = distinct callers) and the maps it was selected on
(selected_on, _selection; with specific every reference map as well, selected low). Matching: the sum of the two anchor
widths per anchor (_loops.loop_pairs), or match_tolerance_bp at all four ends. Outputs: loops.tsv (feature_id, BEDPE,
length_bp, n_sets, samples, selected_on), summary.tsv, and with domains domains.tsv (the loop domains) and pairs.tsv
(every loop-domain pair with its offsets)."""
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _hic import Timer, balanced_total, pool_maps, read_job, select_chroms, write_result
from _domains import corner_pairs
from _loops import (BEDPE, CALL_DEFAULTS, call_map, feature_ids, loop_inputs, loop_length, match_options, match_text,
                    match_choice, matched_mask, read_calls, seed_clusters)
from _selection import join, parse

DRAW_DIGITS = 6     # the draw share written in selected_on and the facts


def read_domain_intervals(path):
    """Domains as chrom, start, end from a BED or table (chrom start end first, e.g. arrowhead_domains' domains.tsv with
    its score columns) or a Juicer Arrowhead *_blocks.bedpe (a row whose fourth field repeats the chromosome: first
    anchor's chrom and start, second anchor's end); header and '#' lines skipped."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith('#'):
                continue
            f = line.rstrip('\n').split('\t')
            try:
                if len(f) >= 6 and f[3] == f[0] and f[4].lstrip('-').isdigit():   # BEDPE: chrom1 x1 x2 chrom2 y1 y2
                    rows.append((f[0], int(float(f[1])), int(float(f[5]))))
                else:
                    rows.append((f[0], int(float(f[1])), int(float(f[2]))))
            except (ValueError, IndexError):
                continue
    if not rows:
        raise ValueError(f'{path}: no domain rows (BED chrom start end, or an Arrowhead blocks BEDPE)')
    return pd.DataFrame(rows, columns=['chrom', 'start', 'end']).drop_duplicates().reset_index(drop=True)


def union(frames, tolerance_bp=None):
    """One loop per seed over the given (caller, frame, selected_on) triples (seed_clusters): the seed's coordinates,
    the callers of its members (samples, first appearance order; n_sets their number) and the maps they were selected
    on (selected_on); the rows in the order of their seeds' first appearance."""
    parts = [f[BEDPE].assign(_caller=caller, _selected=selected if isinstance(selected, str) else list(selected))
             for caller, f, selected in frames if len(f)]
    if not parts:
        return pd.DataFrame(columns=BEDPE + ['n_sets', 'samples', 'selected_on'])
    rows = pd.concat(parts, ignore_index=True)
    distinct = rows.groupby(BEDPE, sort=False)
    coords = distinct['_caller'].agg(list).rename('callers').reset_index()
    coords['selected'] = distinct['_selected'].agg(list).to_numpy()
    coords['seed'] = seed_clusters(coords, coords.callers.map(lambda c: len(set(c))).to_numpy(), tolerance_bp)
    grouped = coords.groupby('seed', sort=False)
    callers = grouped.callers.agg(lambda s: list(dict.fromkeys(c for x in s for c in x)))
    out = coords.loc[callers.index, BEDPE].reset_index(drop=True)
    out['n_sets'] = [len(c) for c in callers]
    out['samples'] = [','.join(c) for c in callers]
    out['selected_on'] = [join(*(v for x in s for v in x)) for s in grouped.selected.agg(list).loc[callers.index]]
    return out


def pooled_sets(job, p, members, out):
    """[(caller, group, loops, selected_on)] of each condition's pooled map, its facts per condition, and the notes."""
    equal = p['pool'] == 'equal_depth'
    pooled = pool_maps(members, out / 'pooled', p['weight'], nproc=int(job.get('nproc', 1)),
                       initialize_from_members=True, equal_groups=equal, per_group=True)
    call = dict(CALL_DEFAULTS, caller=p['caller'], weight=p['weight'])
    sets, per_condition, notes = [], {}, []
    with open(out / 'tool.log', 'w') as log:
        for k, (group, (uri, facts, said)) in enumerate(pooled.items()):
            own = [m['label'] for m in members if str(m.get('group')) == group]
            clr = cooler.Cooler(uri)
            chroms = select_chroms(clr, 'all')
            loops, called, more = call_map(job, call, uri, chroms, Path(job['tmp']) / f'call-{k}', log)
            notes += [f'{group}: {x}' for x in said + more]
            thin = (facts.get('equal_groups') or {}).get('groups', {}).get(group)
            share = round(float(thin['thinning']), DRAW_DIGITS) if thin else 1.0
            caller = f'{group} (pooled)' if len(own) > 1 else own[0] if share >= 1 else f'{own[0]} (drawn)'
            selected = join(*(f'{m}~{share:g}' if share < 1 else m for m in own))
            row = {'members': own, 'pooled': bool(facts.get('pooled')), 'map': uri if facts.get('pooled') else own[0],
                   'caller': called['caller'], 'n_loops': int(len(loops)),
                   'cis_contacts': int(thin['cis_contacts']) if thin else int(balanced_total(clr, chroms, None, 'cis'))}
            if thin:
                after = facts['equal_groups']['cis_contacts_after']
                drawn = sum(int(after[m]) for m in own)
                row.update(draw_share_target=share, cis_contacts_drawn=drawn,
                           draw_share_actual=round(drawn / row['cis_contacts'], DRAW_DIGITS) if row['cis_contacts'] else None)
            row.update({k: facts[k] for k in ('converged', 'nonconverged_chromosomes', 'merge_tool') if k in facts})
            row['call'] = {k: called[k] for k in ('tool', 'backend', 'resolutions', 'resolution', 'normalization',
                                                    'not_called', 'n_called', 'n_duplicate_coordinates') if k in called}
            per_condition[group] = row
            sets.append((caller, group, loops, selected))
    return sets, per_condition, notes


def condition_lines(per_condition, loops, pool):
    """One fact line per condition: members, cis contacts (with the draw), its loops, the set's loops only it called."""
    only = {}
    for s in loops.samples:
        callers = s.split(',')
        if len(callers) == 1:
            only[callers[0]] = only.get(callers[0], 0) + 1
    lines = {}
    for group, r in per_condition.items():
        caller = r['set_caller']
        depth = f'{r["cis_contacts"]:,} cis contacts'
        if r.get('draw_share_target', 1) < 1:
            depth += (f', drawn to {r["draw_share_target"]:g} of them (target; actual {r["cis_contacts_drawn"]:,}, '
                      f'{r["draw_share_actual"]:g})')
        elif 'draw_share_target' in r:
            depth += ', not drawn (the shallowest condition: the others are drawn to its cis contacts)'
        lines[group] = (f'{", ".join(r["members"])}' + (' pooled' if r['pooled'] else '') + f'; {depth}; '
                        f'{r["n_loops"]:,} loops called ({r["caller"]}); {only.get(caller, 0):,} of the set\'s loops '
                        'called by it alone')
    return lines


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    pool, given = p['pool'], job['inputs'].get('calls')
    if pool not in ('full_depth', 'equal_depth', 'none'):
        raise ValueError(f"pool is 'full_depth', 'equal_depth' or 'none', got {pool!r}")
    notes, per_condition = [], {}
    if pool == 'none':
        if not given:
            raise ValueError("pool none unites given loop lists: give calls= (loop_calls of the samples, or {name: "
                             "BEDPE}); pool full_depth or equal_depth pools each condition's maps (samples=) and calls "
                             'the pooled map here instead')
        sets = []
        for label, group, path in loop_inputs(given):
            f = read_calls(path)
            # a table that says where its loops were selected (hicrun writes the sample's label on a loop_calls
            # table it hands on) keeps it per loop; a list without the column was selected on its caller's map
            sets.append((label, group, f, f.selected_on.fillna('').astype(str) if 'selected_on' in f else label))
    else:
        if given:
            raise ValueError(f'calls= are read with pool none only: pool {pool} pools the maps of each condition '
                             '(samples=) and calls each pooled map here, so the given lists would not be read. Give '
                             "pool='none' to unite the given lists (each sample's own calls), or leave calls= out")
        members = job['inputs'].get('maps') or []
        if not members:
            raise ValueError(f'pool {pool} reads the maps of each condition: give samples= (every map of every '
                             'condition in the set)')
        if p['caller'] == 'hiccups':
            size = cooler.Cooler(members[0]['path']).binsize
            if size != min(CALL_DEFAULTS['hiccups_resolutions']):
                raise ValueError(f'caller hiccups pools the raw counts of the {min(CALL_DEFAULTS["hiccups_resolutions"])}'
                                 f' bp layer (Juicer pre makes the 5/10/25 kb layers from it); the maps are at {size} '
                                 'bp: give resolution=5000, or caller=dots')
        sets, per_condition, notes = pooled_sets(job, p, members, out)
    for _, _, f, _ in sets:
        f.drop(f.index[f.chrom1.ne(f.chrom2)], inplace=True)
    groups = {label: group for label, group, _, _ in sets}
    mode, ref = p['set'], p.get('reference')
    if mode in ('reference', 'specific') and ref is None:
        raise ValueError(f"set {mode} needs reference= (the condition whose calls are the reference; conditions here: "
                         f"{sorted({g for g in groups.values() if g})})")
    if ref is not None and ref not in groups.values():
        raise ValueError(f'reference {ref!r} has no calls among the inputs (conditions: {sorted(set(groups.values()))})')
    widths = sorted({int(w) for _, _, f, _ in sets for w in pd.concat([f.end1 - f.start1, f.end2 - f.start2]).unique()})
    tol = match_options(None if p.get('match_tolerance_bp') in (None, 'auto') else p['match_tolerance_bp'])
    triple = lambda chosen: [(label, f, selected) for label, group, f, selected in sets if chosen(group)]
    reference_frames = triple(lambda g: g == ref)
    if mode == 'reference':
        loops = union(reference_frames, tol)
        made = f'the calls of {ref} ({", ".join(l for l, _, _ in reference_frames)})'
    elif mode == 'union':
        loops = union(triple(lambda g: True), tol)
        made = f'the union of the calls of {len(sets)} ' + ('maps' if pool == 'none' else 'conditions')
    elif mode == 'specific':
        wanted = p.get('conditions') or sorted({g for g in groups.values() if g != ref})
        missing = [c for c in wanted if c not in groups.values()]
        if missing:
            raise ValueError(f'conditions {missing} have no calls among the inputs')
        reference_loops = union(reference_frames, tol)
        candidates = union(triple(lambda g: g in wanted), tol)
        hit = matched_mask(candidates, reference_loops, tol)
        loops = candidates.loc[~hit].reset_index(drop=True)
        # the reference maps took part in the choice: a loop is here because none of them called it (selected low)
        low = join(*[f'{label}:low' for _, _, selected in reference_frames
                     for label, way in parse(join(*([selected] if isinstance(selected, str) else selected)))[0]
                     if way == 'high'])
        loops['selected_on'] = [join(x, low) for x in loops.selected_on]
        made = f'the calls of {", ".join(wanted)} that match no call of {ref}'
    else:
        raise ValueError(f"set is 'reference', 'union' or 'specific', got {mode!r}")
    loops = loops.reset_index(drop=True)
    for c in ('start1', 'end1', 'start2', 'end2'):
        loops[c] = loops[c].astype(np.int64)
    facts = {'set': mode, 'pool': pool, 'made_from': made, 'n_sets_given': len(sets),
             'calls_per_set': {label: int(len(f)) for label, _, f, _ in sets},
             'match': {'tolerance_bp': tol, 'rule': match_text(tol)}, 'anchor_widths_bp': widths,
             'united': 'seed rule: the finest loop first (smallest sum of anchor widths, then the one more sets called, '
                       'then by coordinate) takes the not yet taken loops matching it; the seed\'s coordinates written'}
    if tol is None:
        facts.setdefault('choices', {})['match_tolerance_bp'] = match_choice(widths, len(sets))
    if per_condition:
        for label, group, _, _ in sets:
            per_condition[group]['set_caller'] = label
        facts['conditions'] = per_condition
        facts['condition_lines'] = condition_lines(per_condition, loops, pool)
        notes += [f'{g}: {line}' for g, line in facts['condition_lines'].items()]
    else:
        only = {}
        for s in loops.samples:
            if ',' not in s:
                only[s] = only.get(s, 0) + 1
        facts['set_lines'] = {label: f'{len(f):,} loops given, {only.get(label, 0):,} of the set\'s loops in it alone'
                              for label, _, f, _ in sets}
    tables = {}
    if job['inputs'].get('domains'):
        domains = read_domain_intervals(job['inputs']['domains'])
        names = {str(c) for c in loops.chrom1}
        bare = {c.removeprefix('chr'): c for c in names}
        domains['chrom'] = [c if c in names else bare.get(str(c).removeprefix('chr'), c) for c in domains.chrom.astype(str)]
        # the corner rule's one home is _domains (arrowhead_domains' loop domains use the same function)
        found = corner_pairs(domains, loops, float(p['loop_domain_max_offset']), float(p['loop_domain_length_fraction']))
        found = found.rename(columns={'offset_start': 'offset1_bp', 'offset_end': 'offset2_bp', 'tolerance': 'tolerance_bp'})
        kept_idx = sorted(set(found.loop))
        n_before = len(loops)
        found['length'] = (domains.end - domains.start).to_numpy()[found.domain.to_numpy()] if len(found) else []
        nearest = (found.assign(total=found.offset1_bp + found.offset2_bp)
                   .sort_values(['loop', 'total', 'length', 'domain'], kind='stable').drop_duplicates('loop')
                   .set_index('loop'))
        kept = loops.loc[kept_idx].copy()
        kept['n_domains'] = found.groupby('loop').size().reindex(kept.index).to_numpy()
        kept['domain_start'] = domains.start.to_numpy()[nearest.domain.reindex(kept.index).to_numpy(int)] if len(kept) else []
        kept['domain_end'] = domains.end.to_numpy()[nearest.domain.reindex(kept.index).to_numpy(int)] if len(kept) else []
        loops = kept.reset_index(drop=True)
        loop_domains = domains.loc[sorted(set(found.domain))].copy()
        loop_domains['n_loops'] = found.groupby('domain').size().reindex(loop_domains.index).to_numpy()
        loop_domains.reset_index(drop=True).to_csv(out / 'domains.tsv', sep='\t', index=False)
        found.drop(columns='length').to_csv(out / 'pairs.tsv', sep='\t', index=False)
        tables.update(domains=out / 'domains.tsv', pairs=out / 'pairs.tsv')
        facts['loop_domains'] = {
            'rule': (f"the loop's anchor bins within min({int(p['loop_domain_max_offset'])} bp, "
                     f"{p['loop_domain_length_fraction']} x domain length) of the domain start and end (distance to the "
                     'bin, 0 inside it; Rao 2014 / 2017)'),
            'n_domains_given': int(len(domains)), 'n_loop_domains': int(len(loop_domains)),
            'n_loops_before': int(n_before), 'n_corner_loops': int(len(loops))}
        notes.append(f'{len(loops)} of {n_before} loops sit at the corner of one of {len(domains)} given domains '
                     f'({len(loop_domains)} loop domains)')
    loops.insert(6, 'feature_id', feature_ids(loops))
    loops.insert(7, 'length_bp', loop_length(loops) if len(loops) else [])
    loops.to_csv(out / 'loops.tsv', sep='\t', index=False)
    lengths = loop_length(loops) if len(loops) else np.array([])
    summary = pd.DataFrame([dict(set=mode, reference=ref, pool=pool, n_loops=int(len(loops)),
                                 loop_length_median_bp=float(np.median(lengths)) if len(lengths) else np.nan,
                                 n_loop_domains=facts.get('loop_domains', {}).get('n_loop_domains', np.nan))])
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    if not len(loops):
        raise ValueError(f'the loop set is empty ({made}); nothing to measure at')
    facts['seconds'] = timer.seconds()
    files = {'tool_log': out / 'tool.log'} if (out / 'tool.log').exists() else {}
    write_result(job, tables={'loops': out / 'loops.tsv', 'summary': out / 'summary.tsv', **tables}, facts=facts,
                 notes=notes, **({'files': files} if files else {}))


if __name__ == '__main__':
    main()
