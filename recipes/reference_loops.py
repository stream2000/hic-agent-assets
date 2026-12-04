"""reference_loops: one fixed loop set, for loop_strength, loop_retention, loop_recovery and anchor_motif_orientation.

Inputs: calls (the loop lists the set is made of: [{label, path, group}], a per-sample result bound by hicrun: each
condition's pooled calls, made by hicrun with loop_calls pool full_depth or equal_depth (made_by) when calls= is not
given, or each sample's own calls given; or {name: BEDPE}, each name its own condition); domains (optional: a domain
BED or an Arrowhead *_blocks.bedpe; the set is then cut to the loops at a domain corner, Rao 2014 / 2017).
Params: set (reference | union | specific), reference (a condition), conditions (for specific), match_tolerance_bp,
loop_domain_max_offset, loop_domain_length_fraction (pool, caller and resolution make the calls: hicrun hands them to
loop_calls).

Every list is read as given: its chromosome names spelled as in the first list where a name is the same without 'chr'
(chr1 / 1), each loop's anchors in order, cis rows only.
- reference: the calls of the reference condition;
- union: the calls of every list;
- specific: the calls of `conditions` (every non-reference condition by default) that match no call of the reference
  condition, each call matched as called (before any uniting).
The kept calls are united by the seed rule (_loops.seed_clusters: the finest loop first, then the one more lists
called, each seed taking the loops within the matching rule of itself not yet taken); a loop is written at its seed's
coordinates with the callers of every member (samples, n_sets = distinct callers: a list whose loops share one
selected_on of several maps is <list> (pooled), of one drawn map <list> (drawn)) and the maps it was selected on
(selected_on, _selection: the list's own column, unknown for a list without one; with specific every reference token
as well, selected low; a reference list with no rows: unknown). Matching: the sum of the two anchor widths per
anchor (_loops.loop_pairs), or match_tolerance_bp at all four ends. Per list: its calls and the set's loops only its
calls match. Outputs: loops.tsv (feature_id, BEDPE, length_bp, n_sets, samples, selected_on), summary.tsv, and with
domains domains.tsv (the loop domains) and pairs.tsv (every loop-domain pair with its offsets)."""
import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result
from _domains import corner_pairs
from _loops import (BEDPE, feature_ids, loop_inputs, loop_length, match_choice, match_options, match_text,
                    matched_mask, read_calls, seed_clusters)
from _selection import DRAW, LOW, UNKNOWN, join, parse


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


def read_lists(spec):
    """[(caller, group, calls)] of the calls input, each list's calls with selected_on (unknown when it has no column;
    an empty value: selected on none of the maps), chromosomes spelled as in the first list and anchors in order."""
    names, lists = {}, []
    for label, group, path in loop_inputs(spec):
        f = read_calls(path)
        f['selected_on'] = f.selected_on.fillna('').astype(str) if 'selected_on' in f else UNKNOWN
        for c in ('chrom1', 'chrom2'):
            f[c] = [names.setdefault(x.removeprefix('chr'), x) for x in f[c].astype(str)]
        f = f.loc[f.chrom1.eq(f.chrom2)].reset_index(drop=True)
        swap = (f.start1 > f.start2).to_numpy()
        ends = ['start1', 'end1', 'start2', 'end2']
        f.loc[swap, ends] = f.loc[swap, ['start2', 'end2', 'start1', 'end1']].to_numpy()
        # a pooled map's calls (one selected_on of several maps on every loop) are <condition> (pooled)
        one = f.selected_on.iloc[0] if len(f) and f.selected_on.nunique() == 1 else ''
        high = [x for x, way in parse(one)[0] if way == 'high']
        lists.append((label + (' (pooled)' if len(high) > 1 else ' (drawn)' if DRAW in one else ''), group, f))
    return lists


def union(lists, tolerance_bp=None):
    """One loop per seed over the given (caller, calls) pairs (seed_clusters): the seed's coordinates, the callers of
    its members (samples, first appearance order; n_sets their number) and the maps they were selected on
    (selected_on); the rows in the order of their seeds' first appearance."""
    parts = [f[BEDPE + ['selected_on']].assign(_caller=caller) for caller, f in lists if len(f)]
    if not parts:
        return pd.DataFrame(columns=BEDPE + ['n_sets', 'samples', 'selected_on'])
    rows = pd.concat(parts, ignore_index=True)
    distinct = rows.groupby(BEDPE, sort=False)
    coords = distinct['_caller'].agg(list).rename('callers').reset_index()
    coords['selected'] = distinct['selected_on'].agg(list).to_numpy()
    coords['seed'] = seed_clusters(coords, coords.callers.map(lambda c: len(set(c))).to_numpy(), tolerance_bp)
    grouped = coords.groupby('seed', sort=False)
    callers = grouped.callers.agg(lambda s: list(dict.fromkeys(c for x in s for c in x)))
    out = coords.loc[callers.index, BEDPE].reset_index(drop=True)
    out['n_sets'] = [len(c) for c in callers]
    out['samples'] = [','.join(c) for c in callers]
    out['selected_on'] = [join(*(v for x in s for v in x)) for s in grouped.selected.agg(list).loc[callers.index]]
    return out


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    lists = read_lists(job['inputs']['calls'])
    groups = {caller: group for caller, group, _ in lists}
    mode, ref = p['set'], p.get('reference')
    if mode in ('reference', 'specific') and ref is None:
        raise ValueError(f"set {mode} needs reference= (the condition whose calls are the reference; conditions here: "
                         f"{sorted({g for g in groups.values() if g})})")
    if ref is not None and ref not in groups.values():
        raise ValueError(f'reference {ref!r} has no calls among the inputs (conditions: {sorted(set(groups.values()))})')
    widths = sorted({int(w) for _, _, f in lists for w in pd.concat([f.end1 - f.start1, f.end2 - f.start2]).unique()})
    tol = match_options(p.get('match_tolerance_bp'))
    of = lambda chosen: [(caller, f) for caller, group, f in lists if chosen(group)]
    reference = of(lambda g: g == ref)
    if mode == 'reference':
        loops = union(reference, tol)
        made = f'the calls of {ref} ({", ".join(c for c, _ in reference)})'
    elif mode == 'union':
        loops = union(of(lambda g: True), tol)
        made = f'the union of {len(lists)} call lists ({", ".join(groups)})'
    elif mode == 'specific':
        wanted = p.get('conditions') or sorted({g for g in groups.values() if g != ref})
        missing = [c for c in wanted if c not in groups.values()]
        if missing:
            raise ValueError(f'conditions {missing} have no calls among the inputs')
        # each call matched as called against every reference call, then the unmatched ones united: a call near a
        # reference call stays matched whatever seed the reference's near calls are united under
        calls = pd.concat([f for _, f in reference], ignore_index=True)
        loops = union([(c, f.loc[~matched_mask(f, calls, tol)]) for c, f in of(lambda g: g in wanted)], tol)
        # the reference maps took part in the choice: a loop is here because none of them called it (selected low)
        # (a reference list with no rows names no map it was selected on: unknown)
        low = join(*[t if t == UNKNOWN or t.endswith(LOW) else t + LOW
                     for _, f in reference for t in (join(*f.selected_on) if len(f) else UNKNOWN).split(';') if t])
        loops['selected_on'] = [join(x, low) for x in loops.selected_on]
        made = f'the calls of {", ".join(wanted)} that match no call of {ref}'
    else:
        raise ValueError(f"set is 'reference', 'union' or 'specific', got {mode!r}")
    for c in ('start1', 'end1', 'start2', 'end2'):
        loops[c] = loops[c].astype(np.int64)
    facts = {'set': mode, 'made_from': made, 'n_sets_given': len(lists),
             'calls_per_set': {caller: int(len(f)) for caller, _, f in lists},
             'match': {'tolerance_bp': tol, 'rule': match_text(tol)}, 'anchor_widths_bp': widths,
             'united': 'seed rule: the finest loop first (smallest sum of anchor widths, then the one more sets called, '
                       'then by coordinate) takes the not yet taken loops matching it; the seed\'s coordinates written'}
    if tol is None:
        facts.setdefault('choices', {})['match_tolerance_bp'] = match_choice(widths, len(lists))
    notes = []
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
    # per list: the set's loops its calls match, and those only its calls match
    hits = {caller: matched_mask(loops, f, tol) for caller, _, f in lists}
    alone = sum(hits.values()) == 1
    facts['set_lines'] = {caller: f'{len(f):,} calls ({group}; selected on {"; ".join(sorted(set(f.selected_on)))[:200]}'
                                  f'), {int((hits[caller] & alone).sum()):,} of the set\'s {len(loops):,} loops matched '
                                  'by its calls alone' for caller, group, f in lists}
    notes = [f'{c}: {line}' for c, line in facts['set_lines'].items()] + notes
    loops.insert(6, 'feature_id', feature_ids(loops))
    loops.insert(7, 'length_bp', loop_length(loops) if len(loops) else [])
    loops.to_csv(out / 'loops.tsv', sep='\t', index=False)
    lengths = loop_length(loops) if len(loops) else np.array([])
    summary = pd.DataFrame([dict(set=mode, reference=ref, n_loops=int(len(loops)),
                                 loop_length_median_bp=float(np.median(lengths)) if len(lengths) else np.nan,
                                 n_loop_domains=facts.get('loop_domains', {}).get('n_loop_domains', np.nan))])
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    if not len(loops):
        raise ValueError(f'the loop set is empty ({made}; calls per list: '
                         + ', '.join(f'{c} {n:,}' for c, n in facts['calls_per_set'].items()) + '): nothing to measure '
                         'at. Ways out: set=union (every list\'s calls) or another reference=; calls from deeper maps '
                         '(pool=full_depth pools each condition\'s replicates; caller=hiccups calls 5/10/25 kb); or a '
                         'given loop list (calls={name: BEDPE}, loop_strength loops=)')
    facts['seconds'] = timer.seconds()
    write_result(job, tables={'loops': out / 'loops.tsv', 'summary': out / 'summary.tsv', **tables}, facts=facts,
                 notes=notes)


if __name__ == '__main__':
    main()
