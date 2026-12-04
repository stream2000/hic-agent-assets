"""reference_loops: one fixed loop set built from the samples' own calls (loop_calls), for loop_strength,
loop_retention, loop_recovery and anchor_motif_orientation.

Inputs: calls (loop_calls of the samples: [{label, path, group}], or {name: BEDPE}); domains (optional: a domain BED or an
Arrowhead *_blocks.bedpe; the set is then cut to the loops at a domain corner, Rao 2014 / 2017).
Params: set (reference | union | specific), reference (a condition), conditions (for specific), match_tolerance_bp,
match_tolerance_bins, loop_domain_max_offset, loop_domain_length_fraction.

- reference: the calls of the reference condition's samples (one sample: its calls; several: their union);
- union: the calls of every given sample;
- specific: the calls of `conditions` (every non-reference condition by default) that match no call of the reference
  condition (Juicer CompareLists: all four endpoints within 10 kb by default).
A union keeps each distinct coordinate once and names the samples that called it (samples, the callers loop_strength
reads each set of) and the maps it was selected on (selected_on, _loops: the callers; with specific, every reference
sample as well, selected low: a loop is in the set because no reference sample called it). Outputs: loops.tsv
(feature_id, BEDPE, length_bp, n_sets, samples, selected_on), summary.tsv, and with domains domains.tsv (the loop
domains) and pairs.tsv (every loop-domain pair with its offsets)."""
import numpy as np
import pandas as pd

from _hic import Timer, read_job, write_result
from _domains import corner_pairs
from _loops import BEDPE, feature_ids, joined_tokens, loop_inputs, loop_length, match_options, matched_mask, read_calls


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


def union(frames):
    """Distinct coordinates over the given (label, frame) pairs, first appearance order, with the labels calling each
    (samples) and the maps each was selected on (selected_on: the callers, and the maps a call's own selected_on column
    names)."""
    parts = [f[BEDPE].assign(_label=label, _sel=f['selected_on'].fillna('').astype(str) if 'selected_on' in f else label)
             for label, f in frames if len(f)]
    if not parts:
        return pd.DataFrame(columns=BEDPE + ['n_sets', 'samples', 'selected_on'])
    allrows = pd.concat(parts, ignore_index=True)
    grouped = allrows.groupby(BEDPE, sort=False)
    out = grouped['_label'].agg(lambda s: ','.join(dict.fromkeys(s))).rename('samples').reset_index()
    out['n_sets'] = grouped['_label'].nunique().to_numpy()
    out['selected_on'] = grouped['_sel'].agg(lambda s: joined_tokens(*s)).to_numpy()
    return out[BEDPE + ['n_sets', 'samples', 'selected_on']]


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    sets = [(label, group, read_calls(path)) for label, group, path in loop_inputs(job['inputs']['calls'])]
    for _, _, f in sets:
        f.drop(f.index[f.chrom1.ne(f.chrom2)], inplace=True)
    groups = {label: group for label, group, _ in sets}
    mode, ref = p['set'], p.get('reference')
    if mode in ('reference', 'specific') and ref is None:
        raise ValueError(f"set {mode} needs reference= (the condition whose calls are the reference; conditions here: "
                         f"{sorted({g for g in groups.values() if g})})")
    if ref is not None and ref not in groups.values():
        raise ValueError(f'reference {ref!r} has no calls among the inputs (conditions: {sorted(set(groups.values()))})')
    widths = sorted({int(w) for _, _, f in sets for w in (f.end1 - f.start1).unique()})
    tol_bp, ends = match_options(p.get('match_tolerance_bp'), p.get('match_tolerance_bins'),
                                 min(widths) if widths else None)
    reference_frames = [(label, f) for label, group, f in sets if group == ref]
    if mode == 'reference':
        loops = union(reference_frames)
        made = f'the calls of {ref} ({", ".join(l for l, _ in reference_frames)})'
    elif mode == 'union':
        loops = union([(label, f) for label, _, f in sets])
        made = f'the union of the calls of every sample ({len(sets)} samples)'
    elif mode == 'specific':
        wanted = p.get('conditions') or sorted({g for g in groups.values() if g != ref})
        missing = [c for c in wanted if c not in groups.values()]
        if missing:
            raise ValueError(f'conditions {missing} have no calls among the inputs')
        reference_loops = union(reference_frames)
        candidates = union([(label, f) for label, group, f in sets if group in wanted])
        hit = matched_mask(candidates, reference_loops, tol_bp, ends)
        loops = candidates.loc[~hit].reset_index(drop=True)
        # the reference samples took part in the choice: a loop is here because none of them called it (selected low)
        low = joined_tokens(*[f'{label}:low' for label, _ in reference_frames])
        loops['selected_on'] = [joined_tokens(x, low) for x in loops.selected_on]
        made = (f'the calls of {", ".join(wanted)} that match no call of {ref} '
                f'({"all four endpoints" if ends else "both starts"} within {tol_bp:,} bp)')
    else:
        raise ValueError(f"set is 'reference', 'union' or 'specific', got {mode!r}")
    loops = loops.reset_index(drop=True)
    for c in ('start1', 'end1', 'start2', 'end2'):
        loops[c] = loops[c].astype(np.int64)
    facts = {'set': mode, 'made_from': made, 'n_samples': len(sets),
             'calls_per_sample': {label: int(len(f)) for label, _, f in sets},
             'match': {'tolerance_bp': tol_bp, 'endpoints': 'starts and ends' if ends else 'starts'},
             'anchor_widths_bp': widths}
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
    loops.insert(6, 'feature_id', feature_ids(loops))
    loops.insert(7, 'length_bp', loop_length(loops) if len(loops) else [])
    loops.to_csv(out / 'loops.tsv', sep='\t', index=False)
    lengths = loop_length(loops) if len(loops) else np.array([])
    summary = pd.DataFrame([dict(set=mode, reference=ref, n_loops=int(len(loops)),
                                 loop_length_median_bp=float(np.median(lengths)) if len(lengths) else np.nan,
                                 n_loop_domains=facts.get('loop_domains', {}).get('n_loop_domains', np.nan))])
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    if not len(loops):
        raise ValueError(f'the loop set is empty ({made}); nothing to measure at')
    facts['seconds'] = timer.seconds()
    write_result(job, tables={'loops': out / 'loops.tsv', 'summary': out / 'summary.tsv', **tables}, facts=facts,
                 notes=notes)


if __name__ == '__main__':
    main()
