"""loop_calls: each sample's own loop calls, or each condition's pooled map's, their number and their lengths.

Inputs: map (a cooler URI; for caller dots (default) the calling layer, for caller hiccups the finest layer whose raw counts
Juicer pre reads); hic (optional, caller hiccups only: the sample's own .hic, bound by hicrun from the registry also
beside a cooler, or given as {sample: .hic}: HiCCUPS then reads it and its stored vector); maps (pool full_depth or
equal_depth: one condition's maps, [{label, path, group}], bound by hicrun in place of map, one job per condition).
Params: pool, caller, resolution, hiccups_resolutions, normalization, chroms, weight, view, lambda_bin_fdr,
max_loci_separation, clustering_radius, n_lambda_bins, max_nans_tolerated; draw_cis (set by hicrun with pool
equal_depth on a condition deeper than the shallowest: the cis contacts its members are drawn to together).

The map is called by _loops.call_map: dots (default): cooltools 0.7.0 dots at the map's resolution on the map's own
unsmoothed per-chromosome expected; hiccups: Juicer Tools 1.22.01 HiCCUPS, merged 5/10/25 kb (_hiccups.py), on the GPU
when the job has a CUDA device. A layer the caller cannot call is refused before anything is computed (_loops
check_layer). With maps, the members are summed into one map (_hic.pool_maps, balanced again as they were), first drawn
binomially to draw_cis when set, and that map is called; the loops' selected_on is then the members (<label>~<share>
when drawn). A registered loop list is not read here: it goes to the measure that reads loops (reference_loops calls=,
loop_strength loops=). Calls are intrachromosomal; identical BEDPE coordinates count once. Outputs: loops.tsv (one row
per loop: feature_id, BEDPE, length_bp, resolution_bp, the caller's own columns; selected_on with maps, else written by
hicrun where the table is handed on: label_column), summary.tsv (one row: n_loops and the length statistics),
resolution.tsv (the resolution mix of the calls)."""
from pathlib import Path

from _hic import Timer, balanced_total, pool_maps, read_job, select_chroms, write_result
from _loops import call_map, check_layer, chroms_of, feature_ids, length_stats, loop_length, resolution_mix
from _selection import join

import cooler
import numpy as np
import pandas as pd

DRAW_DIGITS = 6     # the draw share written in selected_on and the facts


def pooled_map(job, p, members, out):
    """(cooler URI, facts, notes) of one condition's members summed into one map, drawn to draw_cis first when set."""
    check_layer(p, cooler.Cooler(members[0]['path']).binsize)
    target = p.get('draw_cis')
    uri, facts, notes = pool_maps(members, out / 'pooled.cool', p['weight'], nproc=int(job.get('nproc', 1)),
                                  initialize_from_members=True, draw_to=None if target is None else int(target))
    labels = [m['label'] for m in members]
    thin = facts.pop('equal_groups', None)
    if thin:
        before = next(iter(thin['groups'].values()))
        share = round(float(before['thinning']), DRAW_DIGITS)
        drawn = sum(int(v) for v in thin['cis_contacts_after'].values())
        pool = dict(cis_contacts=int(before['cis_contacts']), draw_cis=int(target), draw_share_target=share,
                    cis_contacts_drawn=drawn, draw_share_actual=round(drawn / before['cis_contacts'], DRAW_DIGITS),
                    seed=thin['seed'])
    else:
        clr = cooler.Cooler(uri)
        share, pool = 1.0, dict(cis_contacts=int(balanced_total(clr, select_chroms(clr, 'all'), None, 'cis')))
    pool.update(members=labels, pooled=bool(facts.get('pooled')), map=uri,
                selected_on=join(*(f'{m}~{share:g}' if share < 1 else m for m in labels)),
                **{k: facts[k] for k in ('converged', 'nonconverged_chromosomes', 'merge_tool') if k in facts})
    depth = f'{pool["cis_contacts"]:,} cis contacts'
    if share < 1:
        depth += (f', drawn to {share:g} of them (target {int(target):,}; actual {pool["cis_contacts_drawn"]:,}, '
                  f'{pool["draw_share_actual"]:g})')
    notes.append(f'{", ".join(labels)}' + (' pooled' if pool['pooled'] else '') + f'; {depth}')
    return uri, pool, notes


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    members = job['inputs'].get('maps')
    uri, pool, notes = pooled_map(job, p, members, out) if members else (job['inputs']['map'], None, [])
    chroms = chroms_of(cooler.Cooler(uri), p['chroms'])
    with open(out / 'tool.log', 'w') as log:
        loops, facts, more = call_map(job, p, uri, chroms, Path(job['tmp']), log, hic=job['inputs'].get('hic') or None)
    notes += more
    loops.insert(6, 'feature_id', feature_ids(loops))
    loops.insert(7, 'length_bp', loop_length(loops) if len(loops) else [])
    loops.insert(8, 'resolution_bp', (loops.end1 - loops.start1).to_numpy(int) if len(loops) else [])
    if pool:
        loops['selected_on'] = pool['selected_on']
        facts['pool'] = pool
    loops.to_csv(out / 'loops.tsv', sep='\t', index=False)
    stats = length_stats(loops)
    # the widest anchor of the calls: two lengths closer than it are within the calls' precision (the reading's
    # least_difference); missing with no loop
    stats['anchor_bin_bp'] = int(loops.resolution_bp.max()) if len(loops) else np.nan
    summary = pd.DataFrame([dict(sample=job.get('label', ''), caller=facts['caller'], **stats)])
    summary.to_csv(out / 'summary.tsv', sep='\t', index=False)
    resolution_mix(loops).to_csv(out / 'resolution.tsv', sep='\t', index=False)
    facts.update(chroms=chroms, seconds=timer.seconds())
    if not len(loops):
        notes.append('the caller found no loop: n_loops is 0 and the length statistics are missing')
    write_result(job, tables={'loops': out / 'loops.tsv', 'summary': out / 'summary.tsv',
                              'resolution': out / 'resolution.tsv'},
                 files={'tool_log': out / 'tool.log'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
