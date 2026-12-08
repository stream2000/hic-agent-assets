"""loop_calls: each sample's own loop calls, or each condition's pooled map's, their number and their lengths.

Inputs: map (a cooler URI; for caller dots (default) the calling layer, for caller hiccups the finest layer whose raw counts
Juicer pre reads); hic (optional, caller hiccups only: the sample's own .hic, bound by hicrun from the registry also
beside a cooler, or given as {sample: .hic}: HiCCUPS then reads it and its stored vector); maps (pool full_depth or
equal_depth: one condition's maps, [{label, path, group}], bound by hicrun in place of map, one job per condition);
layers (caller dots with two or more dots_resolutions: {resolution: loops.tsv}, this sample's or condition's calls at
each layer, made by hicrun as loop_calls at that layer alone).
Params: pool, caller, resolution, dots_resolutions, hiccups_resolutions, normalization, chroms, weight, view, lambda_bin_fdr,
max_loci_separation, clustering_radius, n_lambda_bins, max_nans_tolerated; draw_cis (set by hicrun with pool
equal_depth on a condition deeper than the shallowest: the cis contacts its members are drawn to together).

The map is called by _loops.call_map: dots (default): cooltools 0.7.0 dots at the map's resolution on the map's own
unsmoothed per-chromosome expected; hiccups: Juicer Tools 1.22.01 HiCCUPS, merged 5/10/25 kb (_hiccups.py), on the GPU
when the job has a CUDA device. A layer the caller cannot call is refused before anything is computed (_loops
check_layer). With maps, the members are summed into one map (_hic.pool_maps, balanced again as they were), first drawn
binomially to draw_cis when set, and that map is called; the loops' selected_on is then the members (<label>~<share>
when drawn). With layers, nothing is called here: the layers' calls are united by the seed rule (_loops.union: the
finest first, near calls within the sum of the anchor widths; HiCCUPS merges its layers the same way), each loop
written with its seed's columns and the layers that called it (layers). A registered loop list is not read here: it goes to the measure that reads loops (reference_loops calls=,
loop_strength loops=). Calls are intrachromosomal; identical BEDPE coordinates count once. Outputs: loops.tsv (one row
per loop: feature_id, BEDPE, length_bp, resolution_bp, the caller's own columns; selected_on with maps, else written by
hicrun where the table is handed on: label_column), summary.tsv (one row: n_loops and the length statistics),
resolution.tsv (the resolution mix of the calls)."""
from pathlib import Path

from _hic import Timer, balanced_total, pool_maps, read_job, select_chroms, write_result
from _loops import (BEDPE, call_map, check_layer, chroms_of, feature_ids, length_stats, loop_length, read_calls,
                    resolution_mix, union)
from _selection import join

import cooler
import numpy as np
import pandas as pd

DRAW_DIGITS = 6     # the draw share written in selected_on and the facts


def pooled_map(job, p, members, out):
    """(cooler URI, facts, notes) of one condition's members summed into one map, drawn to draw_cis first when set."""
    check_layer(p, cooler.Cooler(members[0]['path']).binsize)
    target = p.get('draw_cis')
    # HiCCUPS reads the pooled raw counts through Juicer pre and normalizes them itself (SCALE): no ICE for it
    uri, facts, notes = pool_maps(members, out / 'pooled.cool', p['weight'], nproc=int(job.get('nproc', 1)),
                                  initialize_from_members=True, draw_to=None if target is None else int(target),
                                  balance=p['caller'] != 'hiccups')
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


def united(layers):
    """(loops, facts, notes) of the layers' calls united by the seed rule, each loop with its seed's columns."""
    calls = {int(r): read_calls(path) for r, path in sorted(layers.items(), key=lambda x: int(x[0]))}
    kept = {r: t.assign(selected_on=t.get('selected_on', '')) for r, t in calls.items()}
    seeds = union([(str(r), t) for r, t in kept.items()])
    rows = pd.concat([t.drop(columns=['feature_id', 'length_bp', 'resolution_bp'], errors='ignore')
                      for t in calls.values()], ignore_index=True).drop_duplicates(BEDPE)
    loops = seeds[BEDPE].merge(rows, on=BEDPE, how='left')
    loops['layers'] = seeds.samples.to_numpy()
    n = {r: int(len(t)) for r, t in calls.items()}
    facts = {'caller': 'cooltools dots', 'layers': n, 'united': 'seed rule (_loops.union): the finest call first takes '
             'the calls of the other layers within the sum of the anchor widths'}
    note = (', '.join(f'{r // 1000:g} kb {k:,}' for r, k in n.items()) + f' calls united into {len(loops):,} loops ('
            + ', '.join(f'{(loops.layers == str(r)).sum():,} at {r // 1000:g} kb alone' for r in n) + ')')
    return loops, facts, [note]


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    members, layers, pool = job['inputs'].get('maps'), job['inputs'].get('layers'), None
    if layers:
        loops, facts, notes = united(layers)
        # the chromosomes the layers read: the map's (a pooled map's: its members' shared ones) chosen by chroms
        paths = [job['inputs']['map']] if job['inputs'].get('map') else [m['path'] for m in members or []]
        chroms = ([c for c in chroms_of(cooler.Cooler(paths[0]), p['chroms'])
                   if all(c in cooler.Cooler(x).chromnames for x in paths[1:])] if paths
                  else sorted(set(loops.chrom1.astype(str))))
        open(out / 'tool.log', 'w').close()
    else:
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
