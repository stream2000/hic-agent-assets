"""loop_calls: each sample's own loop calls, their number and their lengths.

Inputs: map (a cooler URI; for caller dots (default) the calling layer, for caller hiccups the finest layer whose raw counts
Juicer pre reads); hic (optional: the sample's own .hic, bound by hicrun from the registry also beside a cooler, or
given as {sample: .hic}: HiCCUPS then reads it and its stored vector).
Params: caller, resolution, hiccups_resolutions, normalization, chroms, weight, view, lambda_bin_fdr,
max_loci_separation, clustering_radius, n_lambda_bins, max_nans_tolerated.

The map is called by _loops.call_map (reference_loops calls a condition's pooled map with the same function):
dots (default): cooltools 0.7.0 dots at the map's resolution on the map's own unsmoothed per-chromosome expected;
hiccups: Juicer Tools 1.22.01 HiCCUPS, merged 5/10/25 kb (_hiccups.py), on the GPU when the job has a CUDA device. A
registered loop list is not read here: it goes to the measure that reads loops (reference_loops calls=, loop_strength
loops=). Calls are intrachromosomal; identical BEDPE coordinates count once. Outputs: loops.tsv (one row per loop:
feature_id, BEDPE, length_bp, resolution_bp, the caller's own columns; hicrun adds selected_on, the sample's label,
where the table is handed on: label_column), summary.tsv (one row: n_loops and the length statistics),
resolution.tsv (the resolution mix of the calls)."""
from pathlib import Path

from _hic import Timer, read_job, write_result
from _loops import call_map, chroms_of, feature_ids, length_stats, loop_length, resolution_mix

import cooler
import numpy as np
import pandas as pd


def main():
    job, out = read_job()
    p = dict(job['params'])
    timer = Timer()
    uri = job['inputs']['map']
    chroms = chroms_of(cooler.Cooler(uri), p['chroms'])
    with open(out / 'tool.log', 'w') as log:
        loops, facts, notes = call_map(job, p, uri, chroms, Path(job['tmp']), log, hic=job['inputs'].get('hic') or None)
    loops.insert(6, 'feature_id', feature_ids(loops))
    loops.insert(7, 'length_bp', loop_length(loops) if len(loops) else [])
    loops.insert(8, 'resolution_bp', (loops.end1 - loops.start1).to_numpy(int) if len(loops) else [])
    loops.to_csv(out / 'loops.tsv', sep='\t', index=False)
    stats = length_stats(loops)
    # the widest anchor of the calls: two lengths closer than it are within the calls' precision (the reading's
    # least_difference); missing with no loop
    stats['anchor_bin_bp'] = int(loops.resolution_bp.max()) if len(loops) else np.nan
    summary = pd.DataFrame([dict(sample=job['label'], caller=facts['caller'], **stats)])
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
