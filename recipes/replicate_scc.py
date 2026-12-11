"""replicate_scc: HiCRep stratum-adjusted correlation (SCC) of every pair of the given maps, genome-wide and per
chromosome, at the maps' own depth and on equal-depth draws (Yang et al. 2017; hicreppy).

Inputs: maps [{label, path, group}]. Params: resolution, chroms, weight, max_dist, h, equal_depth, depth_seed
(see measures/replicate_scc.yaml).

Per chromosome: the balanced map (non-finite pixels set to 0), diagonals up to max_dist // bin size kept
(hicrep.cu.diag_trim), smoothed with radius h (hicrep.cu.smooth; h from the HiCRep trained table by resolution), SCC
by hicrep.get_scc; chrom ALL = the chromosome-length-weighted mean. Equal depth (on by default, part of the
definition: HiCRep compares replicates at one depth): every map is drawn whole to the smallest total contacts among
them (cooltools sample, exact=False, numpy legacy seed depth_seed) and rebalanced with the settings its source weight
records (cis_only false, max_iters 2000), downsampled genome-wide. No grouping or merge-check verdict is given: the reading
is the SCC.

Cores: the job's nproc. The chromosomes are scored in parallel, and the maps are drawn and rebalanced in parallel, one
per worker; the tables are those of a serial run.

Outputs: scc.tsv (branch main / depth, sample_a, sample_b, chrom, scc, chrom_length, not_evaluable, left_out),
draws.tsv (equal_depth: source, target and realized contacts per sample)."""
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

import _maps as M
import _qc as Q
from _hic import Timer, read_job, select_chroms, weight_attrs, write_result


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    members = sorted(job['inputs']['maps'], key=lambda m: m['label'])
    if len(members) < 2:
        raise ValueError('SCC compares maps: give at least two samples')
    names = [m['label'] for m in members]
    coolers = {m['label']: cooler.Cooler(m['path']) for m in members}
    res = int(coolers[names[0]].binsize)
    if p['resolution'] is not None and res != int(p['resolution']):
        raise ValueError(f'{members[0]["path"]} has {res} bp bins, resolution={p["resolution"]} was asked')
    for s, c in coolers.items():
        if int(c.binsize) != res or list(c.chromnames) != list(coolers[names[0]].chromnames):
            raise ValueError(f'{s} has other bins than {names[0]}: SCC compares maps on one bin table')
    chroms = (list(coolers[names[0]].chromnames) if p['chroms'] == 'all'
              else select_chroms(coolers[names[0]], p['chroms']))
    h, h_rule = (int(p['h']), 'given') if p['h'] is not None else Q.h_for(res)
    nproc = max(1, int(job.get('nproc', 1)))
    rows, short = Q.scc_rows(coolers, names, chroms, p['weight'], int(p['max_dist']), h, 'main', nproc)
    tables, draws = {}, []
    fractional = [s for s, c in coolers.items() if M.count_dtype(c).kind == 'f']
    skipped_draw = []
    if p['equal_depth'] and fractional:
        # binomial thinning needs integer read counts: the full-depth rows stay, the equal-depth rows are not drawn
        skipped_draw = fractional
        p = {**p, 'equal_depth': False}
    if p['equal_depth']:
        tmp = Path(job.get('tmp', out))
        target = min(int(c.info['sum']) for c in coolers.values())
        tasks = [(coolers[s].uri, target, int(p['depth_seed']), str(tmp / f'draw-{k}.cool'),
                  weight_attrs(coolers[s], p['weight'])) for k, s in enumerate(names)]
        workers = min(nproc, len(tasks))
        if workers > 1:
            # each map is drawn with its own seeded stream and fitted genome-wide on one process (the weights of any
            # process count), so a map drawn in a spawned worker is the map drawn in the serial loop
            import multiprocess
            with multiprocess.get_context('spawn').Pool(workers) as pool:
                done = pool.map(M.draw_balanced, tasks, chunksize=1)
        else:
            done = map(M.draw_balanced, tasks)
        drawn = {}
        for s, task, (counts, kw, converged) in zip(names, tasks, done):
            drawn[s] = cooler.Cooler(task[3])
            draws.append(dict(sample=s, depth_seed=int(p['depth_seed']), **counts,
                              balance=str(kw), converged=str(converged)))
        depth_rows, _ = Q.scc_rows(drawn, names, chroms, 'weight', int(p['max_dist']), h, 'depth', nproc)
        rows += depth_rows
        for k in range(len(names)):
            (tmp / f'draw-{k}.cool').unlink(missing_ok=True)
        pd.DataFrame(draws).to_csv(out / 'draws.tsv', sep='\t', index=False)
        tables['draws'] = out / 'draws.tsv'
    scc = pd.DataFrame(rows).reindex(columns=['branch', 'sample_a', 'sample_b', 'chrom', 'scc', 'chrom_length',
                                              'not_evaluable', 'left_out'])
    scc.to_csv(out / 'scc.tsv', sep='\t', index=False, float_format='%.17g')
    tables['scc'] = out / 'scc.tsv'
    genome = scc.loc[scc.chrom.eq('ALL')]
    notes = []
    for branch, part in genome.groupby('branch', sort=False):
        notes.append(f'{branch}: genome-wide SCC of {len(part)} pairs from {part.scc.min():.4f} to {part.scc.max():.4f}')
    if short:
        notes.append('left out of the genome-wide SCC: ' + '; '.join(f'{c} ({v})' for c, v in short.items()))
    if skipped_draw:
        notes.append('equal depth not drawn: ' + ', '.join(skipped_draw) + ' store fractional counts (already normalized), '
                     'and thinning to a common depth needs integer read counts; the rows are at full depth only')
    if draws:
        notes.append(f'equal depth: every map drawn to {draws[0]["target"]:,} contacts (the smallest), seed {p["depth_seed"]}')
    facts = dict(bin_size=res, h=h, h_rule=h_rule, max_dist=int(p['max_dist']), chroms=chroms, weight=p['weight'],
                 samples=names, equal_depth=bool(p['equal_depth']), equal_depth_skipped_fractional=skipped_draw, processes=nproc, aggregation='chromosome-length-weighted mean',
                 missing_weight_policy='non-finite balanced pixels set to 0 before smoothing', seconds=timer.seconds())
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
