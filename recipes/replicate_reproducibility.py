"""replicate_reproducibility: 3DChromatin_ReplicateQC (Yardimci et al. 2019; the copy CustardPy 3.6.1 ships and runs
through run_3DChromatin_ReplicateQC.sh) on every pair of the given maps: GenomeDISCO, HiC-Spector and QuASAR-Rep per
pair and chromosome, the tool's genome-wide value, and QuASAR-QC per map. HiCRep SCC is replicate_scc's.

Inputs: maps [{label, path, group}]. Params: resolution, chroms, tmin, tmax, genomedisco_norm, remove_diagonal,
transition, subsampling, spector_n, quasar_rebinning, weight (see measures/replicate_reproducibility.yaml).

The maps are written in the tool's input format (one gzipped file per map, `chrom bin chrom bin count` with the bin
named by its start, intra-chromosomal pixels of the chosen chromosomes; bins `chrom start start+res start` as CustardPy's
generate_binlist_from_gtfile.py writes them), then the tool runs its own steps: preprocess one map and part (its
QuASAR transform, its edges by chromosome) a run and qc (QuASAR-QC) one map a run (each map's data and scores are its
own files), concordance for GenomeDISCO and
HiC-Spector one run a pair, method and chromosome (each pair's file is their lines in the tool's chromosome order),
side by side up to the job's cores, and for QuASAR-Rep all pairs in one call (they share each sample's HDF5
transform). The values are
read from results/ with the precision the tool writes there (GenomeDISCO and HiC-Spector 3 decimals, QuASAR 6). ALL
is the tool's summary rule untruncated: the mean of every line of a pair's (or sample's) results, which for QuASAR
includes hifive's all-chromosome score (chrAll); that score alone is in the summary's *_all_chromosomes columns.

Outputs: scores.tsv (sample_a, sample_b, chrom or ALL, genomedisco, hic_spector, quasar_rep), quality.tsv (sample,
chrom or ALL, quasar_qc), summary.tsv (one row per pair: the genome-wide values)."""
import gzip
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _hic import Timer, read_job, select_chroms, write_result

TOOL = '/opt/micromamba/envs/ReplicateQC/bin/3DChromatin_ReplicateQC'
METHODS = 'GenomeDISCO,HiC-Spector,QuASAR-Rep,QuASAR-QC'
COLUMNS = {'GenomeDISCO': 'genomedisco', 'HiC-Spector': 'hic_spector', 'QuASAR-Rep': 'quasar_rep'}


def tool_name(chrom):
    """The tool prefixes chr to every name (awk '{print "chr"$1}' | sed s/chrchr/chr/)."""
    return chrom if chrom.startswith('chr') else 'chr' + chrom


def write_map(clr, chroms, path):
    starts = clr.bins()['start'][:].to_numpy()
    with gzip.open(path, 'wt', compresslevel=1) as fh:
        for chrom in chroms:
            pix = clr.matrix(balance=False, as_pixels=True).fetch(chrom)
            if pix.empty:
                continue
            a = starts[pix.bin1_id.to_numpy()]
            b = starts[pix.bin2_id.to_numpy()]
            frame = pd.DataFrame({'c1': chrom, 'b1': a, 'c2': chrom, 'b2': b, 'v': pix['count'].to_numpy()})
            frame = frame.loc[frame.v > 0]
            fh.write(frame.to_csv(sep='\t', header=False, index=False))


def write_bins(clr, chroms, path):
    """CustardPy's generate_binlist_from_gtfile.py: `chrom start start+resolution start` for start in 0, res, ...
    below the length (the last bin's end is not clipped; QuASAR's partition reads it)."""
    res = int(clr.binsize)
    with gzip.open(path, 'wt') as fh:
        for chrom in chroms:
            s = np.arange(0, int(clr.chromsizes[chrom]), res)
            fh.write(pd.DataFrame({'c': chrom, 's': s, 'e': s + res, 'n': s}).to_csv(sep='\t', header=False, index=False))


def run(cmd, log, cwd):
    with open(log, 'a') as fh:
        fh.write('$ ' + ' '.join(cmd) + '\n')
        fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=cwd)
    if r.returncode:
        tail = Path(log).read_text().splitlines()[-15:]
        raise RuntimeError(f'3DChromatin_ReplicateQC {cmd[1]} failed (exit {r.returncode}); last lines of {log}:\n'
                           + '\n'.join(tail))


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    members = sorted(job['inputs']['maps'], key=lambda m: m['label'])
    if len(members) < 2:
        raise ValueError('reproducibility compares maps: give at least two samples')
    names = [m['label'] for m in members]
    bad = [n for n in names if not n.replace('_', '').replace('-', '').replace('.', '').isalnum()]
    if bad:
        raise ValueError(f'sample labels {bad} hold characters the tool splits on; use letters, digits, _ - .')
    coolers = {m['label']: cooler.Cooler(m['path']) for m in members}
    first = coolers[names[0]]
    res = int(first.binsize)
    if p['resolution'] is not None and res != int(p['resolution']):
        raise ValueError(f'{members[0]["path"]} has {res} bp bins, resolution={p["resolution"]} was asked')
    for s, c in coolers.items():
        if int(c.binsize) != res or list(c.chromnames) != list(first.chromnames):
            raise ValueError(f'{s} has other bins than {names[0]}: the tool compares maps on one bin table')
    if str(p['weight']).upper() != 'NONE':
        raise ValueError('the tool reads contact counts (GenomeDISCO normalizes them itself, sqrtvc); weight is NONE')
    chroms = list(first.chromnames) if p['chroms'] == 'all' else select_chroms(first, p['chroms'])
    if not chroms:
        raise ValueError(f'chroms={p["chroms"]!r} selects no chromosome')
    renamed = {tool_name(c): c for c in chroms}
    if len(renamed) != len(chroms):
        raise ValueError('two chromosomes get one name once the tool prefixes chr; rename the map')
    work = Path(job.get('tmp', out)) / 'replicateqc'
    work.mkdir(parents=True, exist_ok=True)
    log = out / 'replicateqc.log'
    inputs = work / 'inputs'
    inputs.mkdir(exist_ok=True)
    write_bins(first, chroms, inputs / 'bins.bed.gz')
    pairs = list(combinations(names, 2))
    with open(inputs / 'pairs.tsv', 'w') as fh:
        fh.writelines(f'{a}\t{b}\n' for a, b in pairs)
    params = {'GenomeDISCO|subsampling': p['subsampling'], 'GenomeDISCO|tmin': int(p['tmin']),
              'GenomeDISCO|tmax': int(p['tmax']), 'GenomeDISCO|norm': p['genomedisco_norm'],
              'GenomeDISCO|scoresByStep': 'no', 'GenomeDISCO|removeDiag': 'yes' if p['remove_diagonal'] else 'no',
              'GenomeDISCO|transition': 'yes' if p['transition'] else 'no', 'HiCRep|h': 5, 'HiCRep|maxdist': 5000000,
              'HiC-Spector|n': int(p['spector_n']), 'QuASAR|rebinning': p['quasar_rebinning'],
              'SGE|text': '"-l h_vmem=3G"', 'slurm|text': '"--mem 3G"'}
    (inputs / 'parameters.txt').write_text(''.join(f'{k}\t{v}\n' for k, v in params.items()))
    od = work / 'out'
    subset = ','.join(renamed)
    env_cmd = [TOOL]
    os.environ['MPLCONFIGDIR'] = str(work / 'mpl')
    common = ['--outdir', str(od), '--methods', METHODS, '--subset_chromosomes', subset]
    nproc = max(1, int(job.get('nproc') or 1))
    sample_files = []
    for k, s in enumerate(names):
        f = inputs / f'sample-{k}.tsv'
        f.write_text(f'{s}\t{inputs / f"{s}.gz"}\n')
        sample_files.append(f)

    # the tool's preprocess goes map by map and, for each, makes its QuASAR transform and then its edges split by
    # chromosome, writing the shared files (bins by chromosome, partition, resolution) on each run; here each map's
    # QuASAR part and its other part are runs of their own, in folders of their own, side by side up to the job's cores
    parts = {'quasar': 'QuASAR-QC,QuASAR-Rep', 'split': 'GenomeDISCO,HiC-Spector'}

    def prepare(task):
        k, part = task
        run(env_cmd + ['preprocess', '--metadata_samples', str(sample_files[k]), '--bins', str(inputs / 'bins.bed.gz'),
                       '--parameters_file', str(inputs / 'parameters.txt'), '--outdir', str(work / f'prep-{k}-{part}'),
                       '--methods', parts[part], '--subset_chromosomes', subset], work / f'preprocess-{k}-{part}.log',
            work)

    def quality(k):
        run(env_cmd + ['qc', '--metadata_samples', str(sample_files[k])] + common, work / f'qc-{k}.log', work)

    with ThreadPoolExecutor(max_workers=min(nproc, len(names))) as pool:     # the maps in the tool's format
        list(pool.map(lambda k: write_map(coolers[names[k]], chroms, inputs / f'{names[k]}.gz'), range(len(names))))
    prep_tasks = [(k, part) for k in range(len(names)) for part in parts]
    with ThreadPoolExecutor(max_workers=min(nproc, len(prep_tasks))) as pool:
        list(pool.map(prepare, prep_tasks))
    # one folder: the first map's split run (bins by chromosome, resolution, parameters) and every map's own data
    shutil.move(str(work / 'prep-0-split'), str(od))
    (od / 'data' / 'forQuASAR').mkdir(exist_ok=True)
    shutil.move(str(work / 'prep-0-quasar' / 'data' / 'forQuASAR' / 'nodes.partition'),
                str(od / 'data' / 'forQuASAR' / 'nodes.partition'))
    for k, s in enumerate(names):
        if k:
            shutil.move(str(work / f'prep-{k}-split' / 'data' / 'edges' / s), str(od / 'data' / 'edges' / s))
        shutil.move(str(work / f'prep-{k}-quasar' / 'data' / 'forQuASAR' / f'{s}.quasar_transform'),
                    str(od / 'data' / 'forQuASAR' / f'{s}.quasar_transform'))
    for k, part in prep_tasks:
        shutil.rmtree(work / f'prep-{k}-{part}', ignore_errors=True)
    with ThreadPoolExecutor(max_workers=min(nproc, len(names))) as pool:
        list(pool.map(quality, range(len(names))))
    with open(log, 'a') as fh:
        for name in [f'preprocess-{k}-{part}' for k, part in prep_tasks] + [f'qc-{k}' for k in range(len(names))]:
            fh.write((work / f'{name}.log').read_text())
    split = od / 'scripts' / 'split'
    if split.exists():
        subprocess.run(['rm', '-r', str(split)], check=True)
    pair_files = []
    for k, (a, b) in enumerate(pairs):
        f = inputs / f'pair-{k}.tsv'
        f.write_text(f'{a}\t{b}\n')
        pair_files.append(f)

    # GenomeDISCO and HiC-Spector: the tool goes through a pair's chromosomes one after another, appending each
    # chromosome's line to the pair's file; here every pair, method and chromosome is one run in a folder of its own
    # (the data linked, its own results and scripts), side by side up to the job's cores, and each pair's file is
    # those lines in the tool's chromosome order (chromosomes.gz): the file the tool writes in one run
    with gzip.open(od / 'data' / 'metadata' / 'chromosomes.gz', 'rt') as fh:
        order = [c for c in (line.strip() for line in fh) if c in renamed]
    tasks = [(k, method, c) for k in range(len(pairs)) for method in ('GenomeDISCO', 'HiC-Spector') for c in order]

    def concord(task):
        k, method, c = task
        here = work / 'concordance' / f'{k}-{method}-{c}'
        here.mkdir(parents=True)
        (here / 'data').symlink_to(od / 'data')
        shutil.copy(od / 'parameters.txt', here / 'parameters.txt')
        run(env_cmd + ['concordance', '--metadata_pairs', str(pair_files[k]), '--concise_analysis', '--outdir',
                       str(here), '--methods', method, '--subset_chromosomes', c], here / 'concordance.log', work)

    with ThreadPoolExecutor(max_workers=min(nproc, len(tasks))) as pool:
        list(pool.map(concord, tasks))
    for k, (a, b) in enumerate(pairs):
        for method in ('GenomeDISCO', 'HiC-Spector'):
            parts = [work / 'concordance' / f'{k}-{method}-{c}' / 'results' / 'reproducibility' / method / f'{a}.vs.{b}.txt'
                     for c in order]
            parts = [x for x in parts if x.is_file()]
            if parts:
                target = od / 'results' / 'reproducibility' / method / f'{a}.vs.{b}.txt'
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(''.join(x.read_text() for x in parts))
    with open(log, 'a') as fh:
        for task in tasks:
            fh.write((work / 'concordance' / '{}-{}-{}'.format(*task) / 'concordance.log').read_text())
    # QuASAR-Rep opens every sample's HDF5 transform, so its pairs run in one call, one after another, as the tool
    # runs them
    run(env_cmd + ['concordance', '--metadata_pairs', str(inputs / 'pairs.tsv'), '--concise_analysis', '--outdir',
                   str(od), '--methods', 'QuASAR-Rep', '--subset_chromosomes', subset], log, work)
    # The tool's values from results/ (its own files, with the precision it writes there). Its summary step prints
    # 0.001 * int(1000 * mean) of every line of a pair's (or sample's) results: per chromosome that is the chromosome's
    # score; genome-wide the mean over all lines, which for QuASAR includes its all-chromosome line (chrAll) when the
    # tool runs on all chromosomes as run_all does. ALL here is that mean, untruncated; QuASAR's chrAll is kept apart.
    def lines(path):
        return [l.split('\t') for l in path.read_text().splitlines() if l.strip()] if path.exists() else []

    rows, chr_all = {}, {}
    for method, col in COLUMNS.items():
        for a, b in pairs:
            got = lines(od / 'results' / 'reproducibility' / method / f'{a}.vs.{b}.txt')
            vals = []
            for x in got:
                v = float(x[3])
                vals.append(v)
                if x[2] == 'chrAll':
                    chr_all[(a, b)] = v
                else:
                    rows.setdefault((a, b, renamed.get(x[2], x[2])), {})[col] = v
            rows.setdefault((a, b, 'ALL'), {})[col] = float(np.mean(vals)) if vals else np.nan
    order = {c: i for i, c in enumerate(chroms + ['ALL'])}
    scores = pd.DataFrame([{'sample_a': a, 'sample_b': b, 'chrom': c, **{k: d.get(k, np.nan) for k in COLUMNS.values()}}
                           for (a, b, c), d in rows.items()])
    scores = scores.assign(_o=scores.chrom.map(order)).sort_values(['sample_a', 'sample_b', '_o']).drop(columns='_o')
    scores.to_csv(out / 'scores.tsv', sep='\t', index=False)
    qrows, qc_all = [], {}
    for s in names:
        qdir = od / 'results' / 'qc' / s / 'QuASAR-QC'
        vals = []
        for c in list(renamed) + ['chrAll']:
            x = lines(qdir / f'{c}.{s}.scores.txt')
            if not x:
                continue
            v = float(x[0][1])
            vals.append(v)
            if c == 'chrAll':
                qc_all[s] = v
            else:
                qrows.append({'sample': s, 'chrom': renamed[c], 'quasar_qc': v})
        qrows.append({'sample': s, 'chrom': 'ALL', 'quasar_qc': float(np.mean(vals)) if vals else np.nan})
    quality = pd.DataFrame(qrows, columns=['sample', 'chrom', 'quasar_qc'])
    quality.to_csv(out / 'quality.tsv', sep='\t', index=False)
    summ = scores.loc[scores.chrom.eq('ALL')].drop(columns='chrom').reset_index(drop=True)
    qa = quality.loc[quality.chrom.eq('ALL')].set_index('sample').quasar_qc
    summ['quasar_qc_a'] = summ.sample_a.map(qa)
    summ['quasar_qc_b'] = summ.sample_b.map(qa)
    summ['quasar_rep_all_chromosomes'] = [chr_all.get((a, b), np.nan) for a, b in zip(summ.sample_a, summ.sample_b)]
    summ['quasar_qc_all_chromosomes_a'] = summ.sample_a.map(qc_all)
    summ['quasar_qc_all_chromosomes_b'] = summ.sample_b.map(qc_all)
    depth = {s: float(c.info.get('sum', np.nan)) for s, c in coolers.items()}
    summ['depth_ratio'] = [max(depth[a], depth[b]) / min(depth[a], depth[b]) for a, b in zip(summ.sample_a, summ.sample_b)]
    summ.to_csv(out / 'summary.tsv', sep='\t', index=False)
    missing = scores.loc[scores.chrom.ne('ALL'), list(COLUMNS.values())].isna().sum()
    gap = (summ.quasar_rep - summ.quasar_rep_all_chromosomes).abs()
    notes = ['GenomeDISCO, HiC-Spector and QuASAR-Rep are pair scores (1 = the same map); the tool matches depth for '
             'GenomeDISCO only (subsampling to the shallower map per chromosome); HiC-Spector and QuASAR-Rep are '
             'computed at the maps\' own depth, so read pairs of similar depth_ratio together. HiCRep SCC is '
             'replicate_scc\'s.',
             'ALL is the genome-wide value as the tool\'s summary computes it, the mean of the per-chromosome scores, '
             'untruncated (the tool prints 0.001 x int(1000 x value)); GenomeDISCO and HiC-Spector per chromosome have '
             'the 3 decimals the tool writes.']
    if chr_all:
        notes.append(f'QuASAR-Rep and QuASAR-QC ALL also average in hifive\'s all-chromosome score (chrAll) as one of '
                     f'the entries, as the tool\'s summary does; its README describes the genome-wide QuASAR as the '
                     f'all-chromosome score alone, given in quasar_rep_all_chromosomes and quasar_qc_all_chromosomes_* '
                     f'(QuASAR-Rep differs by up to {gap.max():.3g} over the {len(summ)} pairs here); decide for your '
                     'analysis which one to read.')
    if missing.any():
        notes.append(f'per-chromosome scores the tool did not write: {missing[missing > 0].to_dict()}')
    facts = {'bin_size': res, 'chroms': chroms, 'pairs': [list(x) for x in pairs], 'parameters_file': params,
             'depth': depth, 'seconds': timer.seconds(), 'processes': min(nproc, max(len(tasks), len(names))),
             'tool': '3DChromatin_ReplicateQC (CustardPy 3.6.1 image, env ReplicateQC: GenomeDISCO, HiC-Spector, '
                     'hifive 1.5.6 QuASAR) preprocess / qc / concordance / summary'}
    write_result(job, tables={'scores': out / 'scores.tsv', 'quality': out / 'quality.tsv',
                              'summary': out / 'summary.tsv'}, facts=facts, notes=notes,
                 files={'log': log})


if __name__ == '__main__':
    main()
