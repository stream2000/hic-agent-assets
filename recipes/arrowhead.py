"""arrowhead_domains: one sample's contact domains called by Juicer Arrowhead on its .hic (juicer_tools 1.22.01, Rao et
al. 2014), as the lab pipeline calls it, and optionally which of them are loop domains.

Inputs: hic (the .hic path from the registry), or else map (a cooler layer at `resolution`: the maps of an equal-depth
branch, and the full-depth maps they are drawn from); loops (optional): the sample's loop calls as BEDPE (chrom1 start1
end1 chrom2 start2 end2 ...; Juicer merged_loops.bedpe, loop_calls loops, any table with these columns; header or not).
Params: resolution, normalization (auto | SCALE | KR | VC | VC_SQRT), matrix_size, chroms, max_corner_offset,
corner_length_fraction.

Steps:
0. a cooler (no .hic): its raw cis pixels go through Juicer pre with KR at `resolution` (_hiccups.prepare_cooler, the
   loop_calls route), and that .hic is called;
1. the .hic must hold `resolution` and the normalization; auto is SCALE when the .hic has it, else KR, else the
   call fails;
2. java -Xmx12g -jar juicer_tools.1.22.01.jar arrowhead [-c chroms] -m matrix_size -r resolution --threads n -k norm
   --ignore-sparsity <hic> <dir>; chroms all calls every chromosome of the .hic (Juicer's default, no -c);
3. <res>_blocks.bedpe row for row as domains.tsv (chrom start end and Arrowhead's corner score, upper/lower variance and
   sign columns). An exit 0 that says `0 domains written to file` is an empty call set (stated), any other failure is
   an error; never a partial result;
4. with loops: the corner rule of Rao 2014 / Rao 2017 (_domains.corner_pairs): a domain is a loop domain when a cis
   loop's two anchors lie within min(max_corner_offset, corner_length_fraction x domain length) of its start and end
   corner (distance from the corner coordinate to the anchor bin, 0 inside it).

Outputs: domains.tsv; summary.tsv (one row: n_domains, length quartiles, mean, coverage_bp, and with loops
n_loop_domains, loop_domain_fraction, n_corner_loops); with loops corner_loops.tsv (the loops at a domain corner)."""
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import _hiccups
from _domains import corner_pairs
from _hic import (Timer, joined_chroms, joined_left_out, name_map, part_counts, read_job, select_chroms, split_parts,
                  write_result)

JAR = '/opt/juicer/juicer_tools.1.22.01.jar'
# 12 GB: the JVM grows to its heap; with -Xmx16g the call on the pooled Rao 2017 HCT116 RAD21 .hic at 25 kb peaked at
# 15.9 GB resident. The heap changes memory only, not the calls.
HEAP = '-Xmx12g'
ZERO = re.compile(r'\b0 domains written to file')
COLUMNS = ['chrom', 'start', 'end', 'corner_score', 'uvar', 'lvar', 'usign', 'lsign']


def hic_layout(path, resolution):
    import hictkpy
    resolutions = [int(r) for r in hictkpy.MultiResFile(path).resolutions()]
    if int(resolution) not in resolutions:
        raise ValueError(f'the .hic has no {resolution} bp resolution (it has {resolutions})')
    f = hictkpy.File(path, int(resolution))
    return {str(k): int(v) for k, v in f.chromosomes().items() if str(k).lower() != 'all'}, list(f.avail_normalizations())


def choose_norm(asked, available):
    if asked == 'auto':
        for n in ('SCALE', 'KR'):
            if n in available:
                return n, f'auto: {n} (the .hic holds {available})'
        raise ValueError(f'normalization auto needs SCALE or KR in the .hic; it holds {available}; give normalization=')
    if asked not in available:
        raise ValueError(f'the .hic has no normalization {asked} (it holds {available})')
    return asked, 'as given'


def from_cooler(uri, res, asked, tmp, out):
    """(.hic path, {facts, notes}) of a cooler layer at `res` through Juicer pre (raw cis pixels, -k KR, or the
    normalization asked), the route loop_calls takes for a cooler."""
    if not uri:
        raise ValueError("arrowhead_domains needs the sample's .hic or a cooler layer (map)")
    import cooler
    binsize = cooler.Cooler(uri).binsize
    if binsize != res:
        raise ValueError(f'Arrowhead on a cooler reads the raw counts of its {res} bp layer; the map is at {binsize} bp')
    norm = 'KR' if asked == 'auto' else asked
    with open(out / 'pre.log', 'w') as log:
        hic, plan, gaps, notes = _hiccups.prepare_cooler(uri, tmp, [res], norm, log)
    notes = list(notes) + [f'no {norm} vector on {g["chrom"] or "every chromosome"} at {_hiccups.kb(g["resolution"])}: '
                           f'{g["because"]}' for g in gaps]
    return hic, {'notes': notes, 'facts': {
        'input': f'raw cis pixels of the {res} bp cooler layer, Juicer pre -d -k {norm} -r {res}',
        'java_heap_pre_gb': plan['heap_gb'], 'cis_pixels': plan['cis_pixels'],
        **({'not_normalized': gaps} if gaps else {})}}


def run_arrowhead(command, blocks, log):
    with open(log, 'w') as sink:
        proc = subprocess.run(command, stdout=sink, stderr=subprocess.STDOUT, text=True)
    text = Path(log).read_text(errors='replace')
    if proc.returncode == 0 and not blocks.is_file() and ZERO.search(text):
        return []
    if proc.returncode or not blocks.is_file():
        raise RuntimeError(f'juicer_tools arrowhead exited with code {proc.returncode}'
                           + ('' if blocks.is_file() else f' and wrote no {blocks.name}') + f'; last lines:\n'
                           + '\n'.join(text.splitlines()[-15:]))
    return [l for l in blocks.read_text().splitlines() if l.strip() and not l.startswith('#')]


def read_loops(path):
    """chrom1 start1 end1 chrom2 start2 end2 of a BEDPE (Juicer's '#chr1 x1 x2 chr2 y1 y2' header, a named header, or none)."""
    first = Path(path).read_text().splitlines()[0].split('\t')
    if first[0].lstrip('#') in ('chrom1', 'chr1') and not first[1].isdigit():
        t = pd.read_csv(path, sep='\t', comment=None, dtype=str)
        t = t[~t.iloc[:, 0].str.startswith('#')]
        t = t.iloc[:, :6]
    else:
        t = pd.read_csv(path, sep='\t', header=None, comment='#', dtype=str).iloc[:, :6]
    t.columns = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
    for c in ('start1', 'end1', 'start2', 'end2'):
        t[c] = pd.to_numeric(t[c]).astype('int64')
    return t.reset_index(drop=True)


def coverage(dom):
    total = 0
    for _, g in dom.groupby('chrom', sort=False):
        end = -1
        for s, e in sorted(zip(g.start, g.end)):
            if s >= end:
                total += e - s
                end = e
            elif e > end:
                total += e - end
                end = e
    return int(total)


def corner_rule(dom, loops, job, max_offset, fraction):
    """The loop domains (Rao 2014 / 2017 corner rule, _domains.corner_pairs), read on the chromosomes the loops' call
    read too (joined_inputs): a domain where no loop was looked for is not a domain without a corner loop, so it is
    left out of the fraction (n_corner_loops and loop_domain empty). Sets dom's n_corner_loops and loop_domain; returns
    (the loops at a corner, facts joined_chroms, the summary's loop counts with chroms_left_out)."""
    kept, joined = joined_chroms(job, {'domains': dom.chrom, 'loops': (loops.chrom1, loops.chrom2)})
    read, loops = dom.loc[kept['domains']], loops.loc[kept['loops']]
    pairs = corner_pairs(read, loops, max_offset, fraction)
    per_dom = pairs.groupby('domain').size()
    dom['n_corner_loops'] = pd.Series(read.index.map(per_dom).fillna(0).astype(int), index=read.index).reindex(
        dom.index).astype('Int64')
    dom['loop_domain'] = (dom.n_corner_loops > 0).astype('boolean')
    per_loop = pairs.groupby('loop').size()
    corner = loops.loc[sorted(per_loop.index)].assign(n_domains=lambda t: t.index.map(per_loop).astype(int))
    n_loop = int(dom.loop_domain.sum())
    counts = {'n_loop_domains': n_loop, 'loop_domain_fraction': n_loop / len(read) if len(read) else np.nan,
              'n_loops': int(len(loops)), 'n_corner_loops': int(len(corner)),
              'chroms_left_out': joined_left_out(dom.chrom, kept['domains'], 'domains', job)}
    return corner, joined, counts


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    inputs, res = job['inputs'] or {}, int(p['resolution'])
    tmp = Path(job.get('tmp', out / 'tmp'))
    tmp.mkdir(parents=True, exist_ok=True)
    notes, facts = [], {}
    hic = inputs.get('hic')
    if not hic:
        hic, route = from_cooler(inputs.get('map'), res, p['normalization'], tmp, out)
        facts.update(route.pop('facts'))
        notes += route['notes']
    sizes, norms = hic_layout(str(hic), res)
    norm, norm_how = choose_norm(p['normalization'], norms)
    spec = p['chroms']
    chroms = None if spec in (None, 'all') else select_chroms(SimpleNamespace(chromnames=list(sizes)), spec)
    if chroms is not None and not chroms:      # an empty -c would read every chromosome
        raise ValueError(f'chroms {spec!r} selects no chromosome of the .hic (it has {list(sizes)[:12]})')
    calls = tmp / 'arrowhead'
    calls.mkdir(parents=True, exist_ok=True)
    command = ['java', f'-Djava.io.tmpdir={tmp}', HEAP, '-jar', JAR, 'arrowhead',
               *(['-c', ','.join(chroms)] if chroms else []), '-m', str(int(p['matrix_size'])), '-r', str(res),
               '--threads', str(int(job.get('nproc', 1))), '-k', norm, '--ignore-sparsity', str(hic), str(calls)]
    lines = run_arrowhead(command, calls / f'{res}_blocks.bedpe', out / 'arrowhead.log')
    if not inputs.get('hic'):
        Path(hic).unlink()
    rows = []
    for line in lines:
        f = line.split('\t')
        rows.append([f[0], int(f[1]), int(f[2]), *[float(x) for x in f[11:16]]])
    dom = pd.DataFrame(rows, columns=COLUMNS)
    if not len(dom):
        notes.append(f'Arrowhead gave 0 domains at {res / 1000:g} kb (exit 0, "0 domains written to file"): the call '
                     'set is empty')
    length = (dom.end - dom.start).to_numpy()
    summary = {'n_domains': int(len(dom)),
               'median_length_bp': float(np.median(length)) if len(dom) else np.nan,
               'mean_length_bp': float(length.mean()) if len(dom) else np.nan,
               'q25_length_bp': float(np.quantile(length, 0.25)) if len(dom) else np.nan,
               'q75_length_bp': float(np.quantile(length, 0.75)) if len(dom) else np.nan,
               'coverage_bp': coverage(dom)}
    tables = {'summary': out / 'summary.tsv', 'domains': out / 'domains.tsv'}
    loops_path = (job['inputs'] or {}).get('loops')
    if loops_path:
        loops = read_loops(loops_path)
        mapping = name_map(pd.unique(pd.concat([loops.chrom1, loops.chrom2]).astype(str)), list(sizes), join=('loops', 'map'))
        loops = loops.assign(chrom1=loops.chrom1.map(mapping), chrom2=loops.chrom2.map(mapping)).dropna(
            subset=['chrom1', 'chrom2'])
        if chroms:
            loops = loops[loops.chrom1.isin(chroms)]
        corner, joined, counts = corner_rule(dom, loops, job, float(p['max_corner_offset']),
                                             float(p['corner_length_fraction']))
        facts.update(joined)
        corner.to_csv(out / 'corner_loops.tsv', sep='\t', index=False)
        tables['corner_loops'] = out / 'corner_loops.tsv'
        summary.update(counts)
        facts['corner_rule'] = (f'loop anchors within min({int(p["max_corner_offset"])} bp, '
                                f'{p["corner_length_fraction"]} x domain length) of the domain start and end; distance '
                                'from the corner coordinate to the anchor bin, 0 inside it; cis loops only')
        facts['loop_chromosome_names'] = {k: v for k, v in mapping.items() if k != v} or 'as given'
    dom.to_csv(out / 'domains.tsv', sep='\t', index=False, float_format='%.17g')
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    per_chrom = dom.groupby('chrom').size().to_dict()
    split = split_parts(chroms if chroms is not None else list(sizes), map_names=list(sizes))
    parts = part_counts(split, n_domains=dom.chrom)
    if parts is not None:       # the count and median length per chromosome part (the autosomes and X apart)
        on = [dom.chrom.astype(str).isin(m) for m in split.values()]
        parts['median_length_bp'] = [float(np.median(length[o.to_numpy()])) if o.any() else np.nan for o in on]
        parts.to_csv(out / 'parts.tsv', sep='\t', index=False, float_format='%.17g')
        tables['parts'] = out / 'parts.tsv'
    nested = any((g.sort_values('start').start.to_numpy()[1:] < g.sort_values('start').end.to_numpy()[:-1]).any()
                 for _, g in dom.groupby('chrom'))
    if nested:
        notes.append('Arrowhead domains nest and need not tile the genome; coverage_bp counts covered bases once')
    facts.update({'caller': 'juicer_tools 1.22.01 arrowhead', 'resolution': res, 'normalization': norm,
                  'normalization_choice': norm_how, 'matrix_size': int(p['matrix_size']),
                  'chroms': chroms or 'all chromosomes of the .hic (no -c)', 'domains_per_chromosome': per_chrom,
                  'command': ' '.join(command[:-2]) + ' <hic> <dir>', 'java_heap': HEAP, 'seconds': timer.seconds()})
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
