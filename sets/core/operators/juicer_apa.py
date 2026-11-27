"""loop_pileup, method juicer_apa: Juicer APA (juicer_tools 1.22.01 apa) on one sample's .hic at fixed loops, in the
CustardPy image.

The quantity is the one loop_pileup's cooltools method reads as apa_p2ll (the balanced observed windows of +-window
bins summed over the loops at least min_peak_distance bins apart, the central pixel over the mean of the lower-left
corner box): on the same loops, raw counts give Juicer's -k NONE number exactly and Juicer's own KR vector gives its
-k KR number to 7e-9 (references/loop_apa_juicer/comparison.tsv). What differs between the two methods is the
normalization the map is read with (Juicer's vector from the .hic here, the cooler's balancing column there).

The loops are handed to Juicer whole (its own size filter, -n, decides which are used; it has no upper distance by
default). Juicer's measures.txt (P2LL, P2M, P2UL, P2UR, P2LR, ZscoreLL) becomes the summary, its genome-wide APA.txt
(the summed matrix) the cells. They are written under result/juicer_apa/, apart from the cooltools method's
result/measure_loops/, so the two methods' tables never share a delivered folder."""
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import one, outputs, read_table, write_table

BEDPE = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']
METRICS = {'P2LL': 'apa_p2ll', 'P2M': 'apa_p2m', 'P2UL': 'apa_p2ul', 'P2UR': 'apa_p2ur', 'P2LR': 'apa_p2lr',
           'ZscoreLL': 'apa_zscore_ll'}
SUMMARY_COLUMNS = ['sample', 'condition', 'replicate', 'metric', 'value', 'set_id', 'n_features', 'n_eligible',
                   'n_valid', 'n_total', 'common_support_id', 'chrom', 'start', 'end', 'is', 'not_evaluable']
CELL_COLUMNS = ['set_id', 'sample', 'offset_x', 'offset_y', 'value_sum', 'n_valid', 'value_mean']


def read_matrix(path):
    """Juicer's APA.txt: one bracketed, comma-separated row per line."""
    rows = [[float(x) for x in line.strip().strip('[]').split(',')] for line in Path(path).read_text().splitlines() if line.strip()]
    return np.asarray(rows)


def read_measures(path):
    return {k: float(v) for k, v in (line.split('\t') for line in Path(path).read_text().splitlines() if line.strip())}


def eligible(loops, resolution, min_distance):
    """The loops Juicer's size filter keeps (APAUtils.filterFeaturesBySize): cis, round(|mid2 - mid1| / bin) >= -n."""
    mid1 = (loops.start1 + loops.end1) // 2
    mid2 = (loops.start2 + loops.end2) // 2
    apart = ((mid2 - mid1).abs() / resolution).round()
    return loops.chrom1.eq(loops.chrom2) & apart.ge(min_distance)


def run(ctx, inputs, params):
    hic, loop_obj = one(inputs, 'hic'), one(inputs, 'loops')
    facts = hic.facts
    resolution, norm = int(params['resolution']), params['normalization']
    if resolution not in {int(r) for r in facts['resolutions']}:
        raise ValueError(f"Juicer APA runs at a resolution stored in the .hic; {facts['sample']} has no {resolution} "
                         f"(it has {sorted(int(r) for r in facts['resolutions'])})")
    if norm not in facts['normalizations']:
        raise ValueError(f"the .hic of {facts['sample']} has no normalization {norm} (it has {facts['normalizations']}); "
                         "Juicer APA reads the map with the normalization asked for")
    sizes = {str(c): int(n) for c, n in facts['reference']['chroms']}
    loops = read_table(loop_obj.path)[0][BEDPE].copy()
    loops[['chrom1', 'chrom2']] = loops[['chrom1', 'chrom2']].astype(str)
    present = set(loops.chrom1) | set(loops.chrom2)
    chroms = [str(c) for c in params['chroms']] or [c for c in sizes if c in present] + sorted(present - set(sizes))
    unknown = sorted(set(chroms) - set(sizes))
    if unknown:
        raise ValueError(f"chromosomes {unknown} are not in the .hic of {facts['sample']} ({', '.join(sizes)}): the loop "
                         "set and the .hic must name chromosomes the same way")
    loops = loops.loc[loops.chrom1.isin(chroms) & loops.chrom2.isin(chroms)].drop_duplicates().reset_index(drop=True)
    kept = eligible(loops, resolution, params['min_peak_distance'])
    if not kept.any():
        raise ValueError(f"no loop of the {len(loops)} on {', '.join(chroms)} is at least {params['min_peak_distance']} "
                         f"bins of {resolution} bp apart, the loops Juicer APA aggregates (-n)")
    work = Path(ctx.tmp) / 'apa'
    work.mkdir(parents=True, exist_ok=True)
    peaks = work / 'loops.bedpe'
    with peaks.open('w') as sink:
        sink.write('#chr1\tx1\tx2\tchr2\ty1\ty2\n')
        loops.to_csv(sink, sep='\t', header=False, index=False)
    out = work / 'out'
    fields = dict(tmp=work, hic=hic.path, loops=peaks, out=out, resolution=resolution, normalization=norm,
                  window=int(params['window']), min_peak_distance=int(params['min_peak_distance']), chroms=','.join(chroms))
    log, command = ctx.container.run('apa', fields, read=[hic.path], log_name='apa')
    gw = out / str(resolution) / 'gw'
    if not (gw / 'measures.txt').is_file():
        raise ctx.container.error(f"juicer_tools apa wrote no {resolution}/gw/measures.txt for {facts['sample']}", log)
    measures, matrix = read_measures(gw / 'measures.txt'), read_matrix(gw / 'APA.txt')
    width = 2 * int(params['window']) + 1
    if matrix.shape != (width, width):
        raise ValueError(f'juicer_tools apa wrote a {matrix.shape} APA matrix, not {width} x {width}')
    n = int(kept.sum())
    base = dict(sample=facts['sample'], condition=facts.get('condition'), replicate=facts.get('replicate'), set_id=None,
                n_features=len(loops), n_eligible=n, n_valid=n, n_total=len(loops), common_support_id='',
                not_evaluable='')
    summary = pd.DataFrame([dict(base, metric=METRICS[k], value=v) for k, v in measures.items() if k in METRICS],
                           columns=SUMMARY_COLUMNS)
    half = width // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    cells = pd.DataFrame(dict(set_id=None, sample=facts['sample'], offset_x=xx.ravel(), offset_y=yy.ravel(),
                              value_sum=matrix.ravel(), n_valid=n, value_mean=matrix.ravel() / n), columns=CELL_COLUMNS)
    key = params.get('result_key') or 'primary'
    where = f"result/juicer_apa/{key}/{facts['sample']}/"
    run_facts = dict(sample=facts['sample'], condition=facts.get('condition'), replicate=facts.get('replicate'),
                     reference=facts.get('reference'), binning={'bin_size': resolution}, reference_set=loop_obj.object_id,
                     measured_samples=[facts['sample']], source_hic=hic.object_id, method='juicer_apa',
                     normalization=norm, parameters=params,
                     statistic='Juicer APA: loop windows summed over the loops at least min_peak_distance bins apart; '
                               'P2LL = central pixel / mean of the lower-left corner box')
    files = {name: write_table(ctx, where + name + '.parquet', frame, run_facts, tsv=True)
             for name, frame in (('summary', summary), ('cells', cells))}
    return outputs(files, facts={name: run_facts for name in files},
                   stats={'n_features': len(loops), 'n_eligible': n,
                          'settings': {'loop distance range': f"{params['min_peak_distance']} bins to no upper limit"},
                          'container_commands': {'apa': ' '.join(map(str, command))}})
