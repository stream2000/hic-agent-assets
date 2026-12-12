"""boundary_clustering: custardpy_clustering_boundary (custardpy 0.9.2) on the samples' multiscale_insulation tracks at
a fixed boundary set: each boundary's mean CustardPy score per sample, the boundaries kept by the script's mean
filter, the difference of every sample from the reference sample, the script's four labels and Ward clusters.

Inputs: tracks (multiscale_insulation results, group: [{label, path, group}]), boundaries (BED or headed table).
Params: reference_sample, distance, mean_score_min, delta, reference_score_max, n_clusters, missing_score.

As the script (annotate_boundary_genome, get_averaged_insulation_score_for_boundaries, annotate_boundary,
plot_heatmap_diffsamples):
- a boundary's score in a sample = the mean of the track's 500 kb scores at bins whose start lies in [start, end),
  bins without a score read as 0 (the script's value there) unless missing_score=skip;
- boundaries whose mean over the samples is not above mean_score_min (0.3) are dropped;
- diff = sample - reference sample; label (first match; empty with one other sample, where the script's majority is 0
  and it labels every boundary Gain: an intentional deviation): Gain when at least int(n/2) of the n other samples have
  diff <= -delta, Loss when at least int(n/2) have diff > delta, Non-boundary when the reference score >= 0.8, else
  Robust;
- Ward linkage (scipy) of the boundaries on their diff vectors over all chromosomes, cut into n_clusters (maxclust).

Outputs: boundaries.tsv (per boundary), scores.tsv (per boundary and sample), clusters.tsv (per cluster: size, mean
diff per sample), summary.tsv (one row)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

from _hic import Timer, align_chroms, read_job, write_result

LABELS = ['Gain', 'Loss', 'Non-boundary', 'Robust']


def read_boundaries(path):
    path = Path(path)
    first = path.read_text().splitlines()[:1]
    cols = first[0].split('\t') if first else []
    if cols[:3] in (['chrom', 'start', 'end'], ['chromosome', 'start', 'end']):
        t = pd.read_csv(path, sep='\t').iloc[:, :3]
    else:
        t = pd.read_csv(path, sep='\t', header=None, comment='#').iloc[:, :3]
    t.columns = ['chrom', 'start', 'end']
    return t.astype({'start': 'int64', 'end': 'int64'}).reset_index(drop=True)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    tracks = job['inputs']['tracks']
    labels = [t['label'] for t in tracks]
    ref = p.get('reference_sample')
    if ref not in labels:
        raise ValueError(f'reference_sample names the sample the others are compared with (the script\'s first '
                         f'input); give one of {labels}, not {ref!r}')
    order = [ref] + [l for l in labels if l != ref]
    others = order[1:]
    if not others:
        raise ValueError('give at least two samples: the reference and one or more others')
    distance, missing = int(p['distance']), str(p['missing_score'])
    if missing not in ('zero', 'skip'):
        raise ValueError(f"missing_score is zero (the script) or skip, not {missing!r}")
    scores = {}
    for t in tracks:
        tr = pd.read_csv(t['path'], sep='\t')
        if 'insulation_score' not in tr.columns:
            raise ValueError(f'{t["label"]}: the track has no insulation_score column; give multiscale_insulation results')
        if 'distance_bp' in tr.columns and int(tr.distance_bp.iloc[0]) != distance:
            raise ValueError(f'{t["label"]}: the track is at distance {int(tr.distance_bp.iloc[0])}, the script reads '
                             f'{distance}; make multiscale_insulation with distance={distance}')
        v = tr.insulation_score.astype(float)
        scores[t['label']] = tr.assign(score=v.fillna(0.0) if missing == 'zero' else v)[['chrom', 'start', 'score']]
    bnd = read_boundaries(job['inputs']['boundaries'])
    chroms = list(scores[ref].chrom.astype(str).unique())
    scores = {l: align_chroms(t, chroms, (l, ref)) for l, t in scores.items()}
    bnd = align_chroms(bnd, chroms, ('boundaries', ref))
    left_out = int((~bnd.chrom.isin(chroms)).sum())
    bnd = bnd.loc[bnd.chrom.isin(chroms)].reset_index(drop=True)
    rows = []
    for chrom in chroms:
        b = bnd.loc[bnd.chrom.eq(chrom)]
        tabs = {l: scores[l].loc[scores[l].chrom.eq(chrom)] for l in order}
        for r in b.itertuples():
            vals = {}
            for l in order:
                t = tabs[l]
                sel = t.score[(t.start >= r.start) & (t.start < r.end)]
                vals[l] = float(sel.mean()) if len(sel) else np.nan
            rows.append({'chrom': chrom, 'start': int(r.start), 'end': int(r.end), **vals})
    table = pd.DataFrame(rows, columns=['chrom', 'start', 'end'] + order)
    n_given = len(table)
    mean_all = table[order].mean(axis=1)
    table = table.loc[mean_all > float(p['mean_score_min'])].reset_index(drop=True)
    diff = pd.DataFrame({l: table[l] - table[ref] for l in others})
    half = int(diff.shape[1] * 0.5)
    delta, ref_max = float(p['delta']), float(p['reference_score_max'])
    status = []
    for i in range(len(table)):
        row = diff.iloc[i]
        if (row <= -delta).sum() >= half:
            status.append('Gain')
        elif (row > delta).sum() >= half:
            status.append('Loss')
        elif table.loc[i, ref] >= ref_max:
            status.append('Non-boundary')
        else:
            status.append('Robust')
    # one sample besides the reference: the script's majority int(1/2) = 0 labels every boundary Gain whatever its
    # difference; the labels are left empty instead (an intentional deviation; the differences and clusters stay)
    table['custardpy_status'] = status if half else ''
    k = int(p['n_clusters'])
    notes = []
    if len(table) >= 2:
        if diff.isna().any().any():
            bad = int(diff.isna().any(axis=1).sum())
            raise ValueError(f'{bad} kept boundaries have no score in a sample (missing_score=skip and no scored bin); '
                             'Ward clustering needs a value in every sample: use missing_score=zero (the script) or '
                             'drop those boundaries')
        table['ward_cluster'] = fcluster(linkage(diff.to_numpy(), 'ward'), k, criterion='maxclust')
    else:
        table['ward_cluster'] = np.nan
        notes.append(f'{len(table)} boundaries kept: too few for Ward clustering')
    table.insert(0, 'boundary', table.chrom + ':' + table.start.astype(str) + '-' + table.end.astype(str))
    out_b = table[['boundary', 'chrom', 'start', 'end']].assign(reference_score=table[ref],
                                                                custardpy_status=table.custardpy_status,
                                                                ward_cluster=table.ward_cluster)
    out_b.to_csv(out / 'boundaries.tsv', sep='\t', index=False, float_format='%.17g')
    long = []
    for l in order:
        long.append(pd.DataFrame({'boundary': table.boundary, 'sample': l,
                                  'condition': next(t.get('group', '') for t in tracks if t['label'] == l),
                                  'score': table[l], 'diff': diff[l] if l in diff else 0.0}))
    pd.concat(long, ignore_index=True).to_csv(out / 'scores.tsv', sep='\t', index=False, float_format='%.17g')
    cl = []
    for c, g in table.groupby('ward_cluster'):
        d = diff.loc[g.index]
        cl.append({'ward_cluster': int(c), 'n_boundaries': len(g), **{f'mean_diff_{l}': float(d[l].mean()) for l in others},
                   **{f'n_{s}': int(g.custardpy_status.eq(s).sum()) if half else np.nan for s in LABELS}})
    pd.DataFrame(cl).to_csv(out / 'clusters.tsv', sep='\t', index=False, float_format='%.17g')
    summary = {'reference_sample': ref, 'n_others': len(others), 'n_boundaries_given': n_given,
               'n_boundaries_kept': int(len(table)),
               **{f'n_{s.replace("-", "_")}': int(table.custardpy_status.eq(s).sum()) if half else np.nan
                  for s in LABELS},
               'n_clusters': int(table.ward_cluster.nunique()) if len(table) >= 2 else 0}
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False)
    if half == 0:
        notes.append(f"{len(others)} sample besides the reference: the script's majority int(n/2) is 0, so the "
                     "script labels every kept boundary Gain whatever its difference; the labels and their counts are "
                     "left empty here (the differences and the Ward clusters are given). Give two or more other "
                     "samples for labels that read the differences")
    if left_out:
        notes.append(f'{left_out} boundaries on chromosomes without a track are left out')
    notes.append("custardpy_status is the script's label (custardpy_clustering_boundary annotate_boundary: Gain = "
                 f'score lower than the reference by {delta} or more in at least int(n/2) samples, a deeper '
                 'insulation minimum; Loss = higher by more than it), a fixed-threshold reading of map differences, '
                 'not a test; compare scores over samples with hicrun.compare')
    facts = {'reference_sample': ref, 'others': others, 'distance_bp': distance, 'missing_score': missing,
             'mean_score_min': float(p['mean_score_min']), 'delta': delta, 'reference_score_max': ref_max,
             'n_clusters': k, 'majority': half, 'n_boundaries_given': n_given, 'n_boundaries_kept': int(len(table)),
             'seconds': timer.seconds(),
             'tool': 'custardpy 0.9.2 custardpy_clustering_boundary (get_averaged_insulation_score_for_boundaries, '
                     'annotate_boundary, scipy ward linkage + fcluster maxclust), ported to read multiscale_insulation '
                     'tracks'}
    write_result(job, tables={'boundaries': out / 'boundaries.tsv', 'scores': out / 'scores.tsv',
                              'clusters': out / 'clusters.tsv', 'summary': out / 'summary.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()
