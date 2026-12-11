"""library_batches: library composition of each sample (cis fraction and the shares of cis contacts by distance band)
and the groups the samples fall into by it, a hint of batch structure to check against the sample sheet.

Inputs: maps [{label, path, group}] bound at the band resolution (10 kb). Params: resolution, distance_edges, counting_z,
gap_factor (see measures/library_batches.yaml).

Features (raw counts): cis_fraction = cis / all contacts over every pixel of the coarsest layer of the same file (the
map as given for a .cool); cis_share_<band> = the share of the cis contacts at bin-start distances in each band of the
bound layer (diagonal in the first band). Distance between two samples = the largest difference of any feature; library
groups = the single-linkage cut into 2..n/2 groups with every pair across farther apart than every pair inside, at least
gap_factor times as far, and more than counting_z binomial standard deviations; the cut with the largest gap. No
status word is given: the reading is the distances and groups.

Long-range cis (not a grouping feature): long_cis_share = cis contacts at a bin-start distance of long_range_bp or
more over the cis contacts (the denominator of cis_share_*), long_cis_fraction = the same contacts over all contacts
(cis_fraction x long_cis_share). far_cis.tsv gives both at every band edge and at long_range_bp.

Pipeline QC (not a grouping feature): where a map's item carries alignment_stats (the pairtools dedup stats,
CustardPy mapping_stats.txt or Juicer statistics the registry records beside the map), the counts of the library before
it was binned: pairs_total, mapped_fraction, dup_fraction, valid_pairs, valid_fraction, pairs_cis_fraction
(_qc.QC_FIELDS gives the fields of each format; facts.read names the file, facts.pipeline_qc_format its format);
qc_why_empty says "not available" where none is given. From pairtools stats, the deduplicated cis pairs by orientation
(FF, FR, RF, RR) in MultiQC's distance bands (_qc.orientation_rows); orientation_why_empty says "not available" for a
sample whose stats carry no distances.

Cores: the job's nproc; the maps are read in parallel, one per worker, and the tables are those of a serial run.

Outputs: samples.tsv (one row per sample: library_group, every feature, long_cis_share and long_cis_fraction, the
pipeline QC), sample_features.tsv (value, numerator, denominator), groups.tsv (one row: the groups, max_within,
min_across, max_replicate, conditions in several groups), group_features.tsv, condition_features.tsv (per condition
and column of samples.tsv: n_samples, mean, min, max), far_cis.tsv (one row per sample and lower limit min_bp:
long_cis_share, long_cis_fraction, contacts, cis, total), orientation.tsv (one row per sample and band: the pairs in
each orientation and their shares)."""
import itertools

import cooler
import numpy as np
import pandas as pd

import _qc as Q
from _hic import Timer, read_job, write_result


NO_QC = ('pipeline QC not available: no pairtools, CustardPy or Juicer statistics are registered beside the map '
         '(alignment_stats; hic register records them from a CustardPy sample folder\'s qc_report/, or Juicer\'s '
         'statistics beside a map in aligned/)')
NO_DISTANCES = ('pair orientation by distance not available: no pairs by distance and strand in {} (pairtools stats '
                'dist_freq lines)')


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    members = job['inputs']['maps']
    edges = sorted(int(e) for e in p['distance_edges'])
    names = Q.band_names(edges)
    features = ['cis_fraction'] + [f'cis_share_{b}' for b in names]
    long_bp = int(p['long_range_bp'])
    # the lower limits of long-range cis read in far_cis.tsv: every band edge and long_range_bp (counted in one pass
    # over the pixels at the finer cut; the bands of distance_edges are sums of its sub-bands)
    limits = sorted(set(edges) | {long_bp})
    data, conditions, read, far, qc, unread, formats, orientation = {}, {}, {}, [], {}, {}, {}, []
    for m in members:
        fine = cooler.Cooler(m['path'])
        if p['resolution'] is not None and int(fine.binsize) != int(p['resolution']):
            raise ValueError(f'{m["label"]}: {m["path"]} has {fine.binsize} bp bins, resolution={p["resolution"]} was asked')
    tasks = [(m['path'], m.get('read_from', m['path']), limits) for m in members]
    nproc = max(1, min(int(job.get('nproc', 1)), len(tasks)))
    if nproc > 1:
        # the maps are read independently, each in its own spawned worker (as _hic.balance_with); results in map order
        import multiprocess
        with multiprocess.get_context('spawn').Pool(nproc) as pool:
            counted = pool.map(Q.map_counts, tasks, chunksize=1)
    else:
        counted = map(Q.map_counts, tasks)
    for m, (uri, cis, total, sub) in zip(members, counted):
        cum = np.concatenate([[0], np.cumsum(sub)])
        cut = [limits.index(e) + 1 for e in edges]
        bands = sub if limits == edges else np.array([cum[b] - cum[a] for a, b in zip([0] + cut, cut + [len(sub)])])
        floats = bands.dtype.kind == 'f'
        denom = float(bands.sum()) if floats else int(bands.sum())
        data[m['label']] = {'cis_fraction': (cis / total if total else np.nan, cis, total),
                            **{f'cis_share_{b}': ((float(x) if floats else int(x)) / denom if denom else np.nan, float(x) if floats else int(x), denom)
                               for b, x in zip(names, bands)}}
        fraction = data[m['label']]['cis_fraction'][0]
        for i, low in enumerate(limits):
            at_least = cum[-1] - cum[i + 1]     # cis contacts at a bin-start distance of `low` or more
            share = (float(at_least) / denom) if denom else np.nan
            far.append(dict(sample=m['label'], condition=m['group'] or m['label'], min_bp=low,
                            long_cis_share=share, long_cis_fraction=share * fraction,
                            contacts=float(at_least) if floats else int(at_least), cis=denom, total=total))
        conditions[m['label']] = m['group'] or m['label']
        read[m['label']] = {'cis_fraction': uri, 'bands': m['path'], **({'counts': Q.FLOAT_PIXELS} if floats else {})}
        by_band, why_orientation = None, NO_QC
        if m.get('alignment_stats'):
            read[m['label']]['pipeline_qc'] = m['alignment_stats']
            try:
                kind, counts, by_band = Q.pipeline_stats(m['alignment_stats'])
                qc[m['label']] = {**Q.pipeline_qc(kind, counts), 'qc_why_empty': ''}
                formats[m['label']] = kind
                why_orientation = NO_DISTANCES.format(Q.QC_FORMATS[kind])
            except ValueError as exc:       # a file the pipeline left empty or another report: said, the rest read
                unread[m['label']] = why_orientation = f'pipeline QC not read: {exc}'
        orientation += [dict(sample=m['label'], condition=m['group'] or m['label'], **row,
                             orientation_why_empty='' if by_band else why_orientation)
                        for row in Q.orientation_rows(by_band)]
    samples = list(data)
    z, gap_factor = float(p['counting_z']), float(p['gap_factor'])
    group, cut, dist = {}, None, None
    max_within = min_across = np.nan
    if len(samples) >= 3:
        dist, noise = Q.distances(samples, features, data)
        cut = Q.best_cut(dist, noise, z, gap_factor)
    split, merged = [], []
    if cut:
        labels, max_within, min_across = cut
        order = {}
        for g in labels:
            order.setdefault(int(g), f'L{len(order) + 1}')
        group = {s: order[int(g)] for s, g in zip(samples, labels)}
        by_group, by_condition = {}, {}
        for s in samples:
            by_group.setdefault(group[s], set()).add(conditions[s])
            by_condition.setdefault(conditions[s], set()).add(group[s])
        split = sorted(c for c, g in by_condition.items() if len(g) > 1)
        merged = sorted(g for g, c in by_group.items() if len(c) > 1)
    replicate = [dist[i, j] for i, j in itertools.combinations(range(len(samples)), 2)
                 if conditions[samples[i]] == conditions[samples[j]]] if dist is not None else []
    layout = ' | '.join(f"{g}: {', '.join(s for s in samples if group[s] == g)}" for g in sorted(set(group.values())))
    groups = pd.DataFrame([dict(n_samples=len(samples), n_groups=len(set(group.values())), groups=layout,
                                max_within=max_within, min_across=min_across,
                                max_replicate=max(replicate) if replicate else np.nan,
                                conditions_in_several_groups=', '.join(split),
                                groups_with_several_conditions=', '.join(f"{g} ({', '.join(sorted(by_group[g]))})" for g in merged)
                                if merged else '', features=', '.join(features))])
    far = pd.DataFrame(far)
    at = far[far.min_bp == long_bp].set_index('sample')
    wide = pd.DataFrame([dict(sample=s, condition=conditions[s], library_group=group.get(s, ''),
                              **{f: data[s][f][0] for f in features},
                              long_cis_share=at.loc[s, 'long_cis_share'],
                              long_cis_fraction=at.loc[s, 'long_cis_fraction'],
                              **qc.get(s, {**dict.fromkeys(Q.PIPELINE_QC, np.nan),
                                           'qc_why_empty': unread.get(s, NO_QC)}))
                         for s in samples])
    values = [c for c in wide.columns if c not in ('sample', 'condition', 'library_group', 'qc_why_empty')]
    by_condition = pd.DataFrame([dict(condition=c, feature=f, n_samples=int(rows[f].notna().sum()),
                                      mean=rows[f].mean(), min=rows[f].min(), max=rows[f].max(),
                                      samples=', '.join(rows['sample']))
                                 for c, rows in wide.groupby('condition', sort=False) for f in values])
    long = pd.DataFrame([dict(sample=s, condition=conditions[s], library_group=group.get(s, ''), feature=f,
                              value=data[s][f][0], numerator=data[s][f][1], denominator=data[s][f][2])
                         for s in samples for f in features])
    feature_rows = []
    for g in sorted(set(group.values())) or ['all']:
        inside = [s for s in samples if group.get(s, 'all') == g]
        for f in features:
            v = [data[s][f][0] for s in inside]
            feature_rows.append(dict(library_group=g, feature=f, n_samples=len(inside), mean=float(np.mean(v)),
                                     min=float(np.min(v)), max=float(np.max(v)), samples=', '.join(inside)))
    tables = {}
    for name, frame in [('samples', wide), ('sample_features', long), ('groups', groups),
                        ('group_features', pd.DataFrame(feature_rows)), ('condition_features', by_condition),
                        ('far_cis', far), ('orientation', pd.DataFrame(orientation))]:
        path = out / f'{name}.tsv'
        frame.to_csv(path, sep='\t', index=False, float_format='%.17g')
        tables[name] = path
    notes = []
    if len(samples) < 3:
        notes.append(f'{len(samples)} samples: library groups need at least three')
    elif not cut:
        notes.append(f'no clean library groups: no single-linkage cut has every pair across groups at least {gap_factor:g}x '
                     f'farther apart than every pair inside and beyond {z:g} binomial sd (largest same-condition '
                     f'difference {max(replicate) if replicate else float("nan"):.4f})')
    else:
        notes.append(f'library groups {layout}; max_within {max_within:.4f}, min_across {min_across:.4f}')
        if split:
            notes.append(f'conditions in more than one library group: {", ".join(split)} (check the sample sheet: '
                         'composition can differ by batch or by biology)')
    lacking = [s for s in samples if s not in qc and s not in unread]
    if lacking:
        notes.append(f'{", ".join(lacking)}: {NO_QC}')
    notes += [f'{s}: {why}' for s, why in unread.items()]
    facts = dict(n_samples=len(samples), features=features, pipeline_qc=sorted(qc), pipeline_qc_format=formats,
                 pipeline_qc_fields={k: Q.QC_FIELDS[k] for k in sorted(set(formats.values()))},
                 orientation_edges=list(Q.ORIENTATION_EDGES), distance_edges=edges,
                 long_range_bp=long_bp, long_range_limits=limits, counting_z=z, gap_factor=gap_factor,
                 read=read, seconds=timer.seconds(),
                 definition=('distance = the largest difference of any feature (a share of contacts); groups = the '
                             'single-linkage cut into at most n/2 groups in which every pair across groups is farther apart '
                             f'than every pair inside, at least {gap_factor:g}x as far, and more than {z:g} binomial sd of '
                             'that difference'))
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
