"""Do the samples fall into groups by how their libraries are composed (cis and distance-band shares of the matrix_qc
table) that do not line up with the conditions? A hint of batch structure, measured, never a verdict on the data."""
import itertools

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ._common import output, read_table, write_table

FEATURE_PREFIXES = ('cis_fraction', 'cis_share_')


def tables_of(inputs):
    """{sample: (condition, {feature: (value, numerator, denominator)})} from the matrix_qc tables: whole-range rows
    (chrom ALL) of cis_fraction and cis_share_<band>."""
    out = {}
    for obj in inputs['metrics']:
        path = obj.path
        if path.is_dir():
            found = sorted(path.rglob('qc_metrics.parquet')) or sorted(path.rglob('qc_metrics.tsv'))
            path = found[0]
        frame, _ = read_table(path)
        sample, condition = obj.facts.get('sample'), obj.facts.get('condition')
        if sample is None and len(frame):
            sample, condition = frame['sample'].iloc[0], frame['condition'].iloc[0]
        keep = frame[(frame.chrom.astype(str) == 'ALL') & frame.metric.astype(str).str.startswith(FEATURE_PREFIXES)]
        out[str(sample)] = (str(condition), {r.metric: (float(r.value), r.numerator, r.denominator) for r in keep.itertuples()})
    return out


def distances(samples, features, data):
    """L-infinity distance between samples (the largest difference of any share, a fraction of contacts) and the
    counting noise of that pair (the binomial standard deviation of the share difference at the feature where the
    difference is largest, from the denominators)."""
    n = len(samples)
    dist, noise = np.zeros((n, n)), np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        best, sd = -1.0, 0.0
        for f in features:
            (a, _, na), (b, _, nb) = data[samples[i]][1][f], data[samples[j]][1][f]
            diff = abs(a - b)
            if diff > best:
                p = (a + b) / 2
                best = diff
                sd = float(np.sqrt(max(p * (1 - p), 0) * (1 / max(na, 1) + 1 / max(nb, 1))))
        dist[i, j] = dist[j, i] = best
        noise[i, j] = noise[j, i] = sd
    return dist, noise


def best_cut(dist, noise, z):
    """The single-linkage cut into at most n/2 groups (a batch is made of several libraries, so groups of one or two
    samples are not enumerated) whose groups are clean (every pair across groups farther apart than every pair inside a
    group, and than z binomial standard deviations of the counting noise) and clear (the gap between the two at least
    the spread inside the groups: min_across >= 2 * max_within, the "clear" grade of the replicate rule), with the
    largest gap; None when there is none. Returns (labels, max_within, min_across)."""
    n = len(dist)
    tree = linkage(squareform(dist, checks=False), method='single')
    best = None
    for k in range(2, max(2, n // 2) + 1):
        if k >= n:
            break
        labels = fcluster(tree, k, criterion='maxclust')
        same = labels[:, None] == labels[None, :]
        within, across = dist[same & ~np.eye(n, dtype=bool)], dist[~same]
        if not len(across):
            continue
        max_within = float(within.max()) if len(within) else 0.0
        min_across = float(across.min())
        # library choice: no field source found for the cut (gap >= 2x, > counting_z x noise); max_within, min_across, max_replicate and the definition are printed with the status [A274]
        if min_across > max_within and min_across >= 2 * max_within and min_across > z * float(noise[~same].max()):
            gap = min_across - max_within
            if best is None or gap > best[3]:
                best = (labels, max_within, min_across, gap)
    return best and best[:3]


def run(ctx, inputs, params):
    data = tables_of(inputs)
    asked = list(params.get('features') or [])
    found = sorted({f for _, feats in data.values() for f in feats}, key=lambda f: (f != 'cis_fraction', f))
    features = asked or found
    samples = [s for s in data if all(f in data[s][1] for f in features)] if features else []
    dropped = [s for s in data if s not in samples]
    z = float(params.get('counting_z', 1.96))
    conditions = {s: data[s][0] for s in samples}
    status, cut, dist = 'too_few_samples', None, None
    # library choice: a cut into groups needs three samples; n_samples is printed beside too_few_samples [A699]
    if len(samples) >= 3:
        dist, noise = distances(samples, features, data)
        cut = best_cut(dist, noise, z)
        status = 'no_clean_groups'
    group, detail = {}, ''
    shared = {}    # library group -> (conditions in it) when it holds two or more conditions and none of the control's samples
    reference = params.get('reference_condition')
    max_within = min_across = np.nan
    if cut:
        labels, max_within, min_across = cut
        names = {}
        for g in labels:
            names.setdefault(int(g), f'L{len(names) + 1}')
        group = {s: names[int(g)] for s, g in zip(samples, labels)}
        by_group, by_condition = {}, {}
        for s in samples:
            by_group.setdefault(group[s], set()).add(conditions[s])
            by_condition.setdefault(conditions[s], set()).add(group[s])
        # library choice: no field source found; the detail line says which condition sits in which library group [A698]
        split = sorted(c for c, g in by_condition.items() if len(g) > 1)
        merged = sorted(g for g, c in by_group.items() if len(c) > 1)
        # Only a condition split across library groups is a mismatch: its samples are as different in how they were made
        # as the library groups are from each other. A group that holds several conditions is no mismatch (two treatments
        # can look alike); it is said in detail, not flagged.
        if reference and any(c == reference for c in conditions.values()):
            shared = {g: sorted(c) for g, c in by_group.items() if len(c) > 1 and reference not in c}
        status = 'possible_batch_structure' if split or (merged and params.get('flag_merged')) else 'groups_follow_conditions'
        detail = '; '.join([f"{c} is in {', '.join(sorted(by_condition[c]))}" for c in split]
                           + [f"{g} holds conditions {', '.join(sorted(by_group[g]))}" for g in merged])
    # where the control sits and what separates each shared group from it: the largest feature gap between the group's mean and the control's mean
    note = dict(note_groups='', note_reference_group='', note_features='')
    if shared:
        control_group = sorted({group[s] for s in samples if conditions[s] == reference})
        note['note_reference_group'] = ', '.join(control_group)
        note['note_groups'] = ' | '.join(f"{g}: {', '.join(c)}" for g, c in sorted(shared.items()))
        gaps = []
        for g in sorted(shared):
            for f in features:
                mine = [data[s][1][f][0] for s in samples if group[s] == g]
                ref = [data[s][1][f][0] for s in samples if conditions[s] == reference]
                gaps.append((abs(float(np.mean(mine)) - float(np.mean(ref))), f, g, float(np.mean(mine)), float(np.mean(ref))))
        gaps.sort(reverse=True)
        note['note_features'] = '; '.join(f"{f} {g} {a:.3f} vs {reference} {b:.3f}" for _, f, g, a, b in gaps[:3])
    layout = ' | '.join(f"{g}: {', '.join(s for s in samples if group[s] == g)}" for g in sorted(set(group.values())))
    replicate = [dist[i, j] for i, j in itertools.combinations(range(len(samples)), 2)
                 if conditions[samples[i]] == conditions[samples[j]]] if dist is not None else []
    rows = [dict(level='dataset', sample='', condition='', library_group='', status=status, n_samples=len(samples),
                 n_groups=len(set(group.values())), groups=layout, max_within=max_within, min_across=min_across,
                 max_replicate=max(replicate) if replicate else np.nan, detail=detail, **note, features=', '.join(features),
                 definition=('distance between two samples = the largest difference of any feature (a share of contacts); groups = '
                             'the single-linkage cut into at most n/2 groups in which every pair across groups is farther apart than every pair inside a group, at least twice as far, '
                             f'and than {z} binomial standard deviations of that difference; possible_batch_structure when a condition '
                             'falls in more than one group (a group holding several conditions is described, and flagged only with flag_merged)'))]
    rows += [dict(level='sample', sample=s, condition=conditions[s], library_group=group.get(s, ''), status=status)
             for s in samples]
    frame = pd.DataFrame(rows)
    feature_rows = []
    for g in sorted(set(group.values())) or ['all']:
        members = [s for s in samples if group.get(s, 'all') == g]
        for f in features:
            values = [data[s][1][f][0] for s in members]
            feature_rows.append(dict(library_group=g, feature=f, n_samples=len(members), mean=float(np.mean(values)),
                                     min=float(np.min(values)), max=float(np.max(values)), samples=', '.join(members)))
    (ctx.staging / 'result/library_batch_check').mkdir(parents=True, exist_ok=True)
    sample_rows = [dict(sample=s, condition=conditions[s], library_group=group.get(s, ''), feature=f, value=data[s][1][f][0],
                        numerator=data[s][1][f][1], denominator=data[s][1][f][2]) for s in samples for f in features]
    write_table(ctx, 'result/library_batch_check/sample_features.parquet', pd.DataFrame(sample_rows), tsv=True)
    out = output('batches', write_table(ctx, 'result/library_batch_check/library_batches.parquet', frame, tsv=True),
                 facts={'status': status})
    write_table(ctx, 'result/library_batch_check/group_features.parquet', pd.DataFrame(feature_rows), tsv=True)
    if dropped:
        out.stats['settings'] = {'samples without every feature': dropped}
    (ctx.staging / 'result/library_batch_check/README.md').write_text(
        'library_batches.tsv: one dataset row (status, the groups, max_within and min_across in the feature unit, max_replicate = '
        'the largest difference between two samples of one condition) and one row per sample with its library group. '
        'sample_features.tsv: the feature values of each sample. group_features.tsv: mean, min and max of each feature per library group. Library groups are made from the matrices\' '
        'cis fraction and distance-band shares only; a different composition between conditions can be biology as well as a '
        'batch, so possible_batch_structure is a hint to check the sample sheet, not an exclusion.\n')
    return out
