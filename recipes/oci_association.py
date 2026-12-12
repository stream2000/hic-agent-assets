"""oci_feature_association: how the per-window change of the corrected OCI between conditions goes with a per-window
feature (accessibility, GC content) over the same windows (Chandra et al. 2015 Fig. 1G).

Inputs: tracks [{label, path, group}] (open_chromatin_index tracks); features {name: path}: a bigWig or bedGraph
(covered-base mean per window), or a FASTA (GC fraction of the ACGT bases per window, bioframe.seq_gc).
Params: reference_condition, value_column, bootstrap_reps, bootstrap_seed, interval_tail, null_draws, null_seed,
alternative, summary_feature.

Per comparison condition (every condition other than the reference):
- delta.tsv: comparison mean minus reference mean of the corrected OCI per window, equal weight per sample, only where
  every sample of both conditions has a value;
- associations.tsv: Spearman rho (and Pearson r) of delta and each feature over the windows with both, t p (windows
  taken as independent), percentile object-bootstrap interval;
- paired.tsv: the finite feature and delta pairs used in each association, with their window coordinates;
- null.tsv: the same rho against a circular-shift null: the feature rotated along each chromosome by one random offset,
  null_draws times; empirical p, null mean and range.
Per sample (by_sample.tsv, for compare): Spearman rho of the sample's own corrected OCI with each feature, so compare
contrasts the conditions' rho over samples (a change between conditions shows as a difference of rho)."""
import gzip

import numpy as np
import pandas as pd

from _hic import Timer, align_track, name_map, read_job, write_result
from _oci import COORDS, association, circular_null, condition_delta
from _tracks import bin_means


def is_fasta(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rb') as fh:
        return fh.read(1) == b'>'


def fasta_chromosomes(path, keep):
    """(FASTA name, sequence) of each chromosome for which keep(name) is true, in one pass through the file (no index
    needed: hicrun binds the file alone, read-only, so pyfaidx could neither read nor write a .fai beside it)."""
    opener = gzip.open if str(path).endswith('.gz') else open
    name, wanted, parts = None, False, []
    with opener(path, 'rt') as fh:
        for line in fh:
            if line.startswith('>'):
                if wanted:
                    yield name, ''.join(parts)
                name, parts = line[1:].split()[0], []
                wanted = keep(name)
            elif wanted:
                parts.append(line.rstrip())
    if wanted:
        yield name, ''.join(parts)


def gc_means(path, bins):
    """GC fraction of each window: bioframe.seq_gc(mapped_only=True), (G + C) / (bases - N); NaN for a window of N."""
    import bioframe
    chroms = bins.chrom.astype(str)
    index = bins.groupby(chroms, sort=False).indices
    out = np.full(len(bins), np.nan)
    starts, ends = bins.start.to_numpy(np.int64), bins.end.to_numpy(np.int64)
    to_map = lambda fname: name_map([fname], list(index)).get(fname)
    seen = []
    for fname, seq in fasta_chromosomes(path, lambda n: to_map(n) is not None):
        chrom = to_map(fname)
        idx = index[chrom]
        out[idx] = [bioframe.seq_gc(seq[starts[i]:ends[i]], mapped_only=True) for i in idx]
        seen.append(chrom)
    return out, {'feature': 'GC fraction (G + C) / (bases - N), bioframe.seq_gc mapped_only', 'fasta': str(path),
                 'chromosomes_matched': len(seen), 'chromosomes_not_in_fasta': sorted(set(index) - set(seen))}


def feature_values(path, bins):
    if is_fasta(path):
        return gc_means(path, bins)
    values, covered, facts = bin_means(path, bins)
    return values, facts


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    col = p['value_column']
    # the corrected and the raw OCI change from the same tracks: the chosen value_column first, the other beside it
    other = {'ratio': 'raw_ratio', 'raw_ratio': 'ratio'}.get(col)
    cols = [col] + ([other] if other else [])
    x_name = lambda c: {'ratio': 'corrected_oci_change', 'raw_ratio': 'raw_oci_change'}.get(c, f'{c}_change')
    items = job['inputs']['tracks']
    frames, names = [], {}
    for it in items:
        head = pd.read_csv(it['path'], sep='\t', nrows=0).columns
        t = pd.read_csv(it['path'], sep='\t', usecols=COORDS + [c for c in cols if c in head])
        t = align_track(t, names, it['label'])
        frames.append(t.assign(sample=it['label'], condition=it.get('group') or ''))
    table = pd.concat(frames, ignore_index=True)
    reference = p.get('reference_condition')
    conditions = list(dict.fromkeys(table.condition))
    if reference is None or reference not in conditions:
        raise ValueError(f'reference_condition must be one of the tracks\' conditions {conditions}, got {reference!r}')
    comparisons = [c for c in conditions if c != reference]
    if not comparisons:
        raise ValueError('give tracks of at least one condition besides the reference')
    features = job['inputs']['features']
    if not features:
        raise ValueError('give features={name: bigWig, bedGraph or FASTA path}')
    bins = table[COORDS].drop_duplicates().sort_values(COORDS, kind='stable').reset_index(drop=True)
    feat, feat_facts = {}, {}
    for name, path in features.items():
        feat[name], feat_facts[name] = feature_values(path, bins)
    feat_frame = bins.assign(**{f'_f_{k}': v for k, v in feat.items()})

    cols = [c for c in cols if c in table.columns]
    if col not in cols:
        raise ValueError(f'value_column {col!r} is not a column of the tracks')
    deltas, assoc, nulls, paired = [], [], [], []
    for comp in comparisons:
        for c in cols:
            d = condition_delta(table, reference, comp, value=c)
            if c == col:
                deltas.append(d)
            merged = d.merge(feat_frame, on=COORDS, how='inner').sort_values(['chrom', 'start'], kind='stable')
            for name in features:
                x = merged.delta.to_numpy(float)
                y = merged[f'_f_{name}'].to_numpy(float)
                row = association(x, y, int(p['bootstrap_reps']), int(p['bootstrap_seed']), float(p['interval_tail']))
                assoc.append(dict(reference_condition=reference, condition=comp, x=x_name(c), y=name, **row))
                frame = merged[COORDS].assign(_x=x, _y=y)
                ok = np.isfinite(x) & np.isfinite(y)
                paired.append(merged.loc[ok, COORDS + ['reference_condition', 'condition', 'delta']].assign(
                    x=x_name(c), feature=name, feature_value=y[ok]))
                if ok.sum() < 3 or int(p['null_draws']) < 1:
                    nulls.append(dict(reference_condition=reference, condition=comp, x=x_name(c), against=name,
                                      n_observed=int(ok.sum()),
                                      not_evaluable='fewer_than_three_finite_bins' if ok.sum() < 3 else 'null_draws is 0'))
                    continue
                res = circular_null(frame, int(p['null_draws']), int(p['null_seed']), p['alternative'])
                nulls.append(dict(reference_condition=reference, condition=comp, x=x_name(c), against=name,
                                  statistic='track_spearman', method='circular_shift', n_observed=int(ok.sum()), **res))
    delta = pd.concat(deltas, ignore_index=True)
    delta.to_csv(out / 'delta.tsv', sep='\t', index=False)
    pd.concat(paired, ignore_index=True).to_csv(out / 'paired.tsv', sep='\t', index=False)
    pd.DataFrame(assoc).to_csv(out / 'associations.tsv', sep='\t', index=False)
    pd.DataFrame(nulls).to_csv(out / 'null.tsv', sep='\t', index=False)

    wide = table.pivot_table(index=COORDS, columns='sample', values=col, aggfunc='first').reset_index()
    sample_frame = wide.merge(feat_frame, on=COORDS, how='inner')
    by = []
    for s, cond in table[['sample', 'condition']].drop_duplicates().itertuples(index=False):
        for name in features:
            r = association(sample_frame[s].to_numpy(float), sample_frame[f'_f_{name}'].to_numpy(float), 0, 0, 0.025)
            by.append(dict(sample=s, condition=cond, x=f'corrected OCI ({col})', feature=name, spearman=r['spearman'],
                           pearson=r['pearson'], n=r['n'], not_evaluable=r['not_evaluable']))
    by = pd.DataFrame(by)
    by.to_csv(out / 'by_sample_all.tsv', sep='\t', index=False)
    wanted = p.get('summary_feature') or next(iter(features))
    if wanted not in features:
        raise ValueError(f'summary_feature {wanted!r} is not one of the features {list(features)}')
    (by.loc[by.feature == wanted] if len(by) else by).to_csv(out / 'by_sample.tsv', sep='\t', index=False)

    facts = {'reference_condition': reference, 'comparison_conditions': comparisons,
             'samples': {c: sorted(table.loc[table.condition == c, 'sample'].unique()) for c in conditions},
             'n_windows': int(len(bins)), 'n_delta_finite': {c: int(d.delta.notna().sum()) for c, d in zip(comparisons, deltas)},
             'features': feat_facts, 'summary_feature': wanted, 'bootstrap': {'reps': int(p['bootstrap_reps']),
             'seed': int(p['bootstrap_seed']), 'tail': float(p['interval_tail'])},
             'null': {'draws': int(p['null_draws']), 'seed': int(p['null_seed']), 'alternative': p['alternative']},
             'seconds': timer.seconds()}
    notes = []
    if len(cols) > 1:
        notes.append(f'associations.tsv and null.tsv hold the change of {x_name(col)} (value_column {col}) and, beside it, '
                     f'of {x_name(cols[1])} ({cols[1]}) from the same tracks: the corrected OCI subtracts each chromosome\'s '
                     'median and a 20 Mb neighbourhood mean, the raw one keeps them')
    notes.append('windows are not independent: read the circular-shift null p (null.tsv), not the t p or the bootstrap '
                 'interval, for whether the association is beyond the tracks\' own structure')
    write_result(job, tables={'associations': out / 'associations.tsv', 'delta': out / 'delta.tsv',
                              'paired': out / 'paired.tsv',
                              'null': out / 'null.tsv', 'by_sample': out / 'by_sample.tsv',
                              'by_sample_all': out / 'by_sample_all.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
