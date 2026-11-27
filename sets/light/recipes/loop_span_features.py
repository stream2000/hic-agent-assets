"""loop_span_features: what lies inside each loop, between its two anchors: per loop and feature set, the number of
features whose midpoint falls in the span and their density per Mb (an interval set: BED, narrowPeak), or the
covered-base mean of a signal over the span (bigWig, bedGraph).

Inputs: loops (a loop table, BEDPE first: reference_loops, loop_calls, loop_recovery scores, a BEDPE file); features
(named files {name: path}). Params: length_classes.

The span is the old overlap_intervals loop_unit span (Rao et al. 2017 counted annotations inside a loop domain this
way): from the midpoint (start + end) // 2 of one anchor to that of the other, left included, right excluded; trans
loops have no span. An annotation counts by its midpoint (start + end) // 2 (old right_midpoint): it is inside when
low <= midpoint < high. density_per_mb = count / span length x 1e6. The density groups are the old split_by_flags
group_by density: none = no feature in the span; of the others, high = at or above and low = below their median density,
the median taken inside each of length_classes equal-count classes of loop length (anchor-midpoint distance), so a long
loop is not high only because it is long.
Outputs: spans.tsv (one row per loop and feature set), wide.tsv (one row per loop, one column per set, to join with
feature_association on feature_id), summary.tsv (per set)."""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from _hic import Timer, name_map, read_job, write_result
from _loops import BEDPE, feature_ids, loop_length, read_calls
from _tracks import _is_bigwig, bin_means

SIGNAL_SUFFIXES = ('.bedgraph', '.bdg', '.bedgraph.gz', '.bdg.gz')


def kind_of(path):
    name = str(path).lower()
    if _is_bigwig(path):
        return 'signal'
    return 'signal' if name.endswith(SIGNAL_SUFFIXES) else 'intervals'


def read_intervals(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    rows = []
    with opener(path, 'rt') as fh:
        for line in fh:
            if not line.strip() or line.startswith(('#', 'track', 'browser')):
                continue
            f = line.split('\t') if '\t' in line else line.split()
            try:
                rows.append((f[0], int(float(f[1])), int(float(f[2]))))
            except (ValueError, IndexError):
                continue      # a header line
    if not rows:
        raise ValueError(f'{path}: no intervals (chrom start end)')
    return pd.DataFrame(rows, columns=['chrom', 'start', 'end'])


def spans_of(loops):
    mid1 = ((loops.start1 + loops.end1) // 2).to_numpy(np.int64)
    mid2 = ((loops.start2 + loops.end2) // 2).to_numpy(np.int64)
    return np.minimum(mid1, mid2), np.maximum(mid1, mid2)


def count_inside(loops, lo, hi, peaks):
    """Midpoints of `peaks` in [lo, hi) per loop; chromosomes matched by name_map ('1' ~ 'chr1')."""
    mapping = name_map(loops.chrom1.astype(str).unique(), peaks.chrom.astype(str).unique())
    mids = {c: np.sort(((g.start + g.end) // 2).to_numpy(np.int64)) for c, g in peaks.groupby(peaks.chrom.astype(str))}
    count = np.zeros(len(loops), np.int64)
    for c, idx in loops.groupby(loops.chrom1.astype(str)).indices.items():
        m = mids.get(mapping.get(c), np.array([], np.int64))
        count[idx] = np.searchsorted(m, hi[idx], side='left') - np.searchsorted(m, lo[idx], side='left')
    return count, len(mapping)


def density_groups(density, length, k):
    """Old split_by_flags density_grouped: none / low / high, the median inside each equal-count length class."""
    klass = np.zeros(len(density), int)
    if k > 0 and len(density):
        edges = np.quantile(length, np.linspace(0, 1, k + 1))
        klass = np.clip(np.searchsorted(edges[1:-1], length, side='right'), 0, k - 1)
    label = np.full(len(density), 'none', dtype=object)
    for c in np.unique(klass):
        member = klass == c
        positive = member & (density > 0)
        if positive.any():
            cut = np.median(density[positive])
            label[positive] = np.where(density[positive] >= cut, 'high', 'low')
    return klass + 1, label


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    loops = read_calls(job['inputs']['loops'])
    n_given = len(loops)
    loops = loops.loc[loops.chrom1.eq(loops.chrom2), BEDPE].drop_duplicates().reset_index(drop=True)
    if not len(loops):
        raise ValueError('no intrachromosomal loop: a span needs both anchors on one chromosome')
    loops['feature_id'] = feature_ids(loops)
    features = job['inputs']['features']
    if not isinstance(features, dict) or not features:
        raise ValueError('features: give named files {name: path} (BED / narrowPeak to count, bigWig / bedGraph to average)')
    lo, hi = spans_of(loops)
    span_bp = (hi - lo).astype(float)
    length = loop_length(loops)
    k = int(p['length_classes'])
    parts, summary, wide = [], [], loops[['feature_id', *BEDPE]].copy()
    notes = []
    for name, path in features.items():
        kind = kind_of(path)
        row = dict(feature=name, kind=kind, n_loops=int(len(loops)))
        if kind == 'intervals':
            peaks = read_intervals(path)
            count, shared = count_inside(loops, lo, hi, peaks)
            if not shared:
                raise ValueError(f'{name}: no chromosome of the features matches one of the loops '
                                 f'(loops {sorted(loops.chrom1.unique())[:3]}, features {sorted(peaks.chrom.unique())[:3]})')
            with np.errstate(divide='ignore', invalid='ignore'):
                density = np.where(span_bp > 0, count / span_bp * 1e6, np.nan)
            klass, group = density_groups(np.nan_to_num(density, nan=0.0), length, k)
            part = loops.assign(feature=name, kind=kind, span_start=lo, span_end=hi, span_bp=span_bp, n_features=count,
                                density_per_mb=density, mean_signal=np.nan, covered_bp=np.nan, length_class=klass,
                                density_group=group)
            wide[f'{name}_n'] = count
            wide[f'{name}_per_mb'] = density
            row.update(n_features_given=int(len(peaks)), n_with=int((count > 0).sum()),
                       frac_with=float((count > 0).mean()), median_per_mb=float(np.nanmedian(density)),
                       mean_per_mb=float(np.nanmean(density)), n_none=int((group == 'none').sum()),
                       n_low=int((group == 'low').sum()), n_high=int((group == 'high').sum()))
        else:
            bins = pd.DataFrame(dict(chrom=loops.chrom1.astype(str), start=lo, end=hi))
            values, covered, _ = bin_means(path, bins)
            if not np.isfinite(values).any():
                raise ValueError(f'{name}: the signal covers no loop span (check chromosome names and assembly)')
            part = loops.assign(feature=name, kind=kind, span_start=lo, span_end=hi, span_bp=span_bp, n_features=np.nan,
                                density_per_mb=np.nan, mean_signal=values, covered_bp=covered, length_class=np.nan,
                                density_group='')
            wide[f'{name}_mean'] = values
            row.update(n_with=int(np.isfinite(values).sum()), median_mean_signal=float(np.nanmedian(values)),
                       mean_mean_signal=float(np.nanmean(values)), median_covered_fraction=float(np.nanmedian(covered / span_bp)))
            if np.isfinite(values).sum() < len(values):
                notes.append(f'{name}: {int((~np.isfinite(values)).sum())} spans have no signal')
        parts.append(part)
        summary.append(row)
    spans = pd.concat(parts, ignore_index=True)
    spans = spans[[*BEDPE, 'feature_id', 'feature', 'kind', 'span_start', 'span_end', 'span_bp', 'n_features',
                   'density_per_mb', 'mean_signal', 'covered_bp', 'length_class', 'density_group']]
    spans.to_csv(out / 'spans.tsv', sep='\t', index=False)
    wide.insert(7, 'length_bp', length)
    wide.to_csv(out / 'wide.tsv', sep='\t', index=False)
    pd.DataFrame(summary).to_csv(out / 'summary.tsv', sep='\t', index=False)
    facts = {'span': 'anchor midpoint (start + end) // 2 to anchor midpoint, left included, right excluded',
             'count': 'features by their midpoint (start + end) // 2', 'length_classes': k,
             'n_loops_given': int(n_given), 'n_loops': int(len(loops)),
             'kinds': {name: kind_of(path) for name, path in features.items()}, 'seconds': timer.seconds()}
    if n_given > len(loops):
        notes.append(f'{n_given - len(loops)} rows dropped (trans loops or exact duplicates)')
    write_result(job, tables={'summary': out / 'summary.tsv', 'spans': out / 'spans.tsv', 'wide': out / 'wide.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()
