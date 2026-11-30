"""interval_class_overlap: how much of an interval annotation (NADs, LADs, a peak set) lies in each class of a
partition, against the class's share of the genome and against random placements of the class.

Inputs: track (a class table: subcompartment_states bins or segments, or an E1 table with classes=sign);
annotations (named files {name: BED}).
Per class and annotation:
- class_bp: bases of the class (adjacent rows of one class merged); genome_share = class_bp / bases of all classes;
- covered_bp: bases of the annotation (its union) inside the class;
- fold_share = (covered_bp / annotation bases inside any class) / genome_share: ChromHMM OverlapEnrichment's fold
  (Ernst and Kellis 2012; 1 = as much as the class's share of the covered genome);
- null: the class's labels moved together by one random circular offset along the classified rows of each
  chromosome (the order and run lengths of the class kept; the universe is the classified genome, so the null asks the
  same thing as fold_share: is the annotation in this class more than in the rest of the partition). Rao et al. 2014
  V.b.2 compared the NAD bases in a class with those of the class "randomly permuted in the genome"; regioneR's
  circularRandomizeRegions is the same shift on a continuous genome. null_draws placements: null_mean and its
  2.5-97.5% range, fold_null = covered_bp / null_mean, p_above / p_below = (1 + draws at or beyond the observed) /
  (1 + draws), p = the two-sided min(1, 2 min(p_above, p_below)); q: Benjamini-Hochberg over the table.
Rows of the track are the units moved: a bins table (rows of one width) is moved exactly; a segments table moves whole
segments."""
import gzip

import numpy as np
import pandas as pd

from _hic import Timer, _bare, read_job, write_result
from _tracks import classes_of
from _stats import bh


def read_bed(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    rows = []
    with opener(path, 'rt') as fh:
        for line in fh:
            if line.startswith(('#', 'track', 'browser')) or not line.strip():
                continue
            f = line.split('\t') if '\t' in line else line.split()
            try:
                rows.append((f[0], int(f[1]), int(f[2])))
            except ValueError:
                continue       # a header line
    return pd.DataFrame(rows, columns=['chrom', 'start', 'end'])


def union(starts, ends):
    order = np.argsort(starts, kind='stable')
    starts, ends = np.asarray(starts, np.int64)[order], np.asarray(ends, np.int64)[order]
    ms, me = [], []
    for s, e in zip(starts, ends):
        if me and s <= me[-1]:
            me[-1] = max(me[-1], e)
        else:
            ms.append(s)
            me.append(e)
    ms, me = np.array(ms, dtype=np.int64), np.array(me, dtype=np.int64)
    before = np.concatenate([[0], np.cumsum(me - ms)]) if len(ms) else np.array([0], dtype=np.int64)
    return ms, me, before


def covered_below(cover, x):
    starts, ends, before = cover
    x = np.asarray(x, np.int64)
    if not len(starts):
        return np.zeros(len(x), dtype=np.int64)
    j = np.searchsorted(starts, x, side='right') - 1
    jj = np.maximum(j, 0)
    inside = np.clip(x - starts[jj], 0, ends[jj] - starts[jj])
    return np.where(j >= 0, before[jj] + inside, 0)


def overlap(cover, s, e):
    return int((covered_below(cover, e) - covered_below(cover, s)).sum())


def merge_rows(track):
    """Adjacent rows of one class on one chromosome merged into intervals (chrom, start, end, class)."""
    t = track.dropna(subset=['class']).sort_values(['chrom', 'start']).reset_index(drop=True)
    new = (t.chrom.ne(t.chrom.shift()) | t['class'].ne(t['class'].shift()) | t.start.ne(t.end.shift()))
    g = t.groupby(new.cumsum(), sort=False)
    return g.agg(chrom=('chrom', 'first'), start=('start', 'first'), end=('end', 'last'),
                 **{'class': ('class', 'first')}).reset_index(drop=True)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    col = p['track_column']
    track = pd.read_csv(job['inputs']['track'], sep='\t')
    for c in ('chrom', 'start', 'end', col):
        if c not in track:
            raise ValueError(f'the track table has no {c!r} column (columns {list(track.columns)[:12]})')
    track['chrom'] = track.chrom.astype(str)
    track['class'] = classes_of(track, col, p['classes'])
    lengths = track.groupby('chrom').end.max().to_dict()
    segs = merge_rows(track)
    annotations = job['inputs']['annotations']
    if isinstance(annotations, str):
        annotations = {'annotation': annotations}
    B, rng = int(p['null_draws']), np.random.default_rng(int(p['seed']))
    classes = sorted(segs['class'].unique(), key=str)
    class_bp = {c: int((segs.end - segs.start)[segs['class'] == c].sum()) for c in classes}
    total_bp = sum(class_bp.values())
    seg_by = {(c, ch): (g.start.to_numpy(np.int64), g.end.to_numpy(np.int64))
              for (c, ch), g in segs.groupby(['class', 'chrom'])}
    chroms = sorted(lengths)
    rows_by = {ch: g.sort_values('start') for ch, g in track.dropna(subset=['class']).groupby('chrom')}
    # one set of offsets per draw and chromosome, shared by every class and annotation (paired draws)
    offsets = {ch: rng.integers(0, len(g), size=B) for ch, g in rows_by.items()}
    rows, ann_facts = [], {}
    for name, path in annotations.items():
        ann = read_bed(path)
        by_key = {_bare(c): c for c in ann.chrom.unique()}
        covers = {}
        for ch in chroms:
            src = by_key.get(_bare(ch))
            part = ann[ann.chrom == src] if src is not None else ann.iloc[:0]
            part = part[(part.start < lengths[ch])]
            covers[ch] = union(part.start.to_numpy(), np.minimum(part.end.to_numpy(), lengths[ch]))
        # annotation bases in each classified row
        row_bp = {ch: covered_below(covers[ch], g.end.to_numpy(np.int64)) - covered_below(covers[ch], g.start.to_numpy(np.int64))
                  for ch, g in rows_by.items()}
        in_any = sum(overlap(covers[ch], s, e) for (c, ch), (s, e) in seg_by.items())
        ann_bp = sum(int(cv[2][-1]) for cv in covers.values())
        ann_facts[name] = {'intervals': len(ann), 'bases_in_universe': ann_bp, 'bases_in_any_class': in_any,
                           'chromosomes_without_intervals': [ch for ch in chroms if not len(covers[ch][0])]}
        for c in classes:
            obs = sum(overlap(covers[ch], *seg_by[(c, ch)]) for ch in chroms if (c, ch) in seg_by)
            null = np.zeros(B, dtype=np.int64)
            for ch, g in rows_by.items():
                member = (g['class'] == c).to_numpy()
                if not member.any() or not row_bp[ch].any():
                    continue
                bp = row_bp[ch]
                for b, k in enumerate(offsets[ch]):
                    null[b] += int(bp[np.roll(member, int(k))].sum())
            share = class_bp[c] / total_bp if total_bp else np.nan
            mean = float(null.mean())
            p_above = (1 + int((null >= obs).sum())) / (1 + B)
            p_below = (1 + int((null <= obs).sum())) / (1 + B)
            rows.append({'annotation': name, 'class': c, 'class_bp': class_bp[c], 'genome_share': share,
                         'covered_bp': obs, 'fold_share': (obs / in_any) / share if in_any and share else np.nan,
                         'null_mean': mean, 'null_low': float(np.quantile(null, 0.025)),
                         'null_high': float(np.quantile(null, 0.975)), 'fold_null': obs / mean if mean else np.nan,
                         'p_above': p_above, 'p_below': p_below, 'p': min(1.0, 2 * min(p_above, p_below)),
                         'p_floor': min(1.0, 2 / (1 + B)), 'draws': B})  # two-sided: 2 x the one-sided floor
    table = pd.DataFrame(rows)
    table['q'] = bh(table['p'].to_numpy(float))['q']
    table.to_csv(out / 'overlap.tsv', sep='\t', index=False, float_format='%.10g')
    segs.to_csv(out / 'class_intervals.tsv', sep='\t', index=False)
    facts = {'classes': p['classes'], 'track_column': col, 'class_bp': class_bp, 'annotations': ann_facts,
             'null': f'circular shift of each class along the classified rows of each chromosome, {B} draws, seed {p["seed"]}',
             'seconds': timer.seconds()}
    notes = [f'{n}: {f["bases_in_any_class"]} of {f["bases_in_universe"]} annotation bases lie in a class'
             for n, f in ann_facts.items() if f['bases_in_universe'] and f['bases_in_any_class'] < 0.5 * f['bases_in_universe']]
    write_result(job, tables={'overlap': out / 'overlap.tsv', 'class_intervals': out / 'class_intervals.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()
