"""compartment_quartile_classes: CustardPy's four compartment classes (classifyCompartment.py, run by makeEigen.sh and
makeEigen_cool.sh) of one sample's E1 track, their merged intervals, optionally the class annotation of fixed
domain sets by the authors' annotateTAD.py rule, and optionally each bin's class set against its class on a reference
track (the cross-tab of the authors' barplot_compartmentswitching.ipynb).

Inputs: track (the sample's compartment_eigenvector track), domains (optional, named files {set: BED or headed table}),
reference (optional, an E1 track classed the same way: the reference condition's pooled map, compartment_baseline).
Params: column, missing (unclassified | strong_b), domain_fraction. A bin without a value is in no class by default,
as the CustardPy 1.x script left it (a5d914b); 3.6.1's np.select default puts it in Strong B (missing=strong_b).

Outputs: classes.tsv (per bin), intervals.tsv (merged runs per class and per A/B), cutoffs.tsv (per chromosome),
annotation.tsv (per domain, when domains are given), annotation_counts.tsv, transitions.tsv (with reference: bins per
reference class and class, and per A/B pair), summary.tsv (one row)."""
from pathlib import Path

import numpy as np
import pandas as pd

from _hic import Timer, align_chroms, read_job, write_result

CLASSES = ['StrongA', 'WeakA', 'WeakB', 'StrongB']
GROUP = {'StrongA': 'A', 'WeakA': 'A', 'WeakB': 'B', 'StrongB': 'B'}
ANNOTATIONS = ['StrongA', 'WeakA', 'StrongB', 'WeakB', 'Perturbated', 'ambiguous']


def classify(e1, missing):
    """classifyCompartment.add_compartment: q25, q50, q75 of the chromosome's finite values (pandas quantile, linear);
    > q75 StrongA, > q50 WeakA, > q25 WeakB, else StrongB, which in 3.6.1 includes a missing value (np.select default,
    missing=strong_b); missing=unclassified leaves it in no class, as the 1.x script did."""
    q25, q50, q75 = pd.Series(e1).quantile([0.25, 0.50, 0.75])
    cls = np.select([e1 > q75, e1 > q50, e1 > q25], ['StrongA', 'WeakA', 'WeakB'], default='StrongB').astype(object)
    if missing == 'unclassified':
        cls[~np.isfinite(e1)] = 'unclassified'
    return cls, (q25, q50, q75)


def merge_runs(df, labels):
    """bedtools merge -d 1 of the bins whose class is in `labels` (touching bins joined), per chromosome."""
    rows = []
    for chrom, g in df.loc[df['class'].isin(labels)].groupby('chrom', sort=False):
        s0 = e0 = None
        for s, e in zip(g.start.to_numpy(), g.end.to_numpy()):
            if s0 is not None and s <= e0 + 1:
                e0 = max(e0, e)
                continue
            if s0 is not None:
                rows.append((chrom, int(s0), int(e0)))
            s0, e0 = s, e
        if s0 is not None:
            rows.append((chrom, int(s0), int(e0)))
    return rows


def read_intervals(path):
    path = Path(path)
    head = path.read_text().splitlines()[:1]
    if head and head[0].split('\t')[:3] == ['chrom', 'start', 'end']:
        t = pd.read_csv(path, sep='\t')
    else:
        t = pd.read_csv(path, sep='\t', header=None, comment='#', usecols=[0, 1, 2], names=['chrom', 'start', 'end'])
        t = t.loc[~t.chrom.astype(str).str.startswith(('track', 'browser'))]
    t = t[['chrom', 'start', 'end']].astype({'start': 'int64', 'end': 'int64'})
    return t.drop_duplicates().reset_index(drop=True)


def annotate(domains, classes, fraction):
    """bedtools coverage of each domain by each class's merged intervals (covered bases / domain length), then the
    annotateTAD.py ordered rule: StrongA > f; StrongA+WeakA > f -> WeakA; StrongB > f; StrongB+WeakB > f -> WeakB;
    WeakA+WeakB > f -> Perturbated; else ambiguous (strict >, checked in integer bases: bp > f x length)."""
    rows = []
    by_chrom = {c: g for c, g in classes.groupby('chrom', sort=False)}
    for d in domains.itertuples():
        length = int(d.end - d.start)
        bp = {k: 0 for k in CLASSES + ['unclassified']}
        g = by_chrom.get(d.chrom)
        if g is not None:
            t = g.loc[(g.start < d.end) & (g.end > d.start)]
            ov = np.minimum(t.end.to_numpy(), d.end) - np.maximum(t.start.to_numpy(), d.start)
            for k, o in zip(t['class'].to_numpy(), ov):
                bp[k] += int(o)
        over = lambda b: length > 0 and b > fraction * length
        if over(bp['StrongA']):
            ann = 'StrongA'
        elif over(bp['StrongA'] + bp['WeakA']):
            ann = 'WeakA'
        elif over(bp['StrongB']):
            ann = 'StrongB'
        elif over(bp['StrongB'] + bp['WeakB']):
            ann = 'WeakB'
        elif over(bp['WeakA'] + bp['WeakB']):
            ann = 'Perturbated'
        else:
            ann = 'ambiguous'
        row = {'chrom': d.chrom, 'start': int(d.start), 'end': int(d.end), 'length': length}
        row.update({f'{k}_fraction': (bp[k] / length if length else np.nan) for k in CLASSES})
        row['unclassified_fraction'] = bp['unclassified'] / length if length else np.nan
        row['annotation'] = ann
        rows.append(row)
    return pd.DataFrame(rows)


def classed(track, column, missing):
    """(classes per bin, cutoff rows) of a track: classify() per chromosome, in the track's order."""
    for col in ('chrom', 'start', 'end', column):
        if col not in track.columns:
            raise ValueError(f'the track has no column {col!r} (columns {list(track.columns)}); give a '
                             'compartment_eigenvector track or name its column with column=')
    parts, cut_rows = [], []
    for chrom, g in track.groupby('chrom', sort=False):
        e1 = pd.to_numeric(g[column], errors='coerce').to_numpy(dtype=float)
        cls, (q25, q50, q75) = classify(e1, missing)
        parts.append(pd.DataFrame({'chrom': chrom, 'start': g.start.to_numpy(), 'end': g.end.to_numpy(), column: e1,
                                   'class': cls, 'no_pc1': ~np.isfinite(e1)}))
        cut_rows.append({'chrom': chrom, 'n_bins': len(e1), 'n_finite': int(np.isfinite(e1).sum()),
                         'n_no_pc1': int((~np.isfinite(e1)).sum()), 'q25': q25, 'q50': q50, 'q75': q75})
    classes = pd.concat(parts, ignore_index=True)
    classes['compartment'] = classes['class'].map(GROUP).fillna('unclassified')
    return classes, cut_rows


def transitions(classes, reference):
    """(table, summary columns, bins only on one side) of each bin's class against its class on the reference track,
    on the bins (chrom, start, end) both tracks hold with a class (a bin in no class, missing=unclassified, is left out,
    as the authors' notebook drops the bins one bed file lacks; with missing=strong_b a bin without a value is Strong B
    on that side, as in CustardPy 3.6.1's bed files). Per class pair the bins, their share of the reference class and
    of every bin compared (barplot_compartmentswitching.ipynb cells 3-5: Control class + sample class, value_counts,
    divided by the column sum), then the same for A/B (cells 14-16, the median split)."""
    key = ['chrom', 'start', 'end']
    both = classes[key + ['class']].merge(reference[key + ['class']], on=key, suffixes=('', '_reference'))
    only = len(classes) + len(reference) - 2 * len(both)
    both = both.loc[both['class'].isin(CLASSES) & both['class_reference'].isin(CLASSES)]
    n = len(both)
    rows = []
    for level, mine, theirs, names in (('class', both['class'], both['class_reference'], CLASSES),
                                       ('AB', both['class'].map(GROUP), both['class_reference'].map(GROUP), ['A', 'B'])):
        for r in names:
            of_r = int(theirs.eq(r).sum())
            for c in names:
                k = int((theirs.eq(r) & mine.eq(c)).sum())
                rows.append({'level': level, 'reference_class': r, 'class': c, 'bins': k,
                             'share_of_reference_class': k / of_r if of_r else np.nan, 'share': k / n if n else np.nan})
    table = pd.DataFrame(rows)
    same = int(both['class'].eq(both['class_reference']).sum())
    ab = int((both['class'].map(GROUP) != both['class_reference'].map(GROUP)).sum())
    summary = {'n_compared': n, 'same_class_share': same / n if n else np.nan,
               'ab_changed_share': ab / n if n else np.nan}
    return table, summary, only


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    missing, column, fraction = str(p['missing']), str(p['column']), float(p['domain_fraction'])
    if missing not in ('strong_b', 'unclassified'):
        raise ValueError(f"missing is unclassified or strong_b (classifyCompartment.py 3.6.1), not {missing!r}")
    classes, cut_rows = classed(pd.read_csv(job['inputs']['track'], sep='\t', dtype={'chrom': str}), column, missing)
    classes.to_csv(out / 'classes.tsv', sep='\t', index=False, float_format='%.17g')
    pd.DataFrame(cut_rows).to_csv(out / 'cutoffs.tsv', sep='\t', index=False, float_format='%.17g')
    runs = []
    for label, members in [(k, [k]) for k in CLASSES] + [('A', ['StrongA', 'WeakA']), ('B', ['WeakB', 'StrongB'])]:
        runs += [(c, s, e, label) for c, s, e in merge_runs(classes, members)]
    pd.DataFrame(runs, columns=['chrom', 'start', 'end', 'class']).to_csv(out / 'intervals.tsv', sep='\t', index=False)
    n, n_no = int(len(classes)), int(classes.no_pc1.sum())
    share = n_no / n if n else float('nan')
    assigned = 'StrongB' if missing == 'strong_b' else 'unclassified'
    summary = {'n_bins': n, 'n_no_pc1': n_no, 'share_no_pc1': share, 'no_pc1_class': assigned,
               **{f'n_{k}': int(classes['class'].eq(k).sum()) for k in CLASSES}}
    tables = {'classes': out / 'classes.tsv', 'intervals': out / 'intervals.tsv', 'cutoffs': out / 'cutoffs.tsv'}
    notes = []
    if missing == 'strong_b':
        notes.append(f'{n_no} of {n} bins ({share:.1%}) have no {column} and are classed StrongB, as CustardPy 3.6.1\'s '
                     'classifyCompartment.py does (missing=strong_b)'
                     + (' (they are counted in n_StrongB and in the StrongB share of every annotated domain)' if n_no else ''))
    else:
        notes.append(f'{n_no} of {n} bins ({share:.1%}) have no {column} and are in no class (missing=unclassified, '
                     'as the 1.x script; CustardPy 3.6.1 would class them StrongB)')
    facts = {'column': column, 'missing': missing, 'n_bins': n, 'n_no_pc1': n_no, 'share_no_pc1': share,
             'quantiles': 'per chromosome, of its finite values (pandas quantile, linear interpolation)',
             'tool': 'CustardPy 3.6.1 classifyCompartment.py (add_compartment, merge_compartmentfiles: bedtools merge '
                     '-d 1), ported to read an E1 track of the set; domain annotation: bedtools coverage by class and the '
                     'annotateTAD.py rule of Nakato et al. 2023 (threshold domain_fraction)'}
    domains = job['inputs'].get('domains') or {}
    if domains:
        ann_parts = []
        for name, path in domains.items():
            dom = align_chroms(read_intervals(path), classes.chrom.unique(), (f'domain set {name}', 'track'))
            left = sorted(set(dom.chrom) - set(classes.chrom))
            if left:
                notes.append(f'domain set {name}: {int(dom.chrom.isin(left).sum())} domains on chromosomes without a '
                             f'track ({left[:6]}) are left out')
            dom = dom.loc[dom.chrom.isin(set(classes.chrom))]
            a = annotate(dom, classes, fraction)
            a.insert(0, 'set', name)
            ann_parts.append(a)
        ann = pd.concat(ann_parts, ignore_index=True)
        ann.to_csv(out / 'annotation.tsv', sep='\t', index=False, float_format='%.17g')
        counts = (ann.groupby(['set', 'annotation']).size().unstack(fill_value=0)
                  .reindex(columns=ANNOTATIONS, fill_value=0).reset_index())
        counts.insert(1, 'n_domains', counts[ANNOTATIONS].sum(axis=1))
        counts.to_csv(out / 'annotation_counts.tsv', sep='\t', index=False)
        tables.update(annotation=out / 'annotation.tsv', annotation_counts=out / 'annotation_counts.tsv')
        summary['n_domains'] = int(len(ann))
        summary.update({f'domains_{k}': int(ann.annotation.eq(k).sum()) for k in ANNOTATIONS})
        facts['domain_fraction'] = fraction
    if job['inputs'].get('reference'):
        ref = align_chroms(pd.read_csv(job['inputs']['reference'], sep='\t'), classes.chrom.unique(),
                           ('reference', 'track'))
        reference, _ = classed(ref, column, missing)
        table, compared, only = transitions(classes, reference)
        if not compared['n_compared']:
            raise ValueError('the track and the reference share no bin with a class on both (chrom, start, end): give '
                             'a reference track at the same resolution, with the same chromosome names')
        table.to_csv(out / 'transitions.tsv', sep='\t', index=False, float_format='%.17g')
        tables['transitions'] = out / 'transitions.tsv'
        summary.update(compared)
        facts['transitions'] = ('each bin\'s class against its class on the reference track, both classed by the same '
                                'per-chromosome quartiles of their own values (ranks within each track): A/B here is '
                                'the median split of each, so about as many bins go A to B as B to A')
        if only:
            notes.append(f'{only} bins are on one track only (chrom, start, end) and are not compared')
    pd.DataFrame([summary]).to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    tables['summary'] = out / 'summary.tsv'
    facts['seconds'] = timer.seconds()
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
