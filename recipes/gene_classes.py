"""expression_by_compartment and expression_change_by_compartment_switch: per-gene values (expression, or a change
between conditions) read by the compartment class of each gene's TSS bin.

A gene's position is its TSS (start of a + gene, end - 1 of a - gene, 0-based); its class is that of the map bin
containing it. Classes compared with class_test (_genes.py): n, medians, means, differences, two-sided Mann-Whitney U
and auc = U / (n_a n_b). The unit of these p values is the gene: neighbouring genes share a bin, so p is optimistic and
it is not a test of a condition contrast; read auc and the differences.

mode by_compartment (per sample): inputs track (the sample's E1 table, or any class table), genes, values (optional).
  classes sign: A = track_column > 0 vs B < 0. classes labels: the label in track_column; each label vs all others.
  Beside the per-gene test, the same classes over bins (bin_* columns): each classified bin of the track holds the sum
  of the values of the genes whose TSS it contains (0 where none has a value), so the bin reading carries gene
  density; bin_median_difference, bin_mean_difference, bin_auc and the spatial reading over bins, and
  bin_genes_per_bin_a/b (mean genes with a value per classified bin of each class).
mode by_switch (group): inputs tracks (per-sample E1 tables with their conditions), genes, values (optional);
  params reference, condition. Each condition's complete-replicate mean E1 (a bin missing in any member has no mean);
  classes <ref>-to-<cond> by the two signs; A-to-B vs A-to-A and B-to-A vs B-to-B (the stable genes of the same start),
  and beside it each switched class vs all stable genes (*_all_stable). between_stable: 1 when the switched
  class's median lies between the medians of A-to-A and B-to-B (the two references can then differ in sign: the
  direction is not established), else 0; facts stable_medians.
  classes consensus: a bin's class in a condition is A when every sample of the condition has E1 > 0 there, B when
  every one has E1 < 0, and none when they disagree or one has no value (e1_concordance consensus_bins.tsv's rule); a
  condition with one sample takes its sign.
Spatial reading (_spatial.py, permutation=circular_shift): per test row, p_perm = the same auc against permutations
circular shifts of the class track along each chromosome (genes keep their positions and values; each gene reads the
class of the rotated bin it sits in), and the 95 % interval of median_difference and auc from resampling chromosome
blocks (whole chromosomes by default). Seeded by seed.
Outputs: tests.tsv, gene_classes.tsv (every gene with its bin, class and value)."""
import numpy as np
import pandas as pd

from _genes import class_test, gene_values, place_in_bins, read_genes, sign_class, value_ids
from _hic import Timer, align_track, read_job, write_result
from _spatial import Rotation, arm_blocks, class_reading, dense_grid, headline, method_flags, off_centre

KEY = ['chrom', 'start', 'end']


def read_track(path, column):
    t = pd.read_csv(path, sep='\t')
    t['chrom'] = t.chrom.astype(str)
    if column not in t:
        raise ValueError(f'{path} has no column {column!r} (has {list(t.columns)[:12]})')
    return t[KEY + [column]]


def attach(genes, bins_table):
    """genes placed in the bins of bins_table (chrom start end ...): adds the table's columns at the TSS bin."""
    g, dropped = place_in_bins(genes, bins_table[KEY])
    bt = bins_table.rename(columns={'start': 'bin_start', 'end': 'bin_end'})
    return g.merge(bt, on=['chrom', 'bin_start'], how='left'), dropped


def consensus_class(frame):
    """A / B when every column is > 0 / < 0; None when they disagree or one is not finite (e1_concordance's rule)."""
    v = frame.to_numpy(float)
    ok = np.isfinite(v).all(axis=1)
    pos, neg = (v > 0).all(axis=1), (v < 0).all(axis=1)
    return np.where(ok & pos, 'A', np.where(ok & neg, 'B', None)).astype(object)


def spatial(g, bins, tests, p, references, notes, bin_values=None):
    """Add the spatial reading to each test row: g = genes with chrom, tss, value, class, _row (row of `bins`);
    bins = the class track in genome order with a 'class' column."""
    if p.get('permutation', 'circular_shift') == 'none':
        notes.append('permutation=none: no circular-shift p or block interval; p counts genes as independent')
        return tests, {}
    dense = dense_grid(bins.chrom, bins.start, bins.end)
    bin_row = np.arange(len(bins))
    arms = references.get('arms') if p.get('bootstrap_blocks', 'chrom') == 'arms' else None
    gene_row, labels = g._row.to_numpy(int), bins['class'].to_numpy(object)
    if dense is not None:                       # rotate the genome's bin grid: bins absent from the table move too
        grid, bin_row = dense
        labels = np.full(len(grid), None, dtype=object)
        labels[bin_row] = bins['class'].to_numpy(object)
        gene_row = np.where(gene_row >= 0, bin_row[np.maximum(gene_row, 0)], -1)
        rotation = Rotation(grid.chrom, grid.start)
    else:
        rotation = Rotation(bins.chrom.astype(str), bins.start)
        notes.append('the class table has rows of uneven width: the shift moves whole rows (segments), not bp')
    block, _, kind = arm_blocks(g.chrom, g.tss, arms, notes)
    if bin_values is not None:
        bin_block, _, _ = arm_blocks(bins.chrom, bins.start, arms)
    draws, seed = int(p['permutations']), int(p['seed'])
    rows = []
    for row in tests:
        b = '__rest__' if row['class_b'] == 'all other classes' else row['class_b']
        extra = class_reading(g.value.to_numpy(float), gene_row, labels, rotation, block, row['class_a'], b,
                              draws=draws, seed=seed)
        if bin_values is not None:
            bin_extra = class_reading(bin_values, bin_row, labels, rotation, bin_block, row['class_a'], b,
                                      draws=draws, seed=seed)
            extra.update({f'bin_{key}': value for key, value in bin_extra.items()})
        rows.append({**row, **extra})
    notes.append(headline('class track rotated, genes fixed', draws, kind, unit='genes'))
    if bin_values is not None:
        notes.append('Bin sums have their own circular-shift test and chromosome-block intervals. These are spatial readings.')
    what = lambda r: f"{r['class_a']} vs {r['class_b']}"
    notes.extend(off_centre(rows, what))
    out = {'permutation': 'circular shift of the class track along each chromosome (bins rotated, genes fixed)',
           'bootstrap_blocks': kind, 'permutations': draws, 'seed': seed}
    flags = method_flags(rows, what)
    if flags:
        out['method_flags'] = flags
    return rows, out


def bin_reading(g, track, rows):
    """The class test over bins: per classified bin of `track`, the sum of its genes' finite values (0 without one);
    beside it the mean number of genes (TSSs with a value) per classified bin of each class."""
    v = g.loc[np.isfinite(g.value.to_numpy(float))]
    by_bin = v.value.groupby([v.chrom.astype(str), v.bin_start.astype(np.int64)])
    bins = track[['chrom', 'start', 'class']].copy()
    key = pd.MultiIndex.from_arrays([bins.chrom.astype(str), bins.start.astype(np.int64)])
    bins['value'] = by_bin.sum().reindex(key).fillna(0.0).to_numpy()
    genes = by_bin.size().reindex(key).fillna(0).to_numpy()
    cls = bins['class'].to_numpy(object)
    out = []
    for row in rows:
        b = '__rest__' if row['class_b'] == 'all other classes' else row['class_b']
        t = class_test(bins, row['class_a'], b)
        in_a = cls == row['class_a']
        in_b = (pd.notna(cls) & ~in_a) if b == '__rest__' else cls == b
        out.append({**row, 'bin_n_a': t['n_a'], 'bin_n_b': t['n_b'],
                    **{f'bin_{k}': t.get(k, np.nan) for k in ('median_difference', 'mean_difference', 'auc')},
                    'bin_genes_per_bin_a': float(genes[in_a].mean()) if in_a.any() else np.nan,
                    'bin_genes_per_bin_b': float(genes[in_b].mean()) if in_b.any() else np.nan})
    return out, bins.value.to_numpy(float)


def between_stable(switched, stable_a, stable_b):
    """1 when the switched genes' median lies between the medians of the two stable classes (inclusive): against the
    stable genes of its start and against all stable genes the effect can then take either sign, so its direction is
    not established; 0 when it lies beyond both; nan without the three medians."""
    if any(x is None or not np.isfinite(x) for x in (switched, stable_a, stable_b)):
        return np.nan
    return int(min(stable_a, stable_b) <= switched <= max(stable_a, stable_b))


def track_rows(g, bins):
    """Each gene's row in `bins` (genome order), -1 when its bin is not in the track."""
    index = pd.Series(np.arange(len(bins)), index=pd.MultiIndex.from_arrays([bins.chrom.astype(str), bins.start.astype(np.int64)]))
    key = pd.MultiIndex.from_arrays([g.chrom.astype(str), g.bin_start.astype(np.int64)])
    return index.reindex(key).fillna(-1).astype(int).to_numpy()


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    genes = read_genes(job['inputs']['genes'])
    genes = gene_values(genes, job['inputs'].get('values'), p['value_column'], p['id_column'])
    col = p['track_column']
    facts, notes = value_ids(genes)
    facts = {'genes': len(genes), 'genes_with_value': int(genes.value.notna().sum()), **facts}
    bin_values = None
    if p['mode'] == 'by_compartment':
        track = read_track(job['inputs']['track'], col)
        track = track.drop_duplicates(KEY).sort_values(['chrom', 'start'], kind='stable').reset_index(drop=True)
        if p['classes'] == 'sign':
            track['class'] = sign_class(track[col]).astype(object)
        else:
            track['class'] = track[col].where(track[col].notna() & (track[col].astype(str) != ''), None).astype(object)
        g, dropped = attach(genes, track)
        if p['classes'] == 'sign':
            rows = [class_test(g, 'A', 'B')]
        else:
            labels = sorted(x for x in g['class'].dropna().unique())
            rows = [class_test(g, lab, '__rest__') for lab in labels]
        rows, bin_values = bin_reading(g, track, rows)
    elif p['mode'] == 'by_switch':
        ref, cond = p['reference'], p['condition']
        frames, names = {}, {}
        for item in job['inputs']['tracks']:
            t = align_track(read_track(item['path'], col), names, item['label']).set_index(KEY)[col]
            frames.setdefault(item.get('group', ''), []).append(t.rename(item['label']))
        for c in (ref, cond):
            if c not in frames:
                raise ValueError(f'no E1 tracks of condition {c!r} (conditions: {list(frames)})')
        wide = {c: pd.concat(frames[c], axis=1) for c in (ref, cond)}
        means = {c: wide[c].mean(axis=1, skipna=False) for c in (ref, cond)}
        bins = pd.concat([means[ref].rename('reference_E1'), means[cond].rename('condition_E1')], axis=1)
        if p['classes'] == 'consensus':
            a, b = consensus_class(wide[ref].reindex(bins.index)), consensus_class(wide[cond].reindex(bins.index))
        else:
            a, b = sign_class(bins.reference_E1), sign_class(bins.condition_E1)
        bins['class'] = np.array([f'{x}-to-{y}' if x is not None and y is not None else None for x, y in zip(a, b)],
                                 dtype=object)
        other_rule = 'consensus' if p['classes'] == 'sign' else 'sign'
        if other_rule == 'consensus':
            oa, ob = consensus_class(wide[ref].reindex(bins.index)), consensus_class(wide[cond].reindex(bins.index))
        else:
            oa, ob = sign_class(bins.reference_E1), sign_class(bins.condition_E1)
        bins['other_class'] = np.array([f'{x}-to-{y}' if x is not None and y is not None else None
                                        for x, y in zip(oa, ob)], dtype=object)
        bins = bins.reset_index()
        bins['chrom'] = bins.chrom.astype(str)
        bins = bins.sort_values(['chrom', 'start'], kind='stable').reset_index(drop=True)
        g, dropped = attach(genes, bins)
        rows = [class_test(g, 'A-to-B', 'A-to-A', reference=ref, condition=cond),
                class_test(g, 'B-to-A', 'B-to-B', reference=ref, condition=cond)]
        # readings beside the main one, from the same job: the other reference (all stable genes, A-to-A and B-to-B
        # together) and the other class rule (sign of the condition means, or the classes every map agrees on)
        other = other_rule
        g_stable = g.assign(**{'class': g['class'].replace({'A-to-A': 'stable', 'B-to-B': 'stable'})})
        g_other = g.assign(**{'class': g.other_class})
        stable = {c: class_test(g, c, 'B-to-B' if c == 'A-to-A' else 'A-to-A') for c in ('A-to-A', 'B-to-B')}
        for row in rows:
            a, b = row['class_a'], row['class_b']
            pooled = class_test(g_stable, a, 'stable')
            alt = class_test(g_other, a, b)
            row.update({f'{k}_all_stable': pooled.get(k) for k in ('n_b', 'median_difference', 'auc', 'p')})
            row['between_stable'] = between_stable(row.get('median_a'), stable['A-to-A'].get('median_a'),
                                                stable['B-to-B'].get('median_a'))
            row.update({f'{k}_{other}': alt.get(k) for k in ('n_a', 'n_b', 'median_difference', 'auc', 'p')})
        counts = g['class'].value_counts().to_dict()
        facts.update(members={c: [s.name for s in frames[c]] for c in (ref, cond)}, genes_per_class=counts)
        facts['stable_medians'] = {c: {'median': stable[c].get('median_a'), 'genes': stable[c]['n_a']}
                                   for c in ('A-to-A', 'B-to-B')}
        between = [r['class_a'] for r in rows if r['between_stable'] == 1]
        if between:
            notes.append(f'{", ".join(between)}: the median of the switched genes lies between the medians of A-to-A '
                         'and B-to-B genes, so the two references (stable genes of the same start, all stable genes) '
                         'can give opposite signs: the direction of the switch effect is not established')
        g = g.drop(columns='other_class')
        bins = bins.drop(columns='other_class')
        facts['readings_beside'] = {'all_stable': '*_all_stable: the switched genes against all stable genes',
                                    other: f'*_{other}: the same test with classes={other}'}
        if p['classes'] == 'consensus':
            notes.append(f'classes replicates agree on: A or B in every map of {ref} ({len(frames[ref])} maps) and of '
                         f'{cond} ({len(frames[cond])} maps); {int(bins["class"].isna().sum())} bins where maps disagree '
                         'or one has no value are left out')
        else:
            notes.append(f'classes from the complete-replicate mean E1 of {ref} ({len(frames[ref])} maps) and {cond} '
                         f'({len(frames[cond])} maps); a bin near E1 = 0 can change sign with sampling noise')
    else:
        raise ValueError(f'mode is by_compartment or by_switch, got {p["mode"]!r}')
    track_table = track if p['mode'] == 'by_compartment' else bins
    g['_row'] = track_rows(g, track_table)
    rows, spatial_facts = spatial(g, track_table, rows, p, job.get('references') or {}, notes, bin_values)
    facts.update(spatial_facts)
    pd.DataFrame(rows).to_csv(out / 'tests.tsv', sep='\t', index=False, float_format='%.10g')
    keep = [c for c in ['chrom', 'tss', 'strand', p['id_column'], 'gene_name', 'bin_start', 'class', 'value',
                        col, 'reference_E1', 'condition_E1'] if c in g]
    g[keep].to_csv(out / 'gene_classes.tsv', sep='\t', index=False, float_format='%.10g')
    facts.update(genes_on_other_chromosomes=int(dropped), seconds=timer.seconds())
    if dropped:
        notes.append(f'{dropped} genes are on chromosomes the map does not have and are left out')
    write_result(job, tables={'tests': out / 'tests.tsv', 'gene_classes': out / 'gene_classes.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
