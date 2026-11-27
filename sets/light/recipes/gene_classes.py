"""expression_by_compartment and expression_change_by_compartment_switch: per-gene values (expression, or a change
between conditions) read by the compartment class of each gene's TSS bin.

A gene's position is its TSS (start of a + gene, end - 1 of a - gene, 0-based); its class is that of the map bin
containing it. Classes compared with class_test (_genes.py): n, medians, means, differences, two-sided Mann-Whitney U
and auc = U / (n_a n_b). The unit of these p values is the gene: neighbouring genes share a bin, so p is optimistic and
it is not a test of a condition contrast; read auc and the differences.

mode by_compartment (per sample): inputs track (the sample's E1 table, or any class table), genes, values (optional).
  classes sign: A = track_column > 0 vs B < 0. classes labels: the label in track_column; each label vs all others.
mode by_switch (group): inputs tracks (per-sample E1 tables with their conditions), genes, values (optional);
  params reference, condition. Each condition's complete-replicate mean E1 (a bin missing in any member has no mean);
  classes <ref>-to-<cond> by the two signs; A-to-B vs A-to-A and B-to-A vs B-to-B.
Outputs: tests.tsv, gene_classes.tsv (every gene with its bin, class and value)."""
import numpy as np
import pandas as pd

from _genes import class_test, gene_values, place_in_bins, read_genes, sign_class
from _hic import Timer, read_job, write_result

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


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    genes = read_genes(job['inputs']['genes'])
    genes = gene_values(genes, job['inputs'].get('values'), p['value_column'], p['id_column'])
    col = p['track_column']
    facts, notes = {'genes': len(genes), 'genes_with_value': int(genes.value.notna().sum())}, []
    if p['mode'] == 'by_compartment':
        track = read_track(job['inputs']['track'], col)
        g, dropped = attach(genes, track)
        if p['classes'] == 'sign':
            g['class'] = sign_class(g[col])
            rows = [class_test(g, 'A', 'B')]
        else:
            g['class'] = g[col].where(g[col].notna() & (g[col].astype(str) != ''), None)
            labels = sorted(x for x in g['class'].dropna().unique())
            rows = [class_test(g, lab, '__rest__') for lab in labels]
    elif p['mode'] == 'by_switch':
        ref, cond = p['reference'], p['condition']
        frames = {}
        for item in job['inputs']['tracks']:
            t = read_track(item['path'], col).set_index(KEY)[col]
            frames.setdefault(item.get('group', ''), []).append(t.rename(item['label']))
        for c in (ref, cond):
            if c not in frames:
                raise ValueError(f'no E1 tracks of condition {c!r} (conditions: {list(frames)})')
        means = {c: pd.concat(frames[c], axis=1).mean(axis=1, skipna=False) for c in (ref, cond)}
        bins = pd.concat([means[ref].rename('reference_E1'), means[cond].rename('condition_E1')], axis=1).reset_index()
        g, dropped = attach(genes, bins)
        a, b = sign_class(g.reference_E1), sign_class(g.condition_E1)
        g['class'] = [f'{x}-to-{y}' if x is not None and y is not None else None for x, y in zip(a, b)]
        rows = [class_test(g, 'A-to-B', 'A-to-A', reference=ref, condition=cond),
                class_test(g, 'B-to-A', 'B-to-B', reference=ref, condition=cond)]
        counts = g['class'].value_counts().to_dict()
        facts.update(members={c: [s.name for s in frames[c]] for c in (ref, cond)}, genes_per_class=counts)
        notes.append(f'classes from the complete-replicate mean E1 of {ref} ({len(frames[ref])} maps) and {cond} '
                     f'({len(frames[cond])} maps); a bin near E1 = 0 can change sign with sampling noise')
    else:
        raise ValueError(f'mode is by_compartment or by_switch, got {p["mode"]!r}')
    pd.DataFrame(rows).to_csv(out / 'tests.tsv', sep='\t', index=False, float_format='%.10g')
    keep = [c for c in ['chrom', 'tss', 'strand', p['id_column'], 'gene_name', 'bin_start', 'class', 'value',
                        col, 'reference_E1', 'condition_E1'] if c in g]
    g[keep].to_csv(out / 'gene_classes.tsv', sep='\t', index=False, float_format='%.10g')
    facts.update(genes_on_other_chromosomes=int(dropped), seconds=timer.seconds())
    if dropped:
        notes.append(f'{dropped} genes are on chromosomes the map does not have and are left out')
    notes.append('p counts genes as independent; genes in one bin share their class, so read auc and the differences')
    write_result(job, tables={'tests': out / 'tests.tsv', 'gene_classes': out / 'gene_classes.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
