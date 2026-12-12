"""Gene helpers: genes and their transcription start sites from a GTF/GFF (gzipped or not) or a gene table, placed in
map bins. A TSS is the start of a + gene and end - 1 of a - gene, 0-based (GTF coordinates are 1-based inclusive, so
a + gene's TSS is start - 1 and a - gene's is end - 1)."""
import gzip
import re

import numpy as np
import pandas as pd

from _hic import name_map

ATTR = re.compile(r'(\S+)[ =]"?([^";]*)"?;?')


def _open(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


def read_genes(path, feature='gene', attributes=('gene_id', 'gene_name', 'gene_biotype', 'gene_type')):
    """DataFrame chrom, start, end (0-based half-open), strand, tss, and the named attributes, one row per `feature` row
    of a GTF/GFF3. A TSV with a header (chrom, start, end, strand, gene_id ...) is read as 0-based already."""
    path = str(path)
    if path.endswith(('.tsv', '.tsv.gz', '.txt', '.txt.gz', '.bed', '.bed.gz')):
        t = pd.read_csv(path, sep='\t')
        if 'chrom' not in t:   # a headerless BED6+: chrom start end name score strand ...
            t = pd.read_csv(path, sep='\t', header=None, comment='#')
            t = t.rename(columns={0: 'chrom', 1: 'start', 2: 'end', 3: 'gene_id', 4: 'score', 5: 'strand'})
        t['chrom'] = t.chrom.astype(str)
        if 'tss' not in t:
            t['tss'] = np.where(t.strand == '-', t.end - 1, t.start)
        return t
    rows = []
    with _open(path) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            f = line.rstrip('\n').split('\t')
            if len(f) < 9 or f[2] != feature:
                continue
            attrs = dict(ATTR.findall(f[8]))
            start, end = int(f[3]) - 1, int(f[4])
            row = {'chrom': f[0], 'start': start, 'end': end, 'strand': f[6],
                   'tss': end - 1 if f[6] == '-' else start}
            for a in attributes:
                row[a] = attrs.get(a, attrs.get(a.replace('gene_', ''), ''))
            row['_attrs'] = attrs
            rows.append(row)
    if not rows:
        raise ValueError(f'no {feature!r} rows in {path}')
    return pd.DataFrame(rows)


def place_in_bins(genes, bins):
    """genes with columns chrom (renamed to the map's names), bin_start; genes on chromosomes the map lacks are dropped.
    bins: the map's bin table (chrom, start, end)."""
    mapping = name_map(genes.chrom.unique(), bins.chrom.astype(str).unique(), join=('genes', 'bins'))
    g = genes.copy()
    g['chrom'] = g.chrom.map(mapping)
    g = g.dropna(subset=['chrom'])
    size = int((bins.end - bins.start).mode().iloc[0])
    g['bin_start'] = (g.tss // size) * size
    return g, len(genes) - len(g)


def gene_density(genes, bins):
    """Genes per bin by TSS, aligned to `bins` (chrom, start, end) as a column 'genes'."""
    g, _ = place_in_bins(genes, bins)
    counts = g.groupby(['chrom', 'bin_start']).size().rename('genes').reset_index().rename(columns={'bin_start': 'start'})
    out = bins[['chrom', 'start', 'end']].copy()
    out['chrom'] = out.chrom.astype(str)
    out = out.merge(counts, on=['chrom', 'start'], how='left')
    out['genes'] = out.genes.fillna(0).astype(float)
    return out


VERSION = re.compile(r'\.\d+$')


def match_ids(given, pool):
    """For each given gene id, the rows of `pool` (gene ids) it names: the rows holding the full id; for an id with
    none, the rows whose id is the same without a version suffix (.N, as Ensembl's ENSG00000223972.5), the suffix
    dropped on both sides. An entry naming one row is matched; none is missing; several are ambiguous."""
    pool = [str(x) for x in pool]
    full, stable = {}, {}
    for i, x in enumerate(pool):
        full.setdefault(x, []).append(i)
        stable.setdefault(VERSION.sub('', x), []).append(i)
    return [full.get(str(x)) or stable.get(VERSION.sub('', str(x)), []) for x in given]


def gene_values(genes, values_path=None, value_column='value', id_column='gene_id'):
    """genes with a numeric 'value': from `values_path` (a table with id_column and value_column, each gene's id matched
    to one row of it by match_ids; a gene naming no row or several has no value, and the two counts are kept in
    attrs['value_ids'] for value_ids) or from the genes table's own value_column."""
    g = genes.copy()
    if values_path:
        v = pd.read_csv(values_path, sep='\t')
        if id_column not in v or value_column not in v:
            raise ValueError(f'{values_path} needs columns {id_column!r} and {value_column!r} (has {list(v.columns)[:12]})')
        rows = match_ids(g[id_column], v[id_column])
        values = v[value_column].to_numpy()
        g['value'] = [values[r[0]] if len(r) == 1 else np.nan for r in rows]
        g.attrs['value_ids'] = {'genes_naming_several_value_rows': sum(len(r) > 1 for r in rows),
                                'genes_naming_no_value_row': sum(not r for r in rows)}
    else:
        # the genes table's own column, or GTF attributes (for example RPKM1 of an ENCODE gene GTF); several names
        # joined by commas give their mean (two replicate columns)
        names = [c.strip() for c in str(value_column).split(',') if c.strip()]
        cols = []
        for c in names:
            if c in g:
                cols.append(pd.to_numeric(g[c], errors='coerce'))
            elif '_attrs' in g and g['_attrs'].map(lambda a: c in a).any():
                cols.append(pd.to_numeric(g['_attrs'].map(lambda a: a.get(c)), errors='coerce'))
            else:
                raise ValueError(f'no values: give a values table, or a genes table / GTF attribute named {c!r}')
        g['value'] = pd.concat(cols, axis=1).mean(axis=1, skipna=False) if len(cols) > 1 else cols[0]
    g['value'] = pd.to_numeric(g['value'], errors='coerce')
    return g


def value_ids(genes):
    """Facts and a note from gene_values with a values table: the genes whose id names several rows of it and those
    naming none, both left without a value. Nothing when the values came from the genes table."""
    counts = genes.attrs.get('value_ids')
    if not counts:
        return {}, []
    several, none = counts['genes_naming_several_value_rows'], counts['genes_naming_no_value_row']
    notes = [f'{several} genes name several rows of the values table and {none} name none; neither has a value']
    return dict(counts), notes if several or none else []


def class_test(frame, a, b, **key):
    """Two classes of genes (or bins) compared on 'value': n, medians, means, differences a - b, two-sided Mann-Whitney U
    (scipy default method) and auc = U / (n_a n_b) = P(a > b) + P(tie)/2. Values that are not finite are counted apart."""
    from scipy import stats
    fin = np.isfinite(frame['value'].to_numpy(float))
    in_a, in_b = frame['class'].eq(a).to_numpy(), frame['class'].eq(b).to_numpy() if b != '__rest__' else None
    if b == '__rest__':
        in_b = frame['class'].notna().to_numpy() & ~in_a
    x = frame['value'].to_numpy(float)[in_a & fin]
    y = frame['value'].to_numpy(float)[in_b & fin]
    row = dict(key, class_a=a, class_b='all other classes' if b == '__rest__' else b, n_a=len(x), n_b=len(y),
               n_missing=int(((in_a | in_b) & ~fin).sum()), n_unclassified=int((~(in_a | in_b)).sum()))
    if len(x) and len(y):
        u = stats.mannwhitneyu(x, y, alternative='two-sided')
        row.update(median_a=float(np.median(x)), median_b=float(np.median(y)), mean_a=float(x.mean()),
                   mean_b=float(y.mean()), median_difference=float(np.median(x) - np.median(y)),
                   mean_difference=float(x.mean() - y.mean()), U=float(u.statistic), p=float(u.pvalue),
                   auc=float(u.statistic) / (len(x) * len(y)))
    return row


def sign_class(v):
    v = np.asarray(v, dtype=float)
    return np.where(v > 0, 'A', np.where(v < 0, 'B', None))
