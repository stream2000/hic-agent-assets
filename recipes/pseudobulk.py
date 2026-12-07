"""pseudobulk_expression: per-gene log-CPM of single-nucleus (or single-cell) count matrices summed over nuclei, and the
difference between two conditions (edgeR cpm, log = TRUE, prior.count; the pseudobulk of each condition is one library).

Inputs: counts: {condition: path}, a Matrix Market archive (.tar.gz) or folder with matrix.mtx, genes.tsv (or
features.tsv) and barcodes.tsv; rows = genes. Optional genes is a gene annotation for the loss audit. Params: reference, condition, prior_count.

edgeR 4 cpm(y, log = TRUE, prior.count = c): lib = column sums; c_j = c * lib_j / mean(lib); log2((y + c_j) /
(lib_j + 2 c_j) * 1e6). Genes are the union of two intact archives (a gene missing from one archive counts 0 there). With truncation, both
libraries are summed over their shared genes with complete feature rows.

Output logcpm.tsv: gene_id, reference_log_cpm, condition_log_cpm, log2FoldChange (condition - reference), and the raw
summed counts."""
import gzip
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

from _genes import read_genes
from _hic import Timer, read_job, write_result


def find(root, names):
    for name in names:
        hits = sorted(Path(root).rglob(name)) + sorted(Path(root).rglob(name + '.gz'))
        if hits:
            return hits[0]
    raise ValueError(f'none of {names} under {root}')


def recover_prefix(path, n_genes):
    """Sum the complete feature rows of a truncated, row-ordered integer coordinate matrix."""
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as source:
        if source.readline().split() != [b'%%MatrixMarket', b'matrix', b'coordinate', b'integer', b'general']:
            raise ValueError('only row-ordered integer count matrices can be recovered')
        line = source.readline()
        while line.startswith(b'%'):
            line = source.readline()
        rows, cells, declared = map(int, line.split())
        if rows != n_genes:
            raise ValueError(f'{rows} declared matrix rows but {n_genes} genes')
        sums, entries = np.zeros(rows, dtype=np.int64), np.zeros(rows, dtype=np.int64)
        last = 0
        for line in source:
            if not line.strip() or line.startswith(b'%'):
                continue
            fields = line.split()
            try:
                row, column, count = map(int, fields)
            except ValueError:
                # A torn record can still say which row it interrupted.
                match = re.match(rb'\s*(\d+)\s', line)
                row = int(match[1]) if match else last
                last = row if last <= row <= rows else last
                break
            if row < max(1, last) or row > rows or not 1 <= column <= cells or count < 0:
                raise ValueError('coordinates must be ordered by feature row with nonnegative counts')
            last = row
            sums[row - 1] += count
            entries[row - 1] += 1
        if not last or not entries[:last - 1].any() or entries.sum() >= declared:
            raise ValueError('no complete feature prefix of a truncated matrix')
    return sums[:last - 1], cells, int(entries[:last - 1].sum())


def totals(path, tmp):
    path = Path(path)
    root = path
    if path.is_file():
        root = Path(tmp) / path.name.replace('.tar.gz', '').replace('.tgz', '')
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path) as tar:
            tar.extractall(root)
    matrix = find(root, ['matrix.mtx'])
    genes = pd.read_csv(find(root, ['genes.tsv', 'features.tsv']), sep='\t', header=None, dtype=str)[0]
    try:
        m = scipy.io.mmread(str(matrix))
    except (ValueError, EOFError, IndexError) as error:
        try:
            sums, n_cells, n_entries = recover_prefix(matrix, len(genes))
        except (ValueError, EOFError) as reason:
            raise ValueError(f'{path}: {error}; feature rows cannot be recovered: {reason}') from error
        audit = {'n_features': len(genes), 'n_recovered': len(sums), 'n_entries_recovered': n_entries}
    else:
        sums = np.asarray(m.tocsr().sum(axis=1)).ravel()
        if len(sums) != len(genes):
            raise ValueError(f'{path}: {len(sums)} matrix rows but {len(genes)} genes')
        n_cells = m.shape[1]
        audit = None
    return pd.Series(sums, index=genes.iloc[:len(sums)].to_numpy()).groupby(level=0).sum(), n_cells, genes, audit


def loss_rows(condition, genes, n_recovered, chromosomes):
    """Count missing feature rows by chromosome, retaining the count with no annotation match."""
    frame = pd.DataFrame({'chrom': genes.map(chromosomes).fillna('unknown'),
                          'recovered': np.arange(len(genes)) < n_recovered})
    counts = frame.groupby('chrom').recovered.agg(['size', 'sum'])
    return [dict(condition=condition, chrom=chrom, n_dropped=int(row['size'] - row['sum']),
                 n_recovered=int(row['sum']))
            for chrom, row in counts.iterrows() if row['size'] > row['sum']]


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    archives = job['inputs']['counts']
    ref, cond = p['reference'], p['condition']
    for c in (ref, cond):
        if c not in archives:
            raise ValueError(f'no count archive for {c!r} (given: {list(archives)})')
    a, na, genes_a, audit_a = totals(archives[ref], job['tmp'])
    b, nb, genes_b, audit_b = totals(archives[cond], job['tmp'])
    audit = {c: entry for c, entry in ((ref, audit_a), (cond, audit_b)) if entry is not None}
    ids = a.index.intersection(b.index) if audit else a.index.union(b.index, sort=False)
    if not len(ids):
        raise ValueError('no shared genes with complete counts in both libraries')
    y = np.column_stack([a.reindex(ids).fillna(0).to_numpy(float), b.reindex(ids).fillna(0).to_numpy(float)])
    lib = y.sum(axis=0)
    c = float(p['prior_count']) * lib / lib.mean()
    logcpm = np.log2((y + c) / (lib + 2 * c) * 1e6)
    table = pd.DataFrame({'gene_id': ids, 'reference_log_cpm': logcpm[:, 0], 'condition_log_cpm': logcpm[:, 1],
                          'log2FoldChange': logcpm[:, 1] - logcpm[:, 0], 'reference_count': y[:, 0],
                          'condition_count': y[:, 1]})
    table.to_csv(out / 'logcpm.tsv', sep='\t', index=False, float_format='%.12g')
    facts = {'reference': ref, 'condition': cond, 'library_sizes': {ref: float(lib[0]), cond: float(lib[1])},
             'nuclei': {ref: int(na), cond: int(nb)}, 'genes': len(ids), 'prior_count': float(p['prior_count']),
             'seconds': timer.seconds()}
    notes = [f'each condition is one pseudobulk library ({na} and {nb} nuclei summed); log2FoldChange has no replicate '
             'variance, so it describes the two libraries and supports no per-gene test (edgeR User\'s Guide, no replicates)']
    tables = {'logcpm': out / 'logcpm.tsv'}
    if audit:
        chromosomes = {}
        if job['inputs'].get('genes'):
            annotation = read_genes(job['inputs']['genes'])
            chromosomes = annotation.drop_duplicates('gene_id').set_index('gene_id').chrom
        dropped = [row for condition, genes in ((ref, genes_a), (cond, genes_b)) if condition in audit
                   for row in loss_rows(condition, genes, audit[condition]['n_recovered'], chromosomes)]
        by_chrom = pd.DataFrame(dropped)
        by_chrom.to_csv(out / 'dropped_genes.tsv', sep='\t', index=False)
        detail = ', '.join(f"{r['condition']} {r['chrom']}: {r['n_dropped']:,}"
                           + (' (all)' if r['n_recovered'] == 0 and r['chrom'] != 'unknown' else '') for r in dropped)
        pd.DataFrame([{'n_dropped': by_chrom.n_dropped.sum(), 'dropped_by_chromosome': detail}]).to_csv(
            out / 'recovery.tsv', sep='\t', index=False)
        tables.update(recovery=out / 'recovery.tsv', dropped_genes=out / 'dropped_genes.tsv')
        facts['matrix_recovery'] = audit
    write_result(job, tables=tables, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
