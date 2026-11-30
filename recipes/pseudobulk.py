"""pseudobulk_expression: per-gene log-CPM of single-nucleus (or single-cell) count matrices summed over nuclei, and the
difference between two conditions (edgeR cpm, log = TRUE, prior.count; the pseudobulk of each condition is one library).

Inputs: counts: {condition: path}, a Matrix Market archive (.tar.gz) or folder with matrix.mtx, genes.tsv (or
features.tsv) and barcodes.tsv; rows = genes. Params: reference, condition, prior_count.

edgeR 4 cpm(y, log = TRUE, prior.count = c): lib = column sums; c_j = c * lib_j / mean(lib); log2((y + c_j) /
(lib_j + 2 c_j) * 1e6). Genes are the union of both archives (a gene missing from one archive counts 0 there).

Output logcpm.tsv: gene_id, reference_log_cpm, condition_log_cpm, log2FoldChange (condition - reference), and the raw
summed counts."""
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

from _hic import Timer, read_job, write_result


def find(root, names):
    for name in names:
        hits = sorted(Path(root).rglob(name)) + sorted(Path(root).rglob(name + '.gz'))
        if hits:
            return hits[0]
    raise ValueError(f'none of {names} under {root}')


def totals(path, tmp):
    path = Path(path)
    root = path
    if path.is_file():
        root = Path(tmp) / path.name.replace('.tar.gz', '').replace('.tgz', '')
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path) as tar:
            tar.extractall(root)
    m = scipy.io.mmread(str(find(root, ['matrix.mtx'])))
    genes = pd.read_csv(find(root, ['genes.tsv', 'features.tsv']), sep='\t', header=None, dtype=str)[0]
    sums = np.asarray(m.tocsr().sum(axis=1)).ravel()
    if len(sums) != len(genes):
        raise ValueError(f'{path}: {len(sums)} matrix rows but {len(genes)} genes')
    n_cells = m.shape[1]
    return pd.Series(sums, index=genes.to_numpy()).groupby(level=0).sum(), n_cells


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    archives = job['inputs']['counts']
    ref, cond = p['reference'], p['condition']
    for c in (ref, cond):
        if c not in archives:
            raise ValueError(f'no count archive for {c!r} (given: {list(archives)})')
    a, na = totals(archives[ref], job['tmp'])
    b, nb = totals(archives[cond], job['tmp'])
    ids = list(dict.fromkeys(list(a.index) + list(b.index)))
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
    write_result(job, tables={'logcpm': out / 'logcpm.tsv'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
