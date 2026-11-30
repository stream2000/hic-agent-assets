"""genes_near_boundaries: CustardPy's DEG_boundary_analysis (custardpy 0.9.2): the share of genes near a set of
boundaries that are test genes (DEGs), at every distance from 0 to max_distance, against the same share near random
draws of as many boundaries from a background set.

Inputs: boundaries (test boundaries), background_boundaries, genes (all genes: GTF/GFF, gene BED or TSV), test_genes
(the genes to test: a BED, as the script's --gene_test, or a table / list of gene ids found in genes).
Params: max_distance, step, n_permutations, seed, id_column.

As the script (set_border, calculate_ratio, back_function, permutation_test_ratio): at distance d every boundary is
widened to [max(start - d, 0), end + d); a gene is near when it overlaps a widened boundary by one base or more
(bedtools intersect -u); ratio = test genes near / genes near (0 when no gene is near). The null at d: n_permutations
draws of len(boundaries) background boundaries without replacement (pandas DataFrame.sample, numpy RandomState), the
ratio of each draw; the script's quantiles (0.25, 0.75, 0.05, 0.95, 0.025, 0.975, numpy linear). The draws follow
the script's order (all draws at 0, then at step, ...), so the script seeded with numpy.random.seed(seed) gives the
same draws. The script writes only its figure; the table here holds its values, with the null mean and the share of
draws at or above (below) the observed ratio as empirical one-sided p, (1 + count) / (1 + n_permutations).

Outputs: profile.tsv (one row per distance), draws.tsv (each draw's ratio per distance), summary.tsv (= profile)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from _genes import read_genes
from _hic import Timer, read_job, write_result

QUANTILES = [('null_q25', 0.25), ('null_q75', 0.75), ('null_q05', 0.05), ('null_q95', 0.95), ('null_q025', 0.025),
             ('null_q975', 0.975)]


def read_intervals(path, what):
    path = Path(path)
    first = path.read_text().splitlines()[:1]
    cols = first[0].split('\t') if first else []
    if cols[:3] in (['chrom', 'start', 'end'], ['chromosome', 'start', 'end']):
        t = pd.read_csv(path, sep='\t').iloc[:, :3]
    else:
        t = pd.read_csv(path, sep='\t', header=None, comment='#').iloc[:, :3]
    t.columns = ['chrom', 'start', 'end']
    if t.empty:
        raise ValueError(f'{what}: {path} holds no interval')
    t['chrom'] = t.chrom.astype(str)
    return t.astype({'start': 'int64', 'end': 'int64'}).reset_index(drop=True)


def test_gene_table(path, genes, id_column):
    """A BED (chrom start end ...) as the script reads it, or gene ids (one per line, or a headed table with
    id_column) looked up in genes."""
    path = Path(path)
    head = path.read_text().splitlines()[:1]
    cols = head[0].split('\t') if head else []
    if len(cols) >= 3 and (cols[:3] in (['chrom', 'start', 'end'], ['chromosome', 'start', 'end'])
                           or (cols[1].lstrip('-').isdigit() and cols[2].lstrip('-').isdigit())):
        return read_intervals(path, 'test_genes'), 'bed', 0
    t = pd.read_csv(path, sep='\t')
    ids = t[id_column] if id_column in t.columns else pd.read_csv(path, sep='\t', header=None)[0]
    ids = set(ids.astype(str))
    if id_column not in genes.columns:
        raise ValueError(f'test_genes are ids but genes has no {id_column!r} column (columns {list(genes.columns)})')
    sel = genes.loc[genes[id_column].astype(str).isin(ids), ['chrom', 'start', 'end']].reset_index(drop=True)
    return sel, 'ids', len(ids - set(genes[id_column].astype(str)))


def incidence(bnd, genes, d):
    """Sparse boundaries x genes: the widened boundary [max(start - d, 0), end + d) overlaps the gene by >= 1 base."""
    rows, cols = [], []
    for chrom, gb in genes.groupby('chrom', sort=False):
        b = bnd.loc[bnd.chrom.eq(chrom)]
        if b.empty:
            continue
        order = np.argsort(gb.start.to_numpy(), kind='stable')
        gs, ge = gb.start.to_numpy()[order], gb.end.to_numpy()[order]
        gi = gb.index.to_numpy()[order]
        max_len = int((ge - gs).max())
        bs = np.maximum(b.start.to_numpy() - d, 0)
        be = b.end.to_numpy() + d
        for r, s, e in zip(b.index.to_numpy(), bs, be):
            lo = np.searchsorted(gs, s - max_len, side='left')
            hi = np.searchsorted(gs, e, side='left')
            hit = np.flatnonzero(ge[lo:hi] > s) + lo
            rows.extend([r] * len(hit))
            cols.extend(gi[hit].tolist())
    m = sparse.csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(len(bnd), len(genes)))
    return m


def near_count(m, rows):
    sub = m[rows]
    return int(np.unique(sub.indices).size)


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    ins = job['inputs']
    test = read_intervals(ins['boundaries'], 'boundaries')
    back = read_intervals(ins['background_boundaries'], 'background_boundaries')
    genes = read_genes(ins['genes']).reset_index(drop=True)
    genes['chrom'] = genes.chrom.astype(str)
    tg, tg_kind, tg_unknown = test_gene_table(ins['test_genes'], genes, p['id_column'])
    allg = genes[['chrom', 'start', 'end']].reset_index(drop=True)
    tg = tg.reset_index(drop=True)
    k = len(test)
    if k > len(back):
        raise ValueError(f'{k} test boundaries but {len(back)} background boundaries: the script draws as many '
                         'background boundaries as there are test boundaries, without replacement')
    dmax, step, n = int(p['max_distance']), int(p['step']), int(p['n_permutations'])
    if step <= 0 or dmax < 0 or n < 1:
        raise ValueError('step > 0, max_distance >= 0 and n_permutations >= 1')
    rs = np.random.RandomState(int(p['seed']))
    rows, draws = [], {}
    tset = set(map(tuple, tg.to_numpy().tolist()))
    in_back = len(tset & set(map(tuple, allg.to_numpy().tolist())))
    for d in range(0, dmax + 1, step):
        all_test, deg_test = incidence(test, allg, d), incidence(test, tg, d)
        everyone = np.arange(len(test))
        n_all, n_deg = near_count(all_test, everyone), near_count(deg_test, everyone)
        ratio = n_deg / n_all if n_all != 0 else 0
        all_back, deg_back = incidence(back, allg, d), incidence(back, tg, d)
        null = np.empty(n)
        for j in range(n):
            pick = rs.choice(len(back), size=k, replace=False)
            a, g = near_count(all_back, pick), near_count(deg_back, pick)
            null[j] = g / a if a != 0 else 0
        draws[d] = null
        row = {'distance': d, 'n_genes_near': n_all, 'n_test_genes_near': n_deg, 'ratio': ratio}
        row.update({name: float(np.quantile(null, q)) for name, q in QUANTILES})
        row.update({'null_mean': float(null.mean()), 'p_greater': (1 + int((null >= ratio).sum())) / (1 + n),
                    'p_less': (1 + int((null <= ratio).sum())) / (1 + n)})
        rows.append(row)
    prof = pd.DataFrame(rows)
    prof.to_csv(out / 'profile.tsv', sep='\t', index=False, float_format='%.17g')
    prof.to_csv(out / 'summary.tsv', sep='\t', index=False, float_format='%.17g')
    pd.DataFrame(draws).rename(columns=lambda d: f'ratio_{d}').rename_axis('draw').reset_index().to_csv(
        out / 'draws.tsv', sep='\t', index=False, float_format='%.17g')
    notes = [f'{k} test boundaries against draws of {k} from {len(back)} background boundaries, {n} draws per distance '
             f'(seed {int(p["seed"])}); p_greater / p_less count draws of boundaries, not biological replicates, and '
             'the distances share genes (no correction over distances).',
             f'{len(tg)} test genes ({tg_kind}), {len(allg)} genes; ratio = test genes near / genes near, as '
             'DEG_boundary_analysis counts them (each set intersected on its own).']
    if tg_unknown:
        notes.append(f'{tg_unknown} test gene ids are not in genes and are left out')
    if len(tset) and in_back < len(tset):
        notes.append(f'{len(tset) - in_back} test genes are not among genes (by coordinates): the ratio can exceed '
                     'the share among genes near')
    facts = {'n_test_boundaries': k, 'n_background_boundaries': int(len(back)), 'n_genes': int(len(allg)),
             'n_test_genes': int(len(tg)), 'test_genes_from': tg_kind, 'max_distance': dmax, 'step': step,
             'n_permutations': n, 'seed': int(p['seed']), 'seconds': timer.seconds(),
             'tool': 'custardpy 0.9.2 DEG_boundary_analysis (set_border, calculate_ratio, back_function), ported with '
                     'sparse overlaps and a seeded numpy RandomState'}
    write_result(job, tables={'profile': out / 'profile.tsv', 'draws': out / 'draws.tsv', 'summary': out / 'summary.tsv'},
                 facts=facts, notes=notes)


if __name__ == '__main__':
    main()
