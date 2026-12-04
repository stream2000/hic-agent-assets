"""genes_near_boundaries gives DEG_boundary_analysis's own numbers on synthetic intervals: the script's functions (loaded
with runpy, numpy's global state seeded) against the recipe with the same seed, per distance the observed ratio and
the six null quantiles; test genes given as ids give the same as a BED of them. The rotation null keeps each
chromosome's test boundaries. The TSS rows of by_gene_point.tsv count TSSs directly (a - gene's TSS is end - 1; two
genes sharing a TSS count by their ids); the gene-pool p is the hypergeometric tail summed from binomial coefficients.
Test entries are settled by id or by interval: entries found nowhere, given twice or matching several genes are
counted and left out, and the pool columns are left empty with the reason. boundary_sets: each set's rows are those of
a call on it alone, and each p is Holm-adjusted across the sets at each gene point and distance."""
import runpy
import shutil
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from pybedtools import BedTool
from _fixture import job, parameters, result_table

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(3)


def bed(path, frame):
    frame.to_csv(path, sep='\t', header=False, index=False)
    return str(path)


starts = np.sort(rng.choice(np.arange(0, 5_000_000, 25_000), 30, replace=False))
back = pd.DataFrame({'c': np.where(np.arange(30) % 3 == 0, 'chr2', 'chr1'), 's': starts, 'e': starts + 50_000})
test = back.iloc[::3].reset_index(drop=True)
gs = np.sort(rng.integers(0, 5_000_000, 200))
genes = pd.DataFrame({'c': np.where(np.arange(200) % 4 == 0, 'chr2', 'chr1'), 's': gs,
                      'e': gs + rng.integers(1_000, 80_000, 200), 'id': [f'g{i}' for i in range(200)], 'x': 0,
                      'st': np.where(np.arange(200) % 2 == 0, '+', '-')})
# inside a test boundary: g200 and g201 share a TSS (two ids), g202 and g203 share their interval, g204 is a - gene
# whose TSS (end - 1) lies inside while its start lies outside
s0 = int(test.s[1])
genes = pd.concat([genes, pd.DataFrame({'c': 'chr2', 's': [s0 + 10_000, s0 + 10_000, s0 + 20_000, s0 + 20_000, s0 - 30_000],
                                        'e': [s0 + 15_000, s0 + 40_000, s0 + 30_000, s0 + 30_000, s0 + 5_000],
                                        'id': [f'g{i}' for i in range(200, 205)], 'x': 0,
                                        'st': ['+', '+', '+', '+', '-']})], ignore_index=True)
degs = pd.concat([genes.iloc[:200:6], genes[genes.id.isin(['g200', 'g204'])]])
paths = {'test': bed(root / 'test.bed', test), 'back': bed(root / 'back.bed', back), 'genes': bed(root / 'genes.bed', genes),
         'degs': bed(root / 'degs.bed', degs)}
(root / 'ids.txt').write_text('\n'.join(degs.id) + '\n')
# entries left out: an id given twice and one found nowhere; intervals with no names, one matching g202 and g203, one
# matching no gene
(root / 'ids_left.txt').write_text('\n'.join([*degs.id, degs.id.iloc[0], 'nowhere']) + '\n')
paths['intervals'] = bed(root / 'intervals.bed', pd.concat([
    degs[['c', 's', 'e']], genes.loc[genes.id.eq('g202'), ['c', 's', 'e']],
    pd.DataFrame({'c': ['chr1'], 's': [1], 'e': [2]})]))

mod = runpy.run_path(shutil.which('DEG_boundary_analysis'), run_name='deg_boundary')
np.random.seed(5)
sel, rnd, pos = mod['permutation_test_ratio'](pd.read_csv(paths['test'], sep='\t', header=None),
                                              pd.read_csv(paths['back'], sep='\t', header=None),
                                              BedTool(paths['degs']), BedTool(paths['genes']), 40, 60_000, 20_000)
want = pd.DataFrame({'distance': pos, 'ratio': sel, 'null_q25': rnd[0], 'null_q75': rnd[1], 'null_q05': rnd[2],
                     'null_q95': rnd[3], 'null_q025': rnd[4], 'null_q975': rnd[5]})
p = parameters('genes_near_boundaries', seed=5, n_permutations=40, max_distance=60_000, step=20_000)
common = {'background_boundaries': paths['back'], 'genes': paths['genes']}


def near(points, d, boundaries=test):
    """Which of `points` (start, end on chr2 or chr1) overlap a test boundary widened by d."""
    hit = np.zeros(len(points), dtype=bool)
    for r in boundaries.itertuples():
        hit |= points.c.eq(r.c).to_numpy() & (points.e.to_numpy() > max(r.s - d, 0)) & (points.s.to_numpy() < r.e + d)
    return hit


tss = genes.assign(s=np.where(genes.st == '+', genes.s, genes.e - 1))
tss['e'] = tss.s + 1
is_test = genes.id.isin(degs.id).to_numpy()
runs = {}
for name, tg in (('bed', paths['degs']), ('ids', str(root / 'ids.txt'))):
    res = runs[name] = job(root / name, 'genes_near_boundaries.py', {'boundaries': paths['test'], **common,
                                                                    'test_genes': tg}, p)
    got = result_table(res, 'profile')
    assert list(got.distance) == list(want.distance)
    for c in want.columns[1:]:
        np.testing.assert_allclose(got[c].to_numpy(), want[c].to_numpy(), rtol=0, atol=1e-12, err_msg=f'{name} {c}')
    assert got.ratio.gt(0).any() and got.p_greater.between(0, 1).all()
    assert res['facts']['test_entries'] == {'given': len(degs), 'missing': 0, 'repeated': 0, 'ambiguous': 0}
    # On these data: one sentence per gene point, the distances above the band counted from the table, the test set
    # named; the last line names the sets read together
    said = res['facts']['on_these_data']
    n_above = int((got.ratio > got.null_q975).sum())
    assert len(said) == 3 and 'read as their bodies' in said[0] and 'read as their TSSs' in said[1], said
    assert f'above the 95 % band of random background boundaries at {n_above} of {len(got)} distances' in said[0], said
    assert Path(paths['test']).name in said[0] and 'give the sets read together' in said[2], said
    # rotation null: here every background boundary on chr2 is a test boundary and none on chr1, so turning the labels
    # along each arm (no arms table: whole chromosomes) gives back the test set every time: its null is the observed share
    assert np.allclose(got.rotation_null_mean, got.ratio) and np.allclose(got.rotation_null_q975, got.ratio), got
    assert np.allclose(got.rotation_p_greater, 1.0) and 'against the test labels turned' in said[0], said
    # by_gene_point: the body rows are the profile; the TSS rows count TSSs inside the widened boundaries directly
    by = result_table(res, 'by_gene_point')
    pd.testing.assert_frame_equal(by[by.gene_point.eq('body')].drop(columns='gene_point').reset_index(drop=True), got,
                                  check_dtype=False)
    t = by[by.gene_point.eq('tss')].reset_index(drop=True)
    for d, n_all, n_deg in zip(t.distance, t.n_genes_near, t.n_test_genes_near):
        hit = near(tss, d)
        assert (n_all, n_deg) == (hit.sum(), (hit & is_test).sum()), (d, n_all, n_deg, hit.sum(), (hit & is_test).sum())
    # g201 shares g200's TSS but is no test gene; g204's TSS is inside a boundary its start is not
    assert near(tss[tss.id.eq('g201')], 0).all() and near(tss[tss.id.eq('g204')], 0).all()
    # the gene-pool p: the hypergeometric tail of n_test_genes_near among n_genes_near, summed from coefficients
    N, K = len(genes), int(is_test.sum())
    for r in by.itertuples():
        upper = sum(comb(K, x) * comb(N - K, r.n_genes_near - x) for x in range(r.n_test_genes_near, r.n_genes_near + 1))
        lower = sum(comb(K, x) * comb(N - K, r.n_genes_near - x) for x in range(0, r.n_test_genes_near + 1))
        total = comb(N, r.n_genes_near)
        assert np.isclose(r.pool_share, K / N) and np.isclose(r.pool_p_greater, upper / total, rtol=1e-9) \
            and np.isclose(r.pool_p_less, lower / total, rtol=1e-9), (r, upper / total, lower / total)
pd.testing.assert_frame_equal(result_table(runs['bed'], 'by_gene_point'), result_table(runs['ids'], 'by_gene_point'))

# entries left out: the same test genes, the pool columns empty with the reason, the entries counted
for name, tg, left in (('ids_left', str(root / 'ids_left.txt'), {'missing': 1, 'repeated': 1, 'ambiguous': 0}),
                       ('intervals', paths['intervals'], {'missing': 1, 'repeated': 0, 'ambiguous': 1})):
    res = job(root / name, 'genes_near_boundaries.py', {'boundaries': paths['test'], **common, 'test_genes': tg}, p)
    by, full = result_table(res, 'by_gene_point'), result_table(runs['ids'], 'by_gene_point')
    pd.testing.assert_series_equal(by.ratio, full.ratio)
    assert by.pool_p_greater.isna().all() and by.pool_share.isna().all(), by
    assert by.pool_why_empty.str.contains('does not settle the denominator').all(), by.pool_why_empty
    entries = res['facts']['test_entries']
    assert {k: entries[k] for k in left} == left, (name, entries)
    assert 'no gene-pool reading' in res['facts']['on_these_data'][0], res['facts']['on_these_data']

# boundary_sets: every set read as a call on it alone, the first set's tables are profile, by_set adjusts across sets
other = back.iloc[1::4].reset_index(drop=True)
paths['other'] = bed(root / 'other.bed', other)
common['test_genes'] = paths['degs']
alone = {name: job(root / f'alone-{name}', 'genes_near_boundaries.py', {'boundaries': paths[name], **common}, p)
         for name in ('test', 'other')}
both = job(root / 'sets', 'genes_near_boundaries.py', {'boundary_sets': {'test': paths['test'], 'other': paths['other']},
                                                     **common}, p)
for table in ('profile', 'by_gene_point'):
    pd.testing.assert_frame_equal(result_table(both, table), result_table(alone['test'], table))
by = result_table(both, 'by_set')
for name, res in alone.items():
    each = result_table(res, 'by_gene_point')
    mine = by[by.boundary_set == name].reset_index(drop=True)
    pd.testing.assert_frame_equal(mine[list(each.columns)], each, check_dtype=False)
for k, g in by.groupby(['gene_point', 'distance']):
    for col in ('p_greater', 'pool_p_greater', 'rotation_p_greater'):
        a, b = sorted(g[col])                                       # Holm over two: min(2 * low), max(that, high)
        want_low, want_high = min(1.0, 2 * a), max(min(1.0, 2 * a), b)
        got = sorted(g[f'{col}_holm'])
        assert np.isclose(got[0], want_low) and np.isclose(got[1], want_high), (k, col, got, a, b)
said = both['facts']['on_these_data']
assert len(said) == 5 and 'Holm' in said[4] and 'other' in said[2] and 'read as their TSSs' in said[3], said
assert set(both['facts']['boundary_sets']) == {'test', 'other'}
print('ok')
