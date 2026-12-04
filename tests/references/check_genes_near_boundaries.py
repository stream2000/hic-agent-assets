"""genes_near_boundaries gives DEG_boundary_analysis's own numbers on synthetic intervals: the script's functions (loaded
with runpy, numpy's global state seeded) against the recipe with the same seed, per distance the observed ratio and
the six null quantiles; test genes given as ids give the same as a BED of them. The rotation null keeps each
chromosome's test boundaries. The TSS rows of by_gene_point.tsv count TSSs directly (a - gene's TSS is end - 1; two
genes sharing a TSS count by their ids); the gene-pool p is the hypergeometric tail summed from binomial coefficients.
Test entries: an id matches in full or without a version suffix, one gene of the pool (unversioned ids on a versioned
annotation all match); a named BED row is matched by its name only, a row named '.' by its interval; entries found
nowhere or naming several genes are left out and counted, the pool columns are read on the genes matched.
boundary_sets: each set's rows are those of a call on it alone; by_set holds every set's columns (a set without a
rotation null first keeps the others' rotation columns), each p Holm-adjusted across the sets at each gene point and
distance."""
import runpy
import shutil
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from pybedtools import BedTool
from _fixture import job, parameters, result_table
from _genes import match_ids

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
         'degs': bed(root / 'degs.bed', degs),
         'versioned': bed(root / 'genes_versioned.bed', genes.assign(id=genes.id + '.7'))}
(root / 'ids.txt').write_text('\n'.join(degs.id) + '\n')
# entries left out: an id given twice and one found nowhere; intervals with no names, one matching g202 and g203, one
# matching no gene; a BED with names where a row named '.' is matched by its interval and a wrong name on g1's interval
# is not
(root / 'ids_left.txt').write_text('\n'.join([*degs.id, degs.id.iloc[0], 'nowhere']) + '\n')
paths['intervals'] = bed(root / 'intervals.bed', pd.concat([
    degs[['c', 's', 'e']], genes.loc[genes.id.eq('g202'), ['c', 's', 'e']],
    pd.DataFrame({'c': ['chr1'], 's': [1], 'e': [2]})]))
paths['mixed'] = bed(root / 'mixed.bed', pd.concat([
    degs.assign(id=['.'] + list(degs.id[1:])), genes[genes.id.eq('g1')].assign(id='nosuch')]))

# match_ids: the full id first, else without the version suffix, one gene either way
assert match_ids(['A', 'B', 'C', 'D.1', 'E'], ['A.1', 'B.1', 'B.2', 'C', 'D.1', 'D.2', 'X']) == [[0], [1, 2], [3], [4], []]

mod = runpy.run_path(shutil.which('DEG_boundary_analysis'), run_name='deg_boundary')
np.random.seed(5)
sel, rnd, pos = mod['permutation_test_ratio'](pd.read_csv(paths['test'], sep='\t', header=None),
                                              pd.read_csv(paths['back'], sep='\t', header=None),
                                              BedTool(paths['degs']), BedTool(paths['genes']), 40, 60_000, 20_000)
want = pd.DataFrame({'distance': pos, 'ratio': sel, 'null_q25': rnd[0], 'null_q75': rnd[1], 'null_q05': rnd[2],
                     'null_q95': rnd[3], 'null_q025': rnd[4], 'null_q975': rnd[5]})
p = parameters('genes_near_boundaries', seed=5, n_permutations=40, max_distance=60_000, step=20_000)
common = {'background_boundaries': paths['back'], 'genes': paths['genes']}


def call(name, test_genes, genes=paths['genes'], **inputs):
    inputs = inputs or {'boundaries': paths['test']}
    return job(root / name, 'genes_near_boundaries.py', {**inputs, 'background_boundaries': paths['back'],
                                                         'genes': genes, 'test_genes': test_genes}, p)


def near(points, d, boundaries=test):
    """Which of `points` (start, end on chr2 or chr1) overlap a test boundary widened by d."""
    hit = np.zeros(len(points), dtype=bool)
    for r in boundaries.itertuples():
        hit |= points.c.eq(r.c).to_numpy() & (points.e.to_numpy() > max(r.s - d, 0)) & (points.s.to_numpy() < r.e + d)
    return hit


tss = genes.assign(s=np.where(genes.st == '+', genes.s, genes.e - 1))
tss['e'] = tss.s + 1
is_test = genes.id.isin(degs.id).to_numpy()
n_degs = len(degs)
runs = {}
for name, tg in (('bed', paths['degs']), ('ids', str(root / 'ids.txt'))):
    res = runs[name] = call(name, tg)
    got = result_table(res, 'profile')
    assert list(got.distance) == list(want.distance)
    for c in want.columns[1:]:
        np.testing.assert_allclose(got[c].to_numpy(), want[c].to_numpy(), rtol=0, atol=1e-12, err_msg=f'{name} {c}')
    assert got.ratio.gt(0).any() and got.p_greater.between(0, 1).all()
    entries = res['facts']['test_entries']
    assert (entries['genes'], entries['missing'], entries['ambiguous'], entries['repeated']) == (n_degs, 0, 0, 0), entries
    assert entries['by_id'] == n_degs and entries['by_coordinates'] == 0, entries
    # the sentence starts with what was given and matched
    head = res['facts']['on_these_data'][0].split(';')[0]
    assert head.startswith(f'{n_degs} test entries') and f'{n_degs} genes' in head, head
    # rotation null: here every background boundary on chr2 is a test boundary and none on chr1, so turning the labels
    # along each arm (no arms table: whole chromosomes) gives back the test set every time: its null is the observed share
    assert np.allclose(got.rotation_null_mean, got.ratio) and np.allclose(got.rotation_null_q975, got.ratio), got
    assert np.allclose(got.rotation_p_greater, 1.0)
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
full = result_table(runs['ids'], 'by_gene_point')
pd.testing.assert_frame_equal(result_table(runs['bed'], 'by_gene_point'), full)

# entries left out, named by interval, or ids without the annotation's version suffix: the same test genes, so the same
# rows, gene-pool columns included; what was left out is counted
for name, tg, genes_path, counts in (
        ('ids-left', str(root / 'ids_left.txt'), paths['genes'], dict(by_id=n_degs + 2, missing=1, repeated=1, ambiguous=0)),
        ('intervals', paths['intervals'], paths['genes'], dict(by_coordinates=n_degs + 2, missing=1, repeated=0, ambiguous=1)),
        ('mixed', paths['mixed'], paths['genes'], dict(by_id=n_degs, by_coordinates=1, missing=1, repeated=0, ambiguous=0)),
        ('versioned', str(root / 'ids.txt'), paths['versioned'], dict(by_id=n_degs, missing=0, repeated=0, ambiguous=0))):
    res = call(name, tg, genes_path)
    pd.testing.assert_frame_equal(result_table(res, 'by_gene_point'), full)
    entries = res['facts']['test_entries']
    assert entries['genes'] == n_degs and {k: entries[k] for k in counts} == counts, (name, entries)

# boundary_sets: every set read as a call on it alone; the first set's tables are profile and by_gene_point; by_set
# holds every set's columns: the test boundaries moved by one base are no background boundaries, so that set, read
# first, has no rotation null, and the others keep theirs
other = back.iloc[1::4].reset_index(drop=True)
paths['other'] = bed(root / 'other.bed', other)
paths['moved'] = bed(root / 'moved.bed', test.assign(s=test.s + 1))
alone = {name: call(f'alone-{name}', paths['degs'], boundaries=paths[name]) for name in ('moved', 'test', 'other')}
both = call('sets', paths['degs'], boundary_sets={name: paths[name] for name in ('moved', 'test', 'other')})
for table in ('profile', 'by_gene_point'):
    pd.testing.assert_frame_equal(result_table(both, table), result_table(alone['moved'], table))
assert 'rotation_p_greater' not in result_table(both, 'profile')
by = result_table(both, 'by_set')
for name, res in alone.items():
    each = result_table(res, 'by_gene_point')
    mine = by[by.boundary_set == name].reset_index(drop=True)
    pd.testing.assert_frame_equal(mine[list(each.columns)], each, check_dtype=False)
assert by.loc[by.boundary_set.eq('moved'), 'rotation_p_greater'].isna().all()
assert by.loc[by.boundary_set.ne('moved'), ['rotation_p_greater', 'rotation_p_greater_holm']].notna().all().all()


def holm(ps):
    """Holm's adjusted p of the finite values, in their order (NaN stays NaN)."""
    ps = np.asarray(ps, float)
    out, ok = np.full(len(ps), np.nan), np.flatnonzero(np.isfinite(ps))
    running = 0.0
    for i, j in enumerate(ok[np.argsort(ps[ok], kind='stable')]):
        running = max(running, min(1.0, (len(ok) - i) * ps[j]))
        out[j] = running
    return out


for k, g in by.groupby(['gene_point', 'distance']):
    for col in ('p_greater', 'pool_p_greater', 'rotation_p_greater'):
        assert np.allclose(g[f'{col}_holm'], holm(g[col]), equal_nan=True), (k, col, g[[col, f'{col}_holm']])
assert set(both['facts']['boundary_sets']) == {'moved', 'test', 'other'}
print('ok')
