"""genes_near_boundaries gives DEG_boundary_analysis's own numbers on synthetic intervals: the script's functions (loaded
with runpy, numpy's global state seeded) against the recipe with the same seed, per distance the observed ratio and
the six null quantiles; test genes given as ids give the same as a BED of them. The rotation null keeps each
chromosome's test boundaries; gene_point tss counts TSSs. boundary_sets: each set's rows are those of a call on it alone,
and each p is Holm-adjusted across the sets at each distance."""
import runpy
import shutil
import sys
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
degs = genes.iloc[::6]
paths = {'test': bed(root / 'test.bed', test), 'back': bed(root / 'back.bed', back), 'genes': bed(root / 'genes.bed', genes),
         'degs': bed(root / 'degs.bed', degs)}
(root / 'ids.txt').write_text('\n'.join(degs.id) + '\n')

mod = runpy.run_path(shutil.which('DEG_boundary_analysis'), run_name='deg_boundary')
np.random.seed(5)
sel, rnd, pos = mod['permutation_test_ratio'](pd.read_csv(paths['test'], sep='\t', header=None),
                                              pd.read_csv(paths['back'], sep='\t', header=None),
                                              BedTool(paths['degs']), BedTool(paths['genes']), 40, 60_000, 20_000)
want = pd.DataFrame({'distance': pos, 'ratio': sel, 'null_q25': rnd[0], 'null_q75': rnd[1], 'null_q05': rnd[2],
                     'null_q95': rnd[3], 'null_q025': rnd[4], 'null_q975': rnd[5]})
p = parameters('genes_near_boundaries', seed=5, n_permutations=40, max_distance=60_000, step=20_000)
for name, tg in (('bed', paths['degs']), ('ids', str(root / 'ids.txt'))):
    res = job(root / name, 'genes_near_boundaries.py', {'boundaries': paths['test'], 'background_boundaries': paths['back'],
                                                        'genes': paths['genes'], 'test_genes': tg}, p)
    got = result_table(res, 'profile')
    assert list(got.distance) == list(want.distance)
    for c in want.columns[1:]:
        np.testing.assert_allclose(got[c].to_numpy(), want[c].to_numpy(), rtol=0, atol=1e-12, err_msg=f'{name} {c}')
    assert got.ratio.gt(0).any() and got.p_greater.between(0, 1).all()
    # On these data: the distances above the band, counted from the table, and the test set named
    said = res['facts']['on_these_data'][0]
    n_above = int((got.ratio > got.null_q975).sum())
    assert f'above the 95 % band of random background boundaries at {n_above} of {len(got)} distances' in said, said
    assert Path(paths['test']).name in said and 'give the sets read together' in said, said
    # rotation null: here every background boundary on chr2 is a test boundary and none on chr1, so turning the labels
    # along each arm (no arms table: whole chromosomes) gives back the test set every time: its null is the observed share
    assert np.allclose(got.rotation_null_mean, got.ratio) and np.allclose(got.rotation_null_q975, got.ratio), got
    assert np.allclose(got.rotation_p_greater, 1.0) and 'against the test labels turned' in said, said

# gene_point tss: every gene is its TSS (start on +, end - 1 on -), for ids and for a BED matched to genes alike; at
# distance 0 the genes near are the TSSs inside a test boundary
pt = {**p, 'gene_point': 'tss'}
tss = np.where(genes.st == '+', genes.s, genes.e - 1)
inside = sum(((genes.c == r.c) & (tss >= r.s) & (tss < r.e)).sum() for r in test.itertuples())
prof = {}
for name, tg in (('bed', paths['degs']), ('ids', str(root / 'ids.txt'))):
    res = job(root / f'tss-{name}', 'genes_near_boundaries.py', {'boundaries': paths['test'],
              'background_boundaries': paths['back'], 'genes': paths['genes'], 'test_genes': tg}, pt)
    prof[name] = result_table(res, 'profile')
    assert prof[name].n_genes_near.iloc[0] == inside, (prof[name].n_genes_near.iloc[0], inside)
    assert res['facts']['gene_point'] == 'tss'
    first = prof[name][prof[name].n_genes_near > 0].distance.iloc[0]   # the sentence quotes the nearest distance with genes
    assert f'at {int(first) // 1000} kb' in res['facts']['on_these_data'][0], res['facts']['on_these_data']
pd.testing.assert_frame_equal(prof['bed'], prof['ids'])

# boundary_sets: every set read as a call on it alone, the first set's tables are profile, by_set adjusts across sets
other = back.iloc[1::4].reset_index(drop=True)
paths['other'] = bed(root / 'other.bed', other)
common = {'background_boundaries': paths['back'], 'genes': paths['genes'], 'test_genes': paths['degs']}
alone = {name: result_table(job(root / f'alone-{name}', 'genes_near_boundaries.py', {'boundaries': paths[name], **common},
                                p), 'profile') for name in ('test', 'other')}
both = job(root / 'sets', 'genes_near_boundaries.py', {'boundary_sets': {'test': paths['test'], 'other': paths['other']},
                                                     **common}, p)
pd.testing.assert_frame_equal(result_table(both, 'profile'), alone['test'])
by = result_table(both, 'by_set')
for name, prof in alone.items():
    mine = by[by.boundary_set == name].reset_index(drop=True)
    pd.testing.assert_frame_equal(mine[list(prof.columns)], prof, check_dtype=False)
for d, g in by.groupby('distance'):
    for col in ('p_greater', 'rotation_p_greater'):
        a, b = sorted(g[col])                                       # Holm over two: min(2 * low), max(that, high)
        want_low, want_high = min(1.0, 2 * a), max(min(1.0, 2 * a), b)
        got = sorted(g[f'{col}_holm'])
        assert np.isclose(got[0], want_low) and np.isclose(got[1], want_high), (d, col, got, a, b)
assert len(both['facts']['on_these_data']) == 3 and 'Holm' in both['facts']['on_these_data'][2], both['facts']
assert set(both['facts']['boundary_sets']) == {'test', 'other'}
print('ok')
