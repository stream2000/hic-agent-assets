"""genes_near_boundaries gives DEG_boundary_analysis's own numbers on synthetic intervals: the script's functions (loaded
with runpy, numpy's global state seeded) against the recipe with the same seed, per distance the observed ratio and
the six null quantiles; test genes given as ids give the same as a BED of them."""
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
print('ok')
