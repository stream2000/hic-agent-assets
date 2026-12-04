"""Use the leading eigenvector by default even when another tracks GC better; keep the signed eigenvalues (as cooltools
eigs_cis returns them) and leave a vector whose eigenvalue is not positive out of every axis choice: on the toy map E2
has a negative eigenvalue, so axis=gc never takes it however well it follows GC, and takes E3 (positive) when GC
follows E3; a region with no positive eigenvalue has no axis. Each vector's two-block fit (axes.tsv step_r2, a fact):
on a map whose chr1 carries an arm-wide step stronger than its A/B pattern, E1 of chr1 fits two blocks with the
breakpoint at the planted one, and chr2 (the pattern only) does not. The stored values (weight NONE) decompose as
eigs_cis does on a weight of ones. matrix=pearson: every eigenvalue at or above 0, and E1 is the leading eigenvector
of the Pearson r between the rows of the clipped O/E; the facts name the matrix."""
import sys
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
from _fixture import BIN, N, compartment, gc_table, job, parameters, result_table, toy

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'recipes'))
from _compartment import _phase_region  # noqa: E402

root = Path(sys.argv[1])
clr = toy(root / 'map.cool')
gc = root / 'gc.parquet'
base = compartment(root / 'unphased', clr, view='chrom')
track = result_table(base, 'e1')
lams = base['facts']['regions'][0]['eigvals']
# the standard tool's eigenvalues, signed
view = pd.DataFrame({'chrom': ['chr1'], 'start': [0], 'end': [N * BIN], 'name': ['chr1']})
np.random.seed(42)
ref, _ = cooltools.eigs_cis(clr, view_df=view, n_eigs=3, clr_weight_name='weight', ignore_diags=2,
                            clip_percentile=99.9, sort_metric=None)
np.testing.assert_allclose([lams[f'E{k}'] for k in (1, 2, 3)], ref[['eigval1', 'eigval2', 'eigval3']].iloc[0])
assert lams['E1'] > 0 and lams['E2'] < 0 < lams['E3'], lams
assert base['facts']['regions'][0]['candidates'] == ['E1', 'E3']
assert base['facts']['matrix'].startswith('O/E - 1'), base['facts']
# weight NONE: the stored values, as eigs_cis decomposes a map whose weights are all one
ones = toy(root / 'ones.cool')
stored = compartment(root / 'stored', ones, view='chrom', weight='NONE', ignore_diags=2)
np.random.seed(42)
ref1, _ = cooltools.eigs_cis(ones, view_df=view, n_eigs=3, clr_weight_name='weight', ignore_diags=2,
                             clip_percentile=99.9, sort_metric=None)
np.testing.assert_allclose([stored['facts']['regions'][0]['eigvals'][f'E{k}'] for k in (1, 2, 3)],
                           ref1[['eigval1', 'eigval2', 'eigval3']].iloc[0])
# matrix=pearson: the Pearson r of the clipped O/E rows, whose eigenvalues are all at or above 0
from cooltools.lib import numutils  # noqa: E402
pear = compartment(root / 'pearson', clr, view='chrom', matrix='pearson')
assert min(pear['facts']['regions'][0]['eigvals'].values()) >= 0 and 'Pearson' in pear['facts']['matrix'], pear['facts']
A = clr.matrix(balance='weight').fetch('chr1').astype(float)
A[~np.isfinite(A)] = 0
mask = A.sum(axis=0) > 0
for d in (-1, 0, 1):
    numutils.set_diag(A, 1.0, d)
oe = numutils.observed_over_expected(A, mask)[0]
oe = np.clip(oe, 0, np.percentile(oe[np.ix_(mask, mask)], 99.9))
w, v = np.linalg.eigh(np.nan_to_num(np.corrcoef(oe[np.ix_(mask, mask)])))
e1 = result_table(pear, 'e1').E1_raw.to_numpy()[mask]
assert abs(np.corrcoef(e1, v[:, -1])[0, 1]) > 0.9999, np.corrcoef(e1, v[:, -1])

for vec, expect in (('E3', 'E3'), ('E2', None)):
    reference = gc_table(gc, clr)
    reference['GC'] = track[f'{vec}_raw'].rank(pct=True)
    reference.to_parquet(gc, index=False)
    default = compartment(root / f'default_{vec}', clr, {'gc': gc}, view='chrom')
    alternative = compartment(root / f'alternative_{vec}', clr, {'gc': gc}, view='chrom', axis='gc')
    assert default['facts']['regions'][0]['chosen'] == 'E1'
    np.testing.assert_allclose(result_table(default, 'e1').E1, result_table(default, 'e1').E1_raw)
    got = alternative['facts']['regions'][0]
    if expect:
        assert got['chosen'] == expect, got
    else:                     # GC follows E2 best, but E2 has a negative eigenvalue: never the axis, nor the best vector
        assert got['chosen'] != 'E2' and got['best_gc_vector'] != 'E2', got
        axes = result_table(alternative, 'axes').iloc[0]
        assert abs(axes.gc_rho_E2) > abs(axes.gc_rho_E1) and abs(axes.gc_rho_E2) > abs(axes.gc_rho_E3), axes
        assert axes.best_gc_vector != 'E2', axes

# no vector with a positive eigenvalue: no axis, whichever axis rule
part = pd.DataFrame({'E1': np.linspace(-1, 1, 20), 'E2': np.cos(np.arange(20.)), 'phase': np.arange(20.),
                     'GC': np.arange(20.), 'start': np.arange(20.)})
for rule in ('E1', 'gc'):
    assert _phase_region(part, ['E1', 'E2'], rule, candidates=[], autosomal=True)[1]['chosen'] is None, rule

# the two-block fit: chr1 carries an arm-wide step (contacts depleted between its two halves) stronger than its pattern
B, M, CUT = 10_000, 120, 70
rng = np.random.default_rng(3)


def blocks(n, low=4, high=12):
    out, sign = [], 1
    while len(out) < n:
        out += [sign] * int(rng.integers(low, high))
        sign = -sign
    return np.array(out[:n], float)


p1 = blocks(M)
pattern = np.concatenate([p1, blocks(M), p1])
step1 = np.r_[np.ones(CUT), -np.ones(M - CUT)]
step = np.concatenate([step1, np.zeros(M), step1])
ids, pos = np.repeat(np.arange(3), M), np.tile(np.arange(M), 3)
i, j = np.triu_indices(3 * M)
lam = np.where(ids[i] == ids[j], 400.0 / (np.abs(pos[i] - pos[j]) + 1)
               * np.exp(0.8 * step[i] * step[j] + 0.3 * pattern[i] * pattern[j]), 3.0)
counts = rng.poisson(lam)
keep = counts > 0
bins = cooler.binnify(pd.Series({c: M * B for c in ('chr1', 'chr2', 'chrX')}), B)
cooler.create_cooler(str(root / 'step.cool'), bins, pd.DataFrame({'bin1_id': i[keep], 'bin2_id': j[keep],
                                                                  'count': counts[keep].astype(np.int32)}))
stepped = cooler.Cooler(str(root / 'step.cool'))
cooler.balance_cooler(stepped, ignore_diags=2, store=True)
bins[['chrom', 'start', 'end']].assign(GC=0.45 + 0.05 * pattern).to_parquet(root / 'step_gc.parquet', index=False)
result = job(root / 'step', 'e1.py', {'map': stepped.uri},
             parameters('compartment_eigenvector', chroms='all', resolution=B, view='chrom'),
             {'gc': str(root / 'step_gc.parquet')})
axes = result_table(result, 'axes').set_index('region')
a = axes.loc['chr1']
assert a.chosen != 'E1' and a.two_block_action and a[f'eigval_{a.chosen}'] > 0, a
assert axes.loc['chrX', 'chosen'] == 'E1' and pd.isna(axes.loc['chrX', 'two_block_action'])
assert axes.loc['chr2', 'chosen'] == 'E1' and pd.isna(axes.loc['chr2', 'two_block_action'])
gc_ref = bins[['chrom', 'start', 'end']].assign(GC=0.45 + 0.05 * step)
gc_ref.to_parquet(root / 'veto_gc.parquet', index=False)
veto = compartment(root / 'veto', stepped, {'gc': str(root / 'veto_gc.parquet')}, resolution=B)
a = result_table(veto, 'axes').set_index('chrom').loc['chr1']
assert a.chosen == 'E1' and a.two_block_action, a

# The candidate list excludes negative eigenvalues. A step without any later positive vector stays and gives a reason.
part = pd.DataFrame({'E1': step1, 'E2': p1, 'E3': p1, 'GC': p1, 'phase': p1, 'start': np.arange(M) * B})
for candidates, expected in ((['E1', 'E3'], 'E3'), (['E1'], 'E1')):
    _, info, _, _, _ = _phase_region(part, ['E1', 'E2', 'E3'], 'E1', candidates, autosomal=True)
    assert info['chosen'] == expected and info['two_block_action'], info

print('ok')
