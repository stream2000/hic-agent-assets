"""compartment_eigenvector axes.tsv: the signed eigenvalue of each vector, its rank by signed value, the ratio of the
second to the first, and each vector's two-block fit (the share of its variance two means split at one breakpoint
explain, and where): on a synthetic map whose chr1 carries an arm-wide step (contacts depleted between its two halves,
as PC1 of whole chromosomes in Lieberman-Aiden et al. 2009) stronger than its A/B pattern, E1 of chr1 is that step (two
blocks, the breakpoint at the planted one) and another positive vector the pattern; chr2 carries the pattern only, and its E1 is no step.
The fit equals a brute-force search over every breakpoint. With no cutoff (two_block_r2 null, the default) the fit of
each axis is a fact and no region counts; with a cutoff the step region counts in the problem 'axis is not a
checkerboard', and the axis stays E1 (no switch)."""
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

import yaml

from _fixture import SET, job, parameters, result_table
from hicrun.result import declared_problems

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recipes'))
from _compartment import two_block  # noqa: E402

root = Path(sys.argv[1])
BIN, N, CUT = 10_000, 120, 70
rng = np.random.default_rng(3)


def blocks(n, low=4, high=12):
    out, sign = [], 1
    while len(out) < n:
        out += [sign] * int(rng.integers(low, high))
        sign = -sign
    return np.array(out[:n], float)


chroms = ['chr1', 'chr2']
pattern = np.concatenate([blocks(N), blocks(N)])
step = np.concatenate([np.r_[np.ones(CUT), -np.ones(N - CUT)], np.zeros(N)])
ids, pos = np.repeat([0, 1], N), np.tile(np.arange(N), 2)
i, j = np.triu_indices(2 * N)
cis = ids[i] == ids[j]
lam = np.where(cis, 400.0 / (np.abs(pos[i] - pos[j]) + 1) * np.exp(0.8 * step[i] * step[j] + 0.3 * pattern[i] * pattern[j]),
               3.0)
counts = rng.poisson(lam)
keep = counts > 0
bins = cooler.binnify(pd.Series({c: N * BIN for c in chroms}), BIN)
cooler.create_cooler(str(root / 'map.cool'), bins, pd.DataFrame({'bin1_id': i[keep], 'bin2_id': j[keep],
                                                                 'count': counts[keep].astype(np.int32)}))
clr = cooler.Cooler(str(root / 'map.cool'))
cooler.balance_cooler(clr, ignore_diags=2, store=True)
gc = bins[['chrom', 'start', 'end']].assign(GC=0.45 + 0.05 * pattern)
gc.to_parquet(root / 'gc.parquet', index=False)

p = parameters('compartment_eigenvector', chroms='all', resolution=BIN, view='chrom')
result = job(root / 'e1', 'e1.py', {'map': clr.uri}, p, {'gc': str(root / 'gc.parquet')})
axes = result_table(result, 'axes').set_index('region')
e1 = result_table(result, 'e1')

assert (e1.region == e1.chrom).all()                                         # view=chrom: each bin's region
a = axes.loc['chr1']
assert a.step_r2_E1 > 0.7 and a.step_break_E1 == CUT * BIN, a                 # E1 of chr1: the planted step
assert a[f'step_r2_{a.best_gc_vector}'] < 0.3 and a.best_gc_vector != 'E1', a  # the pattern (follows GC): no step
assert axes.loc['chr2', 'step_r2_E1'] < 0.3, axes.loc['chr2']                  # chr2's E1 is the pattern, no step
for c in chroms:
    lams = {k: axes.loc[c, f'eigval_E{k}'] for k in (1, 2, 3)}
    assert lams[1] > 0 and abs(lams[1]) >= abs(lams[2]) >= abs(lams[3]), lams
    order = sorted(lams, key=lambda k: -lams[k])
    assert [axes.loc[c, f'eigval_rank_E{k}'] for k in (1, 2, 3)] == [order.index(k) + 1 for k in (1, 2, 3)]
    assert np.isclose(axes.loc[c, 'eigval_ratio_2_1'], lams[2] / lams[1])
    # the facts carry the same eigenvalues
    region = next(r for r in result['facts']['regions'] if r['region'] == c)
    assert np.allclose([region['eigvals'][f'E{k}'] for k in (1, 2, 3)], [lams[k] for k in (1, 2, 3)])

# the fit against a brute-force search over every breakpoint in the middle 80 %
for c in chroms:
    for k in (1, 2, 3):
        part = e1[e1.chrom == c].sort_values('start')
        v = part[f'E{k}_raw'].to_numpy(float)
        ok = np.isfinite(v)
        x, starts = v[ok], part.start.to_numpy()[ok]
        n, best = len(x), (-1.0, None)
        for b in range(int(n * 0.1), int(n * 0.9)):
            fit = ((x[:b] - x[:b].mean()) ** 2).sum() + ((x[b:] - x[b:].mean()) ** 2).sum()
            r2 = 1 - fit / ((x - x.mean()) ** 2).sum()
            if r2 > best[0] + 1e-12:
                best = (r2, int(starts[b]))
        assert np.isclose(axes.loc[c, f'step_r2_E{k}'], best[0]) and axes.loc[c, f'step_break_E{k}'] == best[1], (c, k)
assert two_block(np.arange(10.), np.arange(10)) == (None, None)               # too few bins

record = yaml.safe_load((SET / 'measures' / 'compartment_eigenvector.yaml').read_text())
problems = lambda r: [f for f in declared_problems(record, result_table(r, 'summary').assign(sample='m').to_dict('records'))
                      if f['object'] == 'regions whose axis is not a checkerboard']
summary = result_table(result, 'summary').iloc[0]
assert summary.regions_not_checkerboard == 0 and np.isnan(summary.regions_two_block), summary
assert np.isclose(summary.axis_step_r2_max, a.axis_step_r2) and summary.axis_step_r2_region.startswith('chr1 (break'), summary
assert problems(result) == [] and 'largest' in result['facts']['axis_two_block_fit']
cut = job(root / 'cut', 'e1.py', {'map': clr.uri}, dict(p, two_block_r2=0.6), {'gc': str(root / 'gc.parquet')})
cs = result_table(cut, 'summary').iloc[0]
assert cs.regions_two_block == 1 and cs.regions_not_checkerboard == 1, cs
found = problems(cut)
assert len(found) == 1 and found[0]['n'] == 1 and 'two blocks' in found[0]['means'], found
assert [r['chosen'] for r in cut['facts']['regions']] == ['E1', 'E1']                   # not switched
assert cut['facts']['regions_two_block'][0].startswith('chr1 (fit') and any('two blocks' in n for n in cut['notes'])
print('ok')
