"""compartment_baseline baseline_build on two synthetic maps, against the standard tool:
- mean_balanced: E1_raw equals cooltools 0.7.0 cis_eig of the members' balanced matrices averaged pixel by pixel
  (np.nanmean of clr.matrix(balance='weight').fetch), per chromosome, up to the sign the phasing sets;
- mean_e1: E1 is the mean of the members' own compartment_eigenvector E1 where both have a value;
- merged: the members' counts summed and balanced again (pooled.cool written, the build named in the facts);
- one member: the same E1 under every build (its own map and weights);
- mean_balanced refuses members whose chosen chromosomes differ in length, naming baseline_build=merged."""
import tempfile
from pathlib import Path

import cooler
import numpy as np
from cooltools.api.eigdecomp import cis_eig

from _fixture import BIN, gc_table, job, parameters, poisson_map, result_table

root = Path(tempfile.mkdtemp(prefix='baseline-build-'))
rng = np.random.default_rng(0)
sizes = {'chr1': 60 * BIN, 'chr2': 48 * BIN}


def rate(scale):
    def f(i, j, same):
        checker = np.where((i // 6 % 2) == (j // 6 % 2), 2.0, 1.0)
        decay = np.where(same, 1.0 / (1.0 + np.abs(i - j)) ** 0.8, 0.02)
        return scale * 40 * checker * decay
    return f


members = []
for k, scale in enumerate((1.0, 2.5)):
    clr = poisson_map(root / f'm{k}.cool', sizes, rate(scale), rng)
    cooler.balance_cooler(clr, store=True, ignore_diags=2, mad_max=5, min_nnz=10)
    members.append({'label': f'm{k}', 'path': clr.uri, 'group': 'g'})
gc = root / 'gc.parquet'
gc_table(gc, cooler.Cooler(members[0]['path']))
refs = {'gc': gc}


def baseline(name, maps, **p):
    return job(root / name, 'pooled_e1.py', {'maps': maps}, parameters('compartment_baseline', resolution=BIN,
                                                                         chroms='all', **p), refs)


# mean_balanced against cis_eig of the averaged balanced matrices
mean = baseline('mean', members)
table = result_table(mean, 'reference')
assert mean['facts']['build'] == 'mean_balanced' and 'pooled_map' not in (mean.get('files') or {}), mean['facts']
clrs = [cooler.Cooler(m['path']) for m in members]
for chrom in sizes:
    A = np.nanmean(np.stack([c.matrix(balance='weight').fetch(chrom) for c in clrs]), axis=0)
    _, vecs = cis_eig(A, n_eigs=3, ignore_diags=2, clip_percentile=99.9)
    ours = table.loc[table.chrom == chrom, 'E1_raw'].to_numpy(float)
    theirs = np.asarray(vecs[0], float)
    ok = np.isfinite(ours) & np.isfinite(theirs)
    assert ok.sum() > 20 and np.allclose(np.abs(ours[ok]), np.abs(theirs[ok]), atol=1e-9), chrom

# mean_e1: the mean of the members' own E1
own = [result_table(job(root / f'e1_{m["label"]}', 'e1.py', {'map': m['path']},
                        parameters('compartment_eigenvector', resolution=BIN, chroms='all'), refs), 'e1')
       for m in members]
avg = baseline('avg', members, baseline_build='mean_e1')
t = result_table(avg, 'reference')
both = np.isfinite(own[0].E1) & np.isfinite(own[1].E1)
assert np.allclose(t.E1[both], (own[0].E1[both] + own[1].E1[both]) / 2), 'mean_e1 is not the mean of the members'
assert t.E1[~both].isna().all() and set(t.members_with_E1) <= {0, 1, 2}
assert 'member' in result_table(avg, 'axes').columns

# merged: summed counts balanced again
merged = baseline('merged', members, baseline_build='merged')
assert merged['facts']['build'] == 'merged' and Path(merged['files']['pooled_map']).is_file(), merged['facts']
r = np.corrcoef(*(result_table(x, 'reference').E1.fillna(0) for x in (mean, merged)))[0, 1]
assert r > 0.9, r

# one member: the same E1 whatever the build
ones = [result_table(baseline(f'one_{b}', members[:1], baseline_build=b), 'reference').E1.to_numpy(float)
        for b in ('mean_balanced', 'merged', 'mean_e1')]
assert all(np.array_equal(ones[0], x, equal_nan=True) for x in ones[1:])

# members whose chromosomes differ in length cannot be averaged pixel by pixel
short = poisson_map(root / 'short.cool', {'chr1': 54 * BIN, 'chr2': 48 * BIN}, rate(1.0), rng)
cooler.balance_cooler(short, store=True)
try:
    baseline('short', [members[0], {'label': 's', 'path': short.uri, 'group': 'g'}])
    raise AssertionError('members of different lengths were averaged')
except ValueError as exc:
    assert 'baseline_build=merged' in str(exc), exc
print('baseline_build: mean_balanced = cis_eig of the mean balanced matrices; mean_e1, merged, one member checked')
