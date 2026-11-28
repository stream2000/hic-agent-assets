"""The CustardPy ports give the package's own numbers on a synthetic map: multiscale_insulation against
custardpy.InsulationScore (calceach, MultiInsulationScore), drf in small row blocks with masked bins against
custardpy.DirectionalRelativeFreq on the whole matrix, compartment_quartile_classes against classifyCompartment.py,
and boundary_clustering's script majority and labels."""
import runpy
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters, result_table

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
BIN, N = 10_000, 260
rng = np.random.default_rng(7)


def synthetic(path, seed, masked=()):
    r = np.random.default_rng(seed)
    bins = cooler.binnify(pd.Series({'chr1': N * BIN, 'chr2': (N - 40) * BIN}), BIN)
    bins['weight'] = 1.0 + 0.2 * r.random(len(bins))
    bins.loc[list(masked), 'weight'] = np.nan
    pix = []
    off = 0
    for n in (N, N - 40):
        for i in range(n):
            for j in range(i, min(n, i + 150)):
                lam = 200.0 / (1 + j - i) * (1.6 if (i // 37) == (j // 37) else 1.0)
                pix.append((off + i, off + j, int(r.poisson(lam)) + 1))
        off += n
    pix = pd.DataFrame(pix, columns=['bin1_id', 'bin2_id', 'count'])
    cooler.create_cooler(str(path), bins, pix)
    return cooler.Cooler(str(path))


ref = synthetic(root / 'ref.cool', 1, masked=(50, 51, 300))
smp = synthetic(root / 'smp.cool', 2, masked=(120,))
smp2 = synthetic(root / 'smp2.cool', 3)

# multiscale_insulation vs custardpy.InsulationScore
from custardpy.InsulationScore import MultiInsulationScore
p = parameters('multiscale_insulation', resolution=BIN, chroms='all')
res = job(root / 'msi', 'custard_insulation.py', {'map': ref.uri}, p)
track, multi = result_table(res, 'track'), result_table(res, 'multiscale')
for chrom in ('chr1', 'chr2'):
    m = ref.matrix(balance=True).fetch(chrom)
    m = m * 1e7 / np.nansum(m)
    mi = MultiInsulationScore(m, 1_000_000, 100_000, BIN).MI
    t = multi.loc[multi.chrom.eq(chrom)]
    for d in mi.index:
        script, ours = mi.loc[d].to_numpy(dtype=float), t[f'score_{d}'].to_numpy()
        miss = ~np.isfinite(ours)
        assert np.all(script[miss] == 0), (chrom, d)
        np.testing.assert_allclose(ours[~miss], script[~miss], rtol=1e-12, atol=1e-14)
    assert (track.chrom.eq(chrom) & track.evaluable).sum() > 0

# drf (blocks of 16 rows, masked bins) vs custardpy.DirectionalRelativeFreq on the whole matrices
from custardpy.DirectionalRelativeFreq import DirectionalRelativeFreq, make3dmatrixRatio


class Dense:
    def __init__(self, clr, chrom, balance):
        m = clr.matrix(balance=balance).fetch(chrom)
        self.m = pd.DataFrame(m * 1e7 / np.nansum(m))

    def getlog(self, isNonZero=False):
        return self.m.apply(np.log1p)


maps = [{'label': 'R', 'path': ref.uri, 'group': 'c'}, {'label': 'S', 'path': smp.uri, 'group': 't'},
        {'label': 'S2', 'path': smp2.uri, 'group': 't'}]
for weight in ('NONE', 'weight'):
    p = parameters('drf', resolution=BIN, reference_sample='R', chroms='all', block_bins=16, weight=weight,
                   distance_min=100_000, distance_max=400_000)
    out = result_table(job(root / f'drf_{weight}', 'drf.py', {'maps': maps}, p), 'track')
    for label, clr in (('S', smp), ('S2', smp2)):
        for chrom in ('chr1', 'chr2'):
            bal = weight != 'NONE'
            rel = make3dmatrixRatio([Dense(ref, chrom, bal), Dense(clr, chrom, bal)])[0]
            want = DirectionalRelativeFreq(rel, BIN, startdistance=100_000, distance=400_000).getarraydiff()
            got = out.loc[out['sample'].eq(label) & out.chrom.eq(chrom)].drf.to_numpy()
            n_edge = 400_000 // BIN
            inner = np.arange(len(want))
            inner = (inner >= n_edge) & (inner < len(want) - n_edge)
            assert np.all(want[~inner] == 0)
            np.testing.assert_array_equal(np.isfinite(got[inner]), np.isfinite(want[inner]))
            fin = inner & np.isfinite(want)
            np.testing.assert_allclose(got[fin], want[fin], rtol=1e-12, atol=1e-14)

# compartment_quartile_classes vs classifyCompartment.py add_compartment (missing PC1 -> Strong B by default)
script = runpy.run_path('/opt/scripts_juicer/classifyCompartment.py', run_name='classify')
e1 = rng.normal(size=80)
e1[[3, 10, 40]] = np.nan
pd.DataFrame({'chrom': 'chr1', 'start': np.arange(80) * BIN, 'end': np.arange(1, 81) * BIN, 'E1': e1}).to_csv(
    root / 'e1.tsv', sep='\t', index=False)
want = script['add_compartment'](pd.DataFrame({'Eigen': e1}), str(root / 'plot'))['Compartment'].str.replace(' ', '')
for missing in ('strong_b', 'unclassified'):
    p = parameters('compartment_quartile_classes', missing=missing)
    res = job(root / f'q_{missing}', 'compartment_quartiles.py', {'track': str(root / 'e1.tsv')}, p)
    got = result_table(res, 'classes')['class']
    fin = np.isfinite(e1)
    assert (got[fin].to_numpy() == want[fin].to_numpy()).all()
    assert (got[~fin] == ('StrongB' if missing == 'strong_b' else 'unclassified')).all()
    s = result_table(res, 'summary').iloc[0]
    assert s.n_no_pc1 == 3 and s.no_pc1_class == ('StrongB' if missing == 'strong_b' else 'unclassified')

# boundary_clustering: the script's majority int(n/2), labels and the mean filter
starts = np.arange(10) * BIN


def tr(name, scores):
    path = root / f'{name}.track.tsv'
    pd.DataFrame({'chrom': 'chr1', 'start': starts, 'end': starts + BIN, 'insulation_score': scores,
                  'distance_bp': 500_000}).to_csv(path, sep='\t', index=False)
    return {'label': name, 'path': str(path), 'group': name[0]}


pd.DataFrame({'c': ['chr1'] * 3, 's': [0, 40_000, 80_000], 'e': [20_000, 60_000, 100_000]}).to_csv(
    root / 'b.bed', sep='\t', header=False, index=False)
base = np.array([0.5, 0.5, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.2, 0.2])
tracks = [tr('R', base), tr('A', base - 0.2), tr('B', base - 0.2)]
p = parameters('boundary_clustering', reference_sample='R', n_clusters=2)
res = job(root / 'bc', 'boundary_clustering.py', {'tracks': tracks, 'boundaries': str(root / 'b.bed')}, p)
b = result_table(res, 'boundaries')
assert list(b.custardpy_status) == ['Gain', 'Gain'], b   # the 0.2 boundary fails the mean filter (> 0.3)
one = job(root / 'bc1', 'boundary_clustering.py', {'tracks': [tracks[0], tr('C', base + 0.5)],
                                                  'boundaries': str(root / 'b.bed')}, p)
assert set(result_table(one, 'boundaries').custardpy_status) == {'Gain'}   # majority int(1/2) = 0
assert any('majority int(n/2) is 0' in n for n in one['notes'])
print('ok')
