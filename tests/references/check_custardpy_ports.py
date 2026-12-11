"""The CustardPy ports give the package's own numbers on a synthetic map: multiscale_insulation against
custardpy.InsulationScore (calceach, MultiInsulationScore), drf in small row blocks with masked bins against
custardpy.DirectionalRelativeFreq on the whole matrix (stored counts, balanced, and Juicer VC_SQRT from the carried
VC column; on one and on two processes), compartment_quartile_classes against classifyCompartment.py (and its
class transition table against the authors' barplot_compartmentswitching.ipynb cross-tab), and boundary_clustering's script majority and labels, and the script itself run from bedGraph tracks on several
samples."""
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
    res = job(root / f'drf_{weight}', 'drf.py', {'maps': maps}, p)
    out = result_table(res, 'track')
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
    # pairs.tsv: the two maps' tracks correlated over the bins evaluable in both (numpy and scipy directly)
    pairs = result_table(res, 'pairs')
    both = out.pivot_table(index=['chrom', 'start'], columns='sample', values='drf', aggfunc='first')[['S', 'S2']].dropna()
    assert pairs[['sample_a', 'sample_b']].values.tolist() == [['S', 'S2']] and int(pairs.n_bins.iloc[0]) == len(both)
    np.testing.assert_allclose(pairs.pearson.iloc[0], np.corrcoef(both.S, both.S2)[0, 1], rtol=1e-12)

# drf weight=juicer_vc_sqrt_mult: Juicer's VC_SQRT read from the carried VC column (juicer_vc_mult = 1/VC), against
# the script on the whole matrices normalized by a VC_SQRT vector = sqrt(VC) times another constant per chromosome (as
# Juicer stores them: VC_SQRT^2 / VC is one constant per chromosome on the RPE .hic files)
import h5py
vc_sqrt = {}
for k, clr in enumerate((ref, smp, smp2)):
    b = clr.bins()[:]
    vc = (0.5 + rng.random(len(b))) * np.where(b.chrom.eq('chr1'), 3.0, 0.4)
    vc[np.isnan(b.weight.to_numpy())] = 0.0            # Juicer's 0 where a bin has no coverage: carried as NaN
    with h5py.File(clr.filename, 'r+') as h5:
        h5['bins'].create_dataset('juicer_vc_mult', data=np.where(vc > 0, 1.0 / np.where(vc > 0, vc, 1.0), np.nan))
    vc_sqrt[clr.uri] = (b, np.sqrt(vc) * np.where(b.chrom.eq('chr1'), 7.0 + k, 0.3))


class DenseVC(Dense):
    def __init__(self, clr, chrom):
        b, s = vc_sqrt[clr.uri]
        sel = b.chrom.eq(chrom).to_numpy()
        with np.errstate(divide='ignore', invalid='ignore'):
            inv = np.where(s[sel] > 0, 1.0 / s[sel], np.nan)
        m = clr.matrix(balance=False).fetch(chrom) * np.outer(inv, inv)
        self.m = pd.DataFrame(m * 1e7 / np.nansum(m))


p = parameters('drf', resolution=BIN, reference_sample='R', chroms='all', block_bins=16, weight='juicer_vc_sqrt_mult',
               distance_min=100_000, distance_max=400_000)
res = job(root / 'drf_vc_sqrt', 'drf.py', {'maps': maps}, p)
out = result_table(res, 'track')
for label, clr in (('S', smp), ('S2', smp2)):
    for chrom in ('chr1', 'chr2'):
        rel = make3dmatrixRatio([DenseVC(ref, chrom), DenseVC(clr, chrom)])[0]
        want = DirectionalRelativeFreq(rel, BIN, startdistance=100_000, distance=400_000).getarraydiff()
        got = out.loc[out['sample'].eq(label) & out.chrom.eq(chrom)].drf.to_numpy()
        inner = np.arange(len(want))
        inner = (inner >= 40) & (inner < len(want) - 40)
        np.testing.assert_array_equal(np.isfinite(got[inner]), np.isfinite(want[inner]))
        fin = inner & np.isfinite(want)
        assert fin.sum() > 50
        np.testing.assert_allclose(got[fin], want[fin], rtol=1e-9, atol=1e-12)

# drf on two processes (each chromosome and map a task, run as the runtime runs a recipe): the same tables bit for bit
import json
import subprocess
from _fixture import RECIPES
for nproc in (1, 2):
    d = root / f'drf_nproc{nproc}'
    (d / 'tmp').mkdir(parents=True, exist_ok=True)
    (d / 'job.json').write_text(json.dumps({'inputs': {'maps': maps}, 'params': p, 'references': {}, 'tmp': str(d / 'tmp'),
                                            'out_dir': str(d / 'out'), 'result': str(d / 'result.json'), 'nproc': nproc}))
    subprocess.run([sys.executable, str(RECIPES / 'drf.py'), str(d / 'job.json')], check=True, cwd=d)
for table in ('track.tsv', 'group_bins.tsv', 'segments.tsv', 'summary.tsv', 'pairs.tsv'):
    assert (root / 'drf_nproc1' / 'out' / table).read_bytes() == (root / 'drf_nproc2' / 'out' / table).read_bytes(), table
assert (root / 'drf_nproc1' / 'out' / 'track.tsv').read_bytes() == (root / 'drf_vc_sqrt' / 'out' / 'track.tsv').read_bytes()

# drf with a map naming the chromosomes without chr (an archived map beside reprocessed ones): each map
# is read under its own names, the tables are the same bit for bit; a length that differs is said as an assembly
import shutil
bare = root / 'smp_bare.cool'
shutil.copy(smp.filename, bare)
cooler.rename_chroms(cooler.Cooler(str(bare)), {'chr1': '1', 'chr2': '2'})
renamed = [m if m['label'] != 'S' else {**m, 'path': str(bare)} for m in maps]
res_bare = job(root / 'drf_bare', 'drf.py', {'maps': renamed}, p)
for table in ('track.tsv', 'group_bins.tsv', 'segments.tsv', 'summary.tsv', 'pairs.tsv'):
    assert (root / 'drf_nproc1' / 'out' / table).read_bytes() == (root / 'drf_bare' / 'out' / table).read_bytes(), table

# drf treated groups: by default each registered condition of the other maps is its own screen (segments and counts per
# group, the count beside each map in the summary); treated_samples puts the maps given in one group
two = [m if m['label'] != 'S2' else {**m, 'group': 't2'} for m in maps]
for name, extra, want in (('drf_groups', {}, {'S': 't', 'S2': 't2'}),
                          ('drf_given', {'treated_samples': ['S', 'S2']}, {'S': 'treated', 'S2': 'treated'})):
    got = job(root / name, 'drf.py', {'maps': two}, {**p, **extra, 'threshold': 0.0})
    summ = result_table(got, 'summary').set_index('sample')
    segs = result_table(got, 'segments')
    assert summ.group.to_dict() == want, summ
    for label, group in want.items():
        assert summ.loc[label, 'n_segments'] == int((segs.group == group).sum()), (summ, segs.group.value_counts())
    assert set(result_table(got, 'group_bins').group) == set(want.values())

# compartment_quartile_classes vs classifyCompartment.py add_compartment (missing PC1 -> Strong B with missing=strong_b)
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

# compartment_quartile_classes reference= vs the authors' cross-tab (Nakato et al. 2023, Analysis/05_Eigen/
# barplot_compartmentswitching.ipynb): cells 3-5 join the control's class and the sample's class as one string per bin
# (Series.str.cat: a bin missing on either side is NaN and dropped by value_counts), count each pair and divide by the
# column sum; cells 14-16 do the same after Strong/Weak A -> A, Strong/Weak B -> B. Both tracks are classed by
# classifyCompartment.py (1.x: a bin without a value is in no class; 3.6.1: Strong B)
e1r = e1 + rng.normal(scale=0.6, size=80)
e1r[[3, 22, 41]] = np.nan
pd.DataFrame({'chrom': 'chr1', 'start': np.arange(80) * BIN, 'end': np.arange(1, 81) * BIN, 'E1': e1r}).to_csv(
    root / 'e1_reference.tsv', sep='\t', index=False)
lab = lambda x: script['add_compartment'](pd.DataFrame({'Eigen': x}), str(root / 'plot'))['Compartment']
AB = {'Strong A': 'A', 'Weak A': 'A', 'Weak B': 'B', 'Strong B': 'B'}
for missing in ('strong_b', 'unclassified'):
    p = parameters('compartment_quartile_classes', missing=missing)
    res = job(root / f'qt_{missing}', 'compartment_quartiles.py',
              {'track': str(root / 'e1.tsv'), 'reference': str(root / 'e1_reference.tsv')}, p)
    got = result_table(res, 'transitions')
    control, sample = lab(e1r).copy(), lab(e1).copy()
    if missing == 'unclassified':
        control[~np.isfinite(e1r)], sample[~np.isfinite(e1)] = np.nan, np.nan
    for level, (c, x) in (('class', (control, sample)), ('AB', (control.replace(AB), sample.replace(AB)))):
        d = c.str.cat(x).value_counts()
        per = d / d.sum() * 100
        mine = got.loc[got.level.eq(level)]
        name = lambda k: k if level == 'AB' else k.replace('Strong', 'Strong ').replace('Weak', 'Weak ')
        for row in mine.to_dict('records'):
            pair = name(row['reference_class']) + name(row['class'])
            assert row['bins'] == int(d.get(pair, 0)), (missing, level, pair, row['bins'], d.get(pair))
            np.testing.assert_allclose(100 * row['share'], per.get(pair, 0.0), rtol=1e-12)
            of = mine.loc[mine.reference_class.eq(row['reference_class']), 'bins'].sum()
            np.testing.assert_allclose(row['share_of_reference_class'], row['bins'] / of, rtol=1e-12)
        assert mine.bins.sum() == d.sum()
    s = result_table(res, 'summary').iloc[0]
    assert s.n_compared == d.sum()
    same = got.loc[got.level.eq('class') & got.reference_class.eq(got['class']), 'bins'].sum()
    np.testing.assert_allclose(s.same_class_share, same / s.n_compared, rtol=1e-12)
    ab = got.loc[got.level.eq('AB') & got.reference_class.ne(got['class'])]
    np.testing.assert_allclose(s.ab_changed_share, ab.bins.sum() / s.n_compared, rtol=1e-12)
    # the median split of each track: the two ways differ by at most the bins on one side only and the odd ones
    assert abs(int(ab.bins.iloc[0]) - int(ab.bins.iloc[1])) <= 4, ab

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
# one other sample: the script's majority int(1/2) = 0 would label every boundary Gain; the labels are left empty (an
# intentional deviation), the differences and the clusters given
ob = result_table(one, 'boundaries')
assert ob.custardpy_status.isna().all() and ob.ward_cluster.notna().all(), ob
assert np.isnan(result_table(one, 'summary').n_Gain.iloc[0])

# boundary_clustering against the script itself (custardpy_clustering_boundary), read from bedGraph tracks, on a
# reference and four other samples over two chromosomes: the boundaries the mean filter keeps, each sample's mean score,
# the labels and the Ward clusters
import subprocess
NB, SAMPLES = 400, ['R', 'A', 'B', 'C', 'D']
g = np.random.default_rng(11)
base = {c: 1.2 * g.random(NB) for c in ('chr1', 'chr2')}
shift = {s: {c: g.normal(0, 0.12, NB) + (0 if s == 'R' else g.choice([-0.3, 0, 0.3], NB)) for c in base}
         for s in SAMPLES}
script_in, ours_in = [], []
for s in SAMPLES:
    folder = root / 'script' / s / 'InsulationScore' / 'SCALE' / str(BIN)
    folder.mkdir(parents=True)
    rows = []
    for c in base:
        score = base[c] + shift[s][c]
        st = np.arange(NB) * BIN
        pd.DataFrame({'c': c, 's': st, 'e': st + BIN, 'v': score}).to_csv(
            folder / f'Insulationscore.{c}.500k.{BIN}.bedGraph', sep='\t', header=False, index=False)
        rows.append(pd.DataFrame({'chrom': c, 'start': st, 'end': st + BIN, 'insulation_score': score,
                                  'distance_bp': 500_000}))
    pd.concat(rows).to_csv(root / f'multi-{s}.track.tsv', sep='\t', index=False)
    script_in.append(f'{root / "script" / s}:{s}')
    ours_in.append({'label': s, 'path': str(root / f'multi-{s}.track.tsv'), 'group': s})
bed = pd.DataFrame([(c, k * 30 * BIN, k * 30 * BIN + 2 * BIN) for c in base for k in range(1, 13)])
bed.to_csv(root / 'multi.bed', sep='\t', header=False, index=False)
pd.DataFrame([('chr1', NB * BIN), ('chr2', NB * BIN)]).to_csv(root / 'genome.txt', sep='\t', header=False, index=False)
subprocess.run(['custardpy_clustering_boundary', *script_in, '--boundary', str(root / 'multi.bed'), '--gt',
                str(root / 'genome.txt'), '-r', str(BIN), '--ncluster', '3', '--odir', str(root / 'script-out')],
               check=True, capture_output=True, env={**__import__('os').environ, 'MPLCONFIGDIR': str(root / 'mpl')})
script = pd.read_csv(root / 'script-out' / 'Annotated_boundaries.tsv', sep='\t').set_index(['chromosome', 'start'])
mres = job(root / 'bc-multi', 'boundary_clustering.py', {'tracks': ours_in, 'boundaries': str(root / 'multi.bed')},
           parameters('boundary_clustering', reference_sample='R', n_clusters=3))
ours = result_table(mres, 'boundaries').set_index(['chrom', 'start'])
assert sorted(ours.index) == sorted(script.index) and len(ours) < len(bed), (len(ours), len(script), len(bed))
assert (ours.custardpy_status == script.status.reindex(ours.index)).all(), pd.concat([ours.custardpy_status, script.status], axis=1)
assert ours.custardpy_status.nunique() >= 3, ours.custardpy_status.value_counts()        # the labels are exercised
sc = result_table(mres, 'scores').assign(start=lambda x: x.boundary.str.split(':').str[1].str.split('-').str[0].astype(int),
                                         chrom=lambda x: x.boundary.str.split(':').str[0])
for s in SAMPLES:
    mine = sc[sc['sample'].eq(s)].set_index(['chrom', 'start']).score.reindex(ours.index)
    np.testing.assert_allclose(mine.to_numpy(), script[s].reindex(ours.index).to_numpy(), rtol=1e-12)
# the same partition into Ward clusters (cluster numbers may be named otherwise)
pairs = pd.concat([ours.ward_cluster, script.cluster_labels.reindex(ours.index)], axis=1).drop_duplicates()
assert len(pairs) == ours.ward_cluster.nunique() == pairs.cluster_labels.nunique(), pairs
print('ok')
