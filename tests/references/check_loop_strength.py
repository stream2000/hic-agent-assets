"""loop_strength against the standard tools, and the selected_on gate.

Two maps at 10 kb (two chromosomes of 2 Mb), loops 10 to 80 bins apart and one at 29.6 bins (anchor midpoints 296 kb
apart: Juicer APA -n 30 compares the separation rounded to bins). Map A has weight 1 everywhere, so its balanced
contacts are its counts and a .hic made from the same counts (juicer_tools pre -n) is the same matrix; map B has
uneven weights.

- center_oe: coolpup.py 1.1.0 (coolpuppy.pileup, expected given, ooe=False: --expected --not_ooe) gives per pixel the
  summed balanced observed over the summed expected; loop_strength's pileup.tsv (value_aggregate) is the same pixel by
  pixel on each map wherever the pixel is finite at every loop (coolpup.py averages observed over the loops where it
  is finite and expected over all, so the two differ by construction at the near-diagonal pixels of the short
  loops); center_oe is the sum of the centre 3 x 3 pixels' balanced observed over their expected, computed here from
  the map (cooler balanced matrix) and cooltools expected_cis directly (coolpup.py's own centre score averages the 9
  pixel ratios; its value is printed beside, not asserted).
- center_over_donut: the donut cooltools recommends for 10 kb (recommend_kernels); on a 500 bp map, where it recommends
  none, the library's ring (cooltools get_kernel(7, 4, 'donut')) and a given donut_size=[5, 2], each against the sums
  over its kernel computed here, for loop_strength and for site_pair_contacts on the loops' anchors.
- apa_p2ll: Juicer Tools 1.22.01 apa --threads 1 -u -k NONE -r 10000 (window 10, -n 30, corner 6) on the .hic of map A:
  P2LL, and the loops it read (one enhancement value each).
- center_oe_ge30bins (loops at least 30 bins apart, rounded) equals center_oe of a call with min_distance 295000
  (29.5 bins: the rounding edge), and n_ge30bins its n_eligible; the loops Juicer APA read (n_p2ll) are the same.
- the selected_on gate (records.json, hicrun.result.declared_problems), on the same two maps: no selected_on column
  (unknown: no gate, the Choices line facts.choices.selected_on; the tools row); by a difference, high on A and low on
  B (the gate names both; the by_difference row, the chr2 loops); a whole set selected on A and B alike with a class
  chosen by a difference (the classes row: the whole set's gate stays off, the class's fires in by_set and
  n_classes_selected_mixed, values.tsv carries selected_on_changed); loops selected on A only (the gate names A); on a
  map not read (no gate, the label printed as not read); unknown beside a direction (the direction still counts, the
  Choices line says unknown). Last, reference_loops writes and loop_strength reads: the union of A's and B's calls is
  selected on each map by its own calls, the same way (no gate; the counts are each map's calls)."""
import subprocess
import sys
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
import yaml
from _fixture import SET, job, parameters

BEDPE_COLS = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']

root = Path(sys.argv[1])
BIN, N = 10_000, 200
SIZES = {'chr1': N * BIN, 'chr2': N * BIN}
FLANK = 100_000
JUICER = '/opt/juicer/juicer_tools.1.22.01.jar'
# (chrom, anchor-1 start, anchor-2 start) of the loops; 10 kb anchors on the bin grid but one, whose second anchor
# starts 6 kb into a bin (midpoints 296 kb apart: 29.6 bins, rounded 30)
LOOPS = [('chr1', 300_000, 400_000), ('chr1', 500_000, 650_000), ('chr1', 800_000, 1_000_000),
         ('chr1', 300_000, 650_000), ('chr1', 400_000, 900_000), ('chr1', 200_000, 1_000_000),
         ('chr1', 1_100_000, 1_396_000),
         ('chr2', 250_000, 350_000), ('chr2', 600_000, 800_000), ('chr2', 700_000, 1_100_000),
         ('chr2', 900_000, 1_500_000)]
loops = pd.DataFrame([(c, a, a + BIN, c, b, b + BIN) for c, a, b in LOOPS],
                     columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'])


def make(path, boost, seed, weight):
    rng = np.random.default_rng(seed)
    bins = cooler.binnify(pd.Series(SIZES), BIN)
    bins['weight'] = weight(rng, len(bins))
    i, j = np.triu_indices(len(bins))
    same = (i < N) == (j < N)
    lam = np.where(same, 4000.0 / (1 + np.abs(i - j)), 2.0)
    for c, a, b in LOOPS:
        off = list(SIZES).index(c) * N
        bi, bj = off + (a + BIN // 2) // BIN, off + (b + BIN // 2) // BIN
        dot = (np.abs(i - bi) <= 1) & (np.abs(j - bj) <= 1)
        centre = (i == bi) & (j == bj)
        lam = np.where(centre, lam * boost, np.where(dot, lam * (1 + (boost - 1) / 2), lam))
    counts = rng.poisson(lam)
    keep = counts > 0
    pixels = pd.DataFrame({'bin1_id': i[keep], 'bin2_id': j[keep], 'count': counts[keep]})
    cooler.create_cooler(str(path), bins, pixels)
    return str(path), pixels, bins


a_path, a_pixels, a_bins = make(root / 'a.cool', 4.0, 1, lambda r, n: np.ones(n))
b_path, _, _ = make(root / 'b.cool', 2.5, 2, lambda r, n: r.uniform(0.6, 1.4, n))
maps = [{'label': 'A', 'path': a_path, 'group': 'a'}, {'label': 'B', 'path': b_path, 'group': 'b'}]
loops.to_csv(root / 'loops.bedpe', sep='\t', index=False)
mid = ((loops.start2 + loops.end2) // 2 - (loops.start1 + loops.end1) // 2) / BIN
assert (mid.round() >= 30).sum() == 6 and ((mid >= 29.5) & (mid < 30)).sum() == 1, mid

p = parameters('loop_strength', resolution=BIN)
assert p['min_distance'] is None and p['flank'] == 'auto' and p['center_window'] == 3, p
ls = job(root / 'ls', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'loops.bedpe')}, p, nproc=1)
assert ls['facts']['flank'] == FLANK, ls['facts']['flank']     # auto: 100 kb at 10 kb bins
summary = pd.read_csv(ls['tables']['summary'], sep='\t').set_index('sample')
cells = pd.read_csv(ls['tables']['pileup'], sep='\t')
assert (summary.n_eligible == len(loops)).all(), summary     # no masked bin: every loop is read
width = 2 * FLANK // BIN + 1

# coolpup.py 1.1.0, expected given and not divided per window (--expected --not_ooe), per map on its own
from coolpuppy import coolpup
coolpup_centre = {}
for m in maps:
    clr = cooler.Cooler(m['path'])
    expected = cooltools.expected_cis(clr, ignore_diags=2, smooth=False, aggregate_smoothed=False)
    pup = coolpup.pileup(clr, loops, features_format='bedpe', expected_df=expected, flank=FLANK, ooe=False,
                         mindist=0, min_diag=2, nproc=1)
    amap = np.asarray(pup.loc[pup['group'] == 'all', 'data'].iloc[0], float)
    num = np.asarray(pup.loc[pup['group'] == 'all', 'num'].iloc[0], float)
    assert amap.shape == (width, width), amap.shape
    mine = cells[cells['sample'] == m['label']].pivot(index='offset_y', columns='offset_x', values='value_aggregate')
    # the pixels finite at every loop (num = loops): coolpup.py averages observed over its finite pixels and expected
    # over all, so where the near-diagonal mask removes some loops' pixel the two differ by construction
    full = num == len(loops)
    assert full[width // 2 - 1:width // 2 + 2, width // 2 - 1:width // 2 + 2].all() and full.mean() > 0.8, full.mean()
    assert np.allclose(mine.to_numpy()[full], amap[full], rtol=1e-9), (m['label'], np.nanmax(np.abs(mine - amap)[full]))
    # the centre 3 x 3 pixels of every loop from the balanced matrix and the expected at their diagonals
    ex = expected.set_index(['region1', 'dist'])['balanced.avg']
    obs = exp = 0.0
    for chrom, a, b in LOOPS:
        mat = clr.matrix(balance=True).fetch(chrom)
        bi, bj = (a + BIN // 2) // BIN, (b + BIN // 2) // BIN
        obs += mat[bi - 1:bi + 2, bj - 1:bj + 2].sum()
        exp += sum(ex[chrom, (bj + y) - (bi + x)] for x in (-1, 0, 1) for y in (-1, 0, 1))
    assert np.isclose(summary.loc[m['label'], 'center_oe'], obs / exp, rtol=1e-9), (m['label'], obs / exp)
    k = width // 2
    coolpup_centre[m['label']] = float(np.nanmean(amap[k - 1:k + 2, k - 1:k + 2]))
print('coolpup.py centre score (mean of the 9 pixel ratios) beside center_oe:',
      {s: (round(v, 6), round(summary.loc[s, 'center_oe'], 6)) for s, v in coolpup_centre.items()})

# center_over_donut (loop_strength, and site_pair_contacts on the loops' anchors as sites): center_oe over the summed
# balanced observed / summed expected of the HiCCUPS donut cooltools recommends for the bin size
# (dotfinder.recommend_kernels: its donut kernel), around each loop's or pair's centre, finite pixels
from cooltools.api.dotfinder import recommend_kernels
kernel = recommend_kernels(BIN)['donut'].astype(bool)
w_d = kernel.shape[0] // 2
p_d = (int((~kernel[w_d - 1]).sum()) - 1) // 2          # the row next to the centre: 2p + 1 pixels left out
anchors = pd.concat([loops[['chrom1', 'start1', 'end1']].set_axis(['chrom', 'start', 'end'], axis=1),
                     loops[['chrom2', 'start2', 'end2']].set_axis(['chrom', 'start', 'end'], axis=1)]).drop_duplicates()
anchors.to_csv(root / 'anchors.bed', sep='\t', header=False, index=False)
sp = job(root / 'sp', 'site_pairs.py', {'maps': maps, 'sites': str(root / 'anchors.bed')},
         parameters('site_pair_contacts', resolution=BIN, shift_controls=0, distance_classes=0), nproc=1)
sp_summary = pd.read_csv(sp['tables']['summary'], sep='\t').set_index('sample')
sp_pairs = pd.read_csv(sp['tables']['pairs'], sep='\t')


def donut_ref(clr, ex, centres, kernel=kernel):
    """(centre 3 x 3 O, E, donut O, E) summed over (chrom, bin1, bin2) centres, from the balanced matrix."""
    w_d = kernel.shape[0] // 2
    sums = np.zeros(4)
    for chrom, bi, bj in centres:
        mat = clr.matrix(balance=True).fetch(chrom)
        e = np.array([[ex.get((chrom, abs((bj + x) - (bi + y))), np.nan) for x in range(-w_d, w_d + 1)]
                      for y in range(-w_d, w_d + 1)])
        o = mat[bi - w_d:bi + w_d + 1, bj - w_d:bj + w_d + 1]
        ok = kernel & np.isfinite(o) & np.isfinite(e)
        c = slice(w_d - 1, w_d + 2)
        sums += [o[c, c].sum(), e[c, c].sum(), o[ok].sum(), e[ok].sum()]
    return sums


for m in maps:
    clr = cooler.Cooler(m['path'])
    expected = cooltools.expected_cis(clr, ignore_diags=2, smooth=False, aggregate_smoothed=False)
    ex = expected.set_index(['region1', 'dist'])['balanced.avg'].to_dict()
    for what, table, centres in (
            ('loop_strength', summary, [(c, (a + BIN // 2) // BIN, (b + BIN // 2) // BIN) for c, a, b in LOOPS]),
            ('site_pair_contacts', sp_summary, [(r.chrom1, (r.start1 + r.end1) // 2 // BIN, (r.start2 + r.end2) // 2 // BIN)
                                                for r in sp_pairs.itertuples()])):
        o, e, do, de = donut_ref(clr, ex, centres)
        want = (o / e) / (do / de)
        got = table.loc[m['label'], 'center_over_donut']
        assert np.isclose(got, want, rtol=1e-9), (what, m['label'], got, want)
        assert np.isclose(table.loc[m['label'], 'center_oe'], o / e, rtol=1e-9), (what, m['label'])
    print(m['label'], 'center_over_donut', round(summary.loc[m['label'], 'center_over_donut'], 6), 'loops,',
          round(sp_summary.loc[m['label'], 'center_over_donut'], 6), 'site pairs; donut w, p', w_d, p_d)
assert {k: sp['facts']['donut'][k] for k in ('w', 'p', 'outer_kb', 'inner_kb')} == \
    {'w': w_d, 'p': p_d, 'outer_kb': w_d * BIN / 1000, 'inner_kb': p_d * BIN / 1000}, sp['facts']['donut']
assert sp['facts']['donut']['from'].startswith('cooltools recommend_kernels'), sp['facts']['donut']

# below 4 kb bins, where cooltools recommends no donut: the library's ring, cooltools get_kernel(7, 4, 'donut') on a
# 500 bp map; donut_size=[5, 2] sets another ring (get_kernel(5, 2, 'donut')); both against the same sums
from cooltools.lib.numutils import get_kernel
SB, SN = 500, 400
s_loops = [('chr1', 60 * SB, 90 * SB), ('chr1', 150 * SB, 200 * SB), ('chr1', 250 * SB, 330 * SB)]
rng = np.random.default_rng(5)
s_bins = cooler.binnify(pd.Series({'chr1': SN * SB}), SB).assign(weight=1.0)
si, sj = np.triu_indices(SN)
lam = 4000.0 / (1 + np.abs(si - sj))
for _, a, b in s_loops:
    lam = np.where((np.abs(si - a // SB) <= 1) & (np.abs(sj - b // SB) <= 1), lam * 3, lam)
counts = rng.poisson(lam)
cooler.create_cooler(str(root / 'fine.cool'), s_bins, pd.DataFrame({'bin1_id': si[counts > 0], 'bin2_id': sj[counts > 0],
                                                                     'count': counts[counts > 0]}))
pd.DataFrame([(c, a, a + SB, c, b, b + SB) for c, a, b in s_loops], columns=BEDPE_COLS).to_csv(
    root / 'fine.bedpe', sep='\t', index=False)
fine = cooler.Cooler(str(root / 'fine.cool'))
pd.DataFrame(sorted({(c, x, x + SB) for c, a, b in s_loops for x in (a, b)})).to_csv(
    root / 'fine-anchors.bed', sep='\t', header=False, index=False)
fine_ex = cooltools.expected_cis(fine, ignore_diags=2, smooth=False, aggregate_smoothed=False)
fine_ex = fine_ex.set_index(['region1', 'dist'])['balanced.avg'].to_dict()
for given, (w, pp) in ((None, (7, 4)), ([5, 2], (5, 2))):
    res = job(root / f'fine-{w}', 'loop_strength.py', {'maps': [{'label': 'F', 'path': str(root / 'fine.cool'), 'group': 'f'}],
                                                       'loops': str(root / 'fine.bedpe')},
              parameters('loop_strength', resolution=SB, flank=10_000, donut_size=given), nproc=1)
    got = pd.read_csv(res['tables']['summary'], sep='\t').center_over_donut.iloc[0]
    o, e, do, de = donut_ref(fine, fine_ex, [(c, a // SB, b // SB) for c, a, b in s_loops],
                             get_kernel(w, pp, 'donut').astype(bool))
    assert np.isclose(got, (o / e) / (do / de), rtol=1e-9), (given, got, (o / e) / (do / de))
    donut = res['facts']['donut']
    assert (donut['w'], donut['p'], donut['outer_kb'], donut['inner_kb']) == (w, pp, w * SB / 1000, pp * SB / 1000), donut
    assert donut['from'].startswith('library convention' if given is None else 'given'), donut
    # site_pair_contacts on the loops' anchors reads the same ring (donut_size reaches its worker processes)
    sp_f = job(root / f'fine-sp-{w}', 'site_pairs.py', {'maps': [{'label': 'F', 'path': str(root / 'fine.cool'), 'group': 'f'}],
                                                        'sites': str(root / 'fine-anchors.bed')},
               parameters('site_pair_contacts', resolution=SB, flank=10_000, shift_controls=0, distance_classes=0,
                          min_distance=10 * SB, max_distance=100 * SB, donut_size=given), nproc=1)
    pairs_f = pd.read_csv(sp_f['tables']['pairs'], sep='\t')
    o, e, do, de = donut_ref(fine, fine_ex, [(r.chrom1, (r.start1 + r.end1) // 2 // SB, (r.start2 + r.end2) // 2 // SB)
                                             for r in pairs_f.itertuples()], get_kernel(w, pp, 'donut').astype(bool))
    got_sp = pd.read_csv(sp_f['tables']['summary'], sep='\t').center_over_donut.iloc[0]
    assert np.isclose(got_sp, (o / e) / (do / de), rtol=1e-9), (given, got_sp, (o / e) / (do / de))
    assert (sp_f['facts']['donut']['w'], sp_f['facts']['donut']['p']) == (w, pp), sp_f['facts']['donut']
    print('500 bp bins, donut', w, pp, 'center_over_donut', round(got, 6), 'loops,', round(got_sp, 6), 'site pairs')
assert (sp_summary.center_over_donut_why_empty.isna()).all() and "center_over_donut_why_empty" not in summary

# Juicer APA on the .hic of map A (the same counts; weight 1 = Juicer NONE)
chroms = a_bins.chrom.to_numpy()
starts = a_bins.start.to_numpy()
short = pd.DataFrame({'s1': 0, 'c1': chroms[a_pixels.bin1_id], 'p1': starts[a_pixels.bin1_id] + 1, 'f1': 0,
                      's2': 0, 'c2': chroms[a_pixels.bin2_id], 'p2': starts[a_pixels.bin2_id] + 1, 'f2': 1,
                      'score': a_pixels['count']}).sort_values(['c1', 'c2'], kind='stable')
short.to_csv(root / 'a.short', sep=' ', header=False, index=False)
pd.Series(SIZES).to_csv(root / 'sizes.txt', sep='\t', header=False)
subprocess.run(['java', '-Xmx2g', '-jar', JUICER, 'pre', '-n', '-r', str(BIN), str(root / 'a.short'), str(root / 'a.hic'),
                str(root / 'sizes.txt')], check=True, capture_output=True)
loops.to_csv(root / 'juicer_loops.txt', sep='\t', index=False, header=['chr1', 'x1', 'x2', 'chr2', 'y1', 'y2'])
subprocess.run(['java', '-Xmx2g', '-jar', JUICER, 'apa', '--threads', '1', '-u', '-k', 'NONE', '-r', str(BIN), str(root / 'a.hic'),
                str(root / 'juicer_loops.txt'), str(root / 'apa')], check=True, capture_output=True)
measures = (root / 'apa' / str(BIN) / 'gw' / 'measures.txt').read_text().split('\n')
juicer = {line.split('\t')[0]: float(line.split('\t')[1]) for line in measures if '\t' in line}
assert np.isclose(summary.loc['A', 'apa_p2ll'], juicer['P2LL'], rtol=1e-6), (summary.loc['A', 'apa_p2ll'], juicer)
print('Juicer APA P2LL', juicer['P2LL'], 'loop_strength apa_p2ll', summary.loc['A', 'apa_p2ll'])
n_juicer = len((root / 'apa' / str(BIN) / 'gw' / 'enhancement.txt').read_text().split())    # one value a loop read
assert (summary.n_p2ll == 6).all() and n_juicer == 6, (summary.n_p2ll, n_juicer)

# center_oe_ge30bins = center_oe of a call with min_distance at the rounding edge
ls30 = job(root / 'ls30', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'loops.bedpe')},
           parameters('loop_strength', resolution=BIN, min_distance=295_000), nproc=1)
s30 = pd.read_csv(ls30['tables']['summary'], sep='\t').set_index('sample')
for label in ('A', 'B'):
    assert np.isclose(summary.loc[label, 'center_oe_ge30bins'], s30.loc[label, 'center_oe'], rtol=1e-12), label
    assert summary.loc[label, 'n_ge30bins'] == s30.loc[label, 'n_eligible'] == 6, (summary.loc[label], s30.loc[label])
    assert np.isclose(summary.loc[label, 'apa_p2ll'], s30.loc[label, 'apa_p2ll'], rtol=1e-12), label

# the selected_on gate, as the runtime reads the declaration (hicrun.result.declared_problems on the summary rows)
from hicrun import result as rs
spec = yaml.safe_load((SET / 'measures' / 'loop_strength.yaml').read_text())
GATE, CLASSES = 'loops selected on the read maps', 'loop classes selected on the read maps'


def gate(name, table, classes=None, read=None):
    table.to_csv(root / f'{name}.tsv', sep='\t', index=False)
    for c, t in (classes or {}).items():
        t.to_csv(root / f'{c}.tsv', sep='\t', index=False)
    ins = {'maps': read or maps, 'loops': str(root / f'{name}.tsv')}
    if classes:
        ins['classes'] = {c: str(root / f'{c}.tsv') for c in classes}
    res = job(root / name, 'loop_strength.py', ins, p, nproc=1)
    rows = pd.read_csv(res['tables']['summary'], sep='\t', keep_default_na=False).to_dict('records')
    gates = {g['object']: g for g in rs.declared_problems(spec, [{k: str(v) for k, v in r.items()} for r in rows], p)}
    return res, pd.DataFrame(rows).set_index('sample'), gates


def counts(s, label):
    return tuple(int(s.loc[label, c]) for c in ('n_selected_high', 'n_selected_low', 'n_selected_on_read',
                                                'selected_on_read_mixed'))


# no column (the tools row): unknown, no gate; the call's Choices line says how many loops
assert ls['facts']['choices']['selected_on']['chosen'] == {'unknown': len(loops)}, ls['facts'].get('choices')
assert (summary.n_selected_unknown == len(loops)).all() and (summary.selected_on_read_mixed == 0).all(), summary
rows = [{k: str(v) for k, v in r.items()} for r in pd.read_csv(ls['tables']['summary'], sep='\t').to_dict('records')]
assert not [g for g in rs.declared_problems(spec, rows, p) if g['object'] == GATE]
# by a difference (the by_difference row, the chr2 loops): high on A, low on B, the gate names both
chr2 = loops[loops.chrom1 == 'chr2']
res, s, gates = gate('by_difference', chr2.assign(selected_on='A;B:low'))
assert gates[GATE]['n'] == 2 and counts(s, 'A') == (4, 0, 4, 1) and counts(s, 'B') == (0, 4, 4, 1), (gates, s)
# the whole set selected alike on A and B, a class chosen on them by a difference (the classes row)
chr1 = loops[loops.chrom1 == 'chr1']
res, s, gates = gate('classed', chr1.assign(selected_on='A;B'), {'changed': chr1.head(3).assign(selected_on='A;B:low')})
assert GATE not in gates and counts(s, 'A') == (7, 0, 7, 0) and counts(s, 'B') == (7, 0, 7, 0), (gates, s)
assert any('selected these loops the same way' in n for n in res['notes']), res['notes']
assert gates[CLASSES]['n'] == 2 and (s.n_classes_selected_mixed == 1).all(), (gates, s)
by_set = pd.read_csv(res['tables']['by_set'], sep='\t').set_index(['loop_set', 'sample'])
assert by_set.loc[('changed', 'B'), ['n_selected_high', 'n_selected_low', 'selected_on_read_mixed']].tolist() == [3, 3, 1]
assert by_set.loc[('all', 'B'), 'selected_on_read_mixed'] == 0, by_set
v = pd.read_csv(res['tables']['values'], sep='\t')
assert set(v.loc[v.classes == 'changed', 'selected_on_changed']) == {'A;B;B:low'}, v
assert v.loc[v.classes.isna(), 'selected_on_changed'].isna().all() and set(v.selected_on) == {'A;B'}, v
# on A only; on a map not read (printed, no gate); unknown beside a direction (the direction counts, Choices unknown)
res, s, gates = gate('one_side', loops.assign(selected_on='A'))
assert gates[GATE]['n'] == 1 and 'A' in str(gates[GATE]['items']) and counts(s, 'B') == (0, 0, 0, 0), (gates, s)
res, s, gates = gate('elsewhere', loops.assign(selected_on='C'))
assert not gates and (s.n_selected_on_read == 0).all() and 'selected_on' not in res['facts'].get('choices', {}), (gates, res['facts'])
assert res['facts']['selected_on_not_read'] == ['C'] and any('not read here: C' in n for n in res['notes'])
res, s, gates = gate('unknown_direction', loops.assign(selected_on='unknown;A;B:low'))
assert gates[GATE]['n'] == 2 and res['facts']['choices']['selected_on']['chosen'] == {'unknown': len(loops)}, gates
# the gate's first sentence gives the loops selected (n_selected_on_read, a column of the summary), then where, a side
# with none left out (no 0, no None)
text = gates[GATE]['text']
assert text.startswith(f'n_selected_on_read: {2 * len(loops)} loops selected on the read maps in 2 of 2 samples'), text
assert f'A: high on {len(loops)} of {len(loops)} loops' in text and f'B: low on {len(loops)} of' in text, text
assert 'None' not in text and ' 0 ' not in text, text
# three maps read (a third label on B's map): a set selected on A only is clean between B and C, and the gate says so;
# a class chosen on A and B is named with them, a class called on A only reads clean between B and C
three = maps + [{'label': 'C', 'path': b_path, 'group': 'c'}]
res, s, gates = gate('first_only', chr1.assign(selected_on='A'), read=three)
assert gates[GATE]['n'] == 1 and counts(s, 'A') == (7, 0, 7, 1) and counts(s, 'C') == (0, 0, 0, 0), (gates, s)
assert 'A: high on 7 of 7 loops; the set was not selected on B or C: its change between them is read without that ' \
       'selection' in gates[GATE]['text'], gates[GATE]['text']
marked = chr1.assign(selected_on=['A'] * 3 + [''] + ['A:low;B'] * 3)      # each loop's own selection
res, s, gates = gate('first_classes', marked, {'first_calls': marked.head(3), 'up': marked.tail(3)}, read=three)
assert gates[CLASSES]['n'] == 2 and s.n_classes_selected_mixed.to_dict() == {'A': 2, 'B': 1, 'C': 0}, (gates, s)
said = gates[CLASSES]['text']
assert 'first_calls was not selected on B or C: its change between them is read without that selection' in said, said
assert 'up was selected on A, B' in said, said

# reference_loops writes and loop_strength reads the union of each map's calls, with different positions selected
# on each map (each input has its own label in selected_on, as hicrun hands a loop_calls table on).
calls = {'A': loops[loops.chrom1 == 'chr1'].iloc[:5], 'B': loops.iloc[3:]}
for label, t in calls.items():
    t.drop(columns='selected_on', errors='ignore').assign(selected_on=label).to_csv(root / f'calls_{label}.bedpe',
                                                                                 sep='\t', index=False)
union = job(root / 'union', 'reference_loops.py', {'calls': [{'label': k, 'path': str(root / f'calls_{k}.bedpe'),
                                                              'group': k.lower()} for k in calls]},
            parameters('reference_loops'))
res = job(root / 'chained', 'loop_strength.py', {'maps': maps, 'loops': union['tables']['loops']}, p, nproc=1)
s = pd.read_csv(res['tables']['summary'], sep='\t').set_index('sample')
assert counts(s, 'A') == (5, 0, 5, 1) and counts(s, 'B') == (8, 0, 8, 1), s
assert res['facts']['selected_on_from'] == 'table' and 'selected_on' not in res['facts'].get('choices', {}), res['facts']
print('loop_strength against coolpup.py 1.1.0 and Juicer APA, center_oe_ge30bins and the selected_on gate pass')
