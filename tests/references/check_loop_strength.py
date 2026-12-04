"""loop_strength against the standard tools, and the selected_on gate.

Two maps at 10 kb (two chromosomes of 2 Mb), loops 10 to 80 bins apart and one at 29.6 bins (anchor midpoints 296 kb
apart: Juicer APA -n 30 compares the separation rounded to bins). Map A has weight 1 everywhere, so its balanced
contacts are its counts and a .hic made from the same counts (juicer_tools pre -n) is the same matrix; map B has
uneven weights.

- center_oe: coolpup.py 1.1.0 (coolpuppy.pileup, expected given, ooe=False: --expected --not_ooe) gives per pixel the
  summed balanced observed over the summed expected; loop_strength's pileup.tsv (value_aggregate) is the same pixel by
  pixel on each map wherever the pixel is finite at every loop (coolpup.py averages observed over the loops where it
  is finite and expected over all, so the two differ by construction at the near-diagonal pixels of the short
  loops), and center_oe is the sum of the centre 3 x 3 pixels' observed over their expected (coolpup.py's
  own centre score averages the 9 pixel ratios; its value is printed beside, not asserted).
- apa_p2ll: Juicer Tools 1.22.01 apa --threads 1 -u -k NONE -r 10000 (window 10, -n 30, corner 6) on the .hic of map A:
  P2LL, and the loops it read (one enhancement value each).
- center_oe_ge30bins (loops at least 30 bins apart, rounded) equals center_oe of a call with min_distance 295000
  (29.5 bins: the rounding edge), and n_ge30bins its n_eligible; the loops Juicer APA read (n_p2ll) are the same.
- the selected_on gate (records.json, hicrun.result.declared_problems): loops selected on A only (the gate names A);
  on A and B both high (no gate, the same way on every map read); by a difference, high on A and low on B (the gate
  names both); on another map C (no gate); no selected_on column (unknown: no gate, the Choices line
  facts.choices.selected_on)."""
import subprocess
import sys
from pathlib import Path

import cooler
import cooltools
import numpy as np
import pandas as pd
import yaml
from _fixture import SET, job, parameters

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
assert p['min_distance'] is None and p['flank'] == FLANK and p['center_window'] == 3, p
ls = job(root / 'ls', 'loop_strength.py', {'maps': maps, 'loops': str(root / 'loops.bedpe')}, p, nproc=1)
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
    g = cells[cells['sample'] == m['label']]
    c = g[(g.offset_x.abs() <= 1) & (g.offset_y.abs() <= 1)]
    want = c.observed_sum.sum() / c.expected_sum.sum()
    assert np.isclose(summary.loc[m['label'], 'center_oe'], want, rtol=1e-12), (m['label'], want)
    k = width // 2
    coolpup_centre[m['label']] = float(np.nanmean(amap[k - 1:k + 2, k - 1:k + 2]))
print('coolpup.py centre score (mean of the 9 pixel ratios) beside center_oe:',
      {s: (round(v, 6), round(summary.loc[s, 'center_oe'], 6)) for s, v in coolpup_centre.items()})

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


def gate(name, column):
    table = loops if column is None else loops.assign(selected_on=column)
    table.to_csv(root / f'{name}.tsv', sep='\t', index=False)
    res = job(root / name, 'loop_strength.py', {'maps': maps, 'loops': str(root / f'{name}.tsv')}, p, nproc=1)
    rows = pd.read_csv(res['tables']['summary'], sep='\t', keep_default_na=False).to_dict('records')
    rows = [{k: str(v) for k, v in r.items()} for r in rows]
    gates = [g for g in rs.declared_problems(spec, rows, p) if g['object'] == 'loops selected on the read maps']
    return res, pd.DataFrame(rows).set_index('sample'), gates


res, s, gates = gate('one_side', 'A')
assert len(gates) == 1 and gates[0]['n'] == 1 and 'A' in str(gates[0]['items']), gates
assert s.loc['A', 'selected_on_read'] == f'high on {len(loops)} of {len(loops)} loops', s
assert s.loc['B', 'selected_on_read'] == f'none of {len(loops)} loops' and s.loc['B', 'selected_on_read_mixed'] == '0', s
res, s, gates = gate('both_high', 'A;B')
assert not gates and (s.selected_on_read_mixed == '0').all(), (gates, s)
assert res['notes'] and any('selected these loops the same way' in n for n in res['notes']), res['notes']
res, s, gates = gate('by_difference', 'A;B:low')
assert len(gates) == 1 and gates[0]['n'] == 2, gates
assert s.loc['B', 'selected_on_read'] == f'low on {len(loops)} of {len(loops)} loops', s
res, s, gates = gate('elsewhere', 'C')
assert not gates and (s.n_selected_on_read == '0').all(), (gates, s)
assert 'choices' not in res['facts'], res['facts'].get('choices')
# no column: unknown, no gate; the call's Choices line says how many loops
assert ls['facts']['choices']['selected_on']['chosen'] == {'unknown': len(loops)}, ls['facts'].get('choices')
assert (summary.selected_on_read == 'unknown').all() and (summary.selected_on_read_mixed == 0).all(), summary
rows = [{k: str(v) for k, v in r.items()} for r in pd.read_csv(ls['tables']['summary'], sep='\t').to_dict('records')]
assert not [g for g in rs.declared_problems(spec, rows, p) if g['object'] == 'loops selected on the read maps']
print('loop_strength against coolpup.py 1.1.0 and Juicer APA, center_oe_ge30bins and the selected_on gate pass')
