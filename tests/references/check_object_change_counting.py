"""object_change counting noise: on a small count table planted in two maps of unequal library sizes (ties, falls and
rises, empty objects, an object off the maps' chromosomes), the share of objects that fall, fall at least 2-fold and
rise at least 2-fold that counting alone gives at these depths is each object's total split binomially in proportion
to the library sizes, averaged over the objects. Computed here by enumeration from the matrices, in integers (the log2
ratio with 0.5 added compared as (2k + 1) Lr against (2(n - k) + 1) Lc) and exact binomial probabilities (math.comb
with fractions); the recipe's values agree to the ten significant digits its table keeps. The share minus its counting value and that difference's interval
(the share's interval moved by the same value) are checked against the summary's share and interval."""
import math
import sys
from fractions import Fraction
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from _fixture import job, parameters

root = Path(sys.argv[1])
BIN, N = 1000, 40
chroms = ['chr1', 'chr2', 'chr3', 'chr4']
bins = cooler.binnify(pd.Series({c: N * BIN for c in chroms}), BIN)
# per chromosome the loops (i, j) and their counts (WT, KO): ties, falls, rises, zeros, one large
plan = [(2, 9, 5, 5), (4, 12, 0, 0), (6, 15, 10, 3), (8, 20, 1, 7), (11, 25, 30, 31), (14, 30, 2, 2), (16, 33, 12, 25)]
rows, loops = {'WT': [], 'KO': []}, []
for c, chrom in enumerate(chroms):
    off = c * N
    for k, (i, j, wt, ko) in enumerate(plan):
        wt, ko = wt + c, ko + (c * k) % 4            # vary the counts a little from chromosome to chromosome
        for side, n in (('WT', wt), ('KO', ko)):
            if n:
                rows[side].append((off + i, off + j, n))
        loops.append((chrom, i * BIN, i * BIN + BIN, chrom, j * BIN, j * BIN + BIN))
    rows['WT'].append((off, off + 1, 400))           # the rest of each library: unequal sizes (KO larger)
    rows['KO'].append((off, off + 1, 700))
uris = {}
for side, px in rows.items():
    frame = pd.DataFrame(px, columns=['bin1_id', 'bin2_id', 'count']).groupby(['bin1_id', 'bin2_id'], as_index=False).sum()
    uris[side] = str(root / f'{side.lower()}.cool')
    cooler.create_cooler(uris[side], bins, frame.sort_values(['bin1_id', 'bin2_id']))
bedpe = pd.DataFrame(loops + [('chr9', 1000, 2000, 'chr9', 9000, 10000)],
                     columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'])
bedpe.assign(selected_on='').to_csv(root / 'loops.bedpe', sep='\t', index=False)
maps = [{'label': 'WT_u1', 'path': uris['WT'], 'group': 'WT', 'unit': 'u1', 'pair_with': ''},
        {'label': 'KO_u1', 'path': uris['KO'], 'group': 'KO', 'unit': 'u1', 'pair_with': ''}]
p = parameters('object_change', reference_condition='WT', resolution=BIN, chroms='all', stratum_field='none')
r = job(root / 'counting', 'object_change.py', {'objects': str(root / 'loops.bedpe'), 'maps': maps}, p)

# the counts and library sizes from the matrices
Lr, Lc = (int(cooler.Cooler(uris[s]).pixels()[:]['count'].sum()) for s in ('WT', 'KO'))
assert Lr != Lc
got_counts = []
for chrom, s1, e1, _, s2, e2 in loops:
    got_counts.append(tuple(int(cooler.Cooler(uris[s]).matrix(balance=False).fetch((chrom, s1, e1), (chrom, s2, e2)).sum())
                            for s in ('KO', 'WT')))
objs = pd.read_csv(r['tables']['objects'], sep='\t')
assert len(objs) == len(loops) and list(zip(objs.condition_count, objs.reference_count)) == got_counts, objs
assert any('off the chosen chromosomes' in n for n in r['notes']), r['notes']       # the chr9 object is left out
assert any(c == w for c, w in got_counts) and any(c == w == 0 for c, w in got_counts)   # ties, and empty objects


def noise(counts, Lc, Lr):
    """(any fall, fall >= 2-fold, rise >= 2-fold) under counting alone, exact."""
    q = Fraction(Lc, Lc + Lr)
    out = [Fraction(0)] * 3
    for c, w in counts:
        n = c + w
        for k in range(n + 1):
            pk = math.comb(n, k) * q ** k * (1 - q) ** (n - k)
            a, b = (2 * k + 1) * Lr, (2 * (n - k) + 1) * Lc        # ratio = a / b: below 1 a fall
            out[0] += pk if a < b else 0
            out[1] += pk if 2 * a <= b else 0
            out[2] += pk if a >= 2 * b else 0
    return [float(x / len(counts)) for x in out]


want = noise(got_counts, Lc, Lr)
summary = pd.read_csv(r['tables']['summary'], sep='\t').iloc[0]
for col, w in zip(('fraction_decreased', 'fraction_decreased_fold', 'fraction_increased_fold'), want):
    assert np.isclose(summary[f'{col}_counting'], w, rtol=1e-9, atol=0), (col, summary[f'{col}_counting'], w)
    assert np.isclose(summary[f'{col}_minus_counting'], summary[col] - w), col
    for end in ('low', 'high'):
        assert np.isclose(summary[f'{col}_minus_counting_block_{end}'], summary[f'{col}_block_{end}'] - w), (col, end)
# the observed shares from the counts (0.5 added each side)
l2 = np.log2(((objs.condition_count + 0.5) / Lc) / ((objs.reference_count + 0.5) / Lr))
assert np.isclose(summary.fraction_decreased, (l2 < 0).mean()) and np.isclose(summary.fraction_decreased_fold, (l2 <= -1).mean())
assert np.isclose(summary.fraction_increased_fold, (l2 >= 1).mean())
assert all(np.isfinite(summary[f'fraction_decreased_block_{e}']) for e in ('low', 'high'))   # four chromosomes: an interval
assert pd.isna(summary.n_decreased_fdr) and summary.n_decreased_fdr_why_empty.startswith('no count test'), summary
line, = r['facts']['on_these_data']
assert 'counting noise only, 1 unit(s) against 1: variation between units is not measured' in line, line
# equal libraries and no ties: the share of any fall under counting alone is 1/2 by symmetry (a check of the formula)
assert np.isclose(noise([(3, 4), (0, 1), (5, 2)], 10, 10)[0], 0.5)

# two maps that list their chromosomes in another order (chr1, chr2 and 2, 1, read under the first map's names): each
# map's counts are found on its own bins, so the loop reads 10 on both, as cooler's fetch by coordinates gives
# (Astra's counterexample of the first batch: the first map's global bin ids read 0 on the second, log2 -4.39)
def ordered(name, names):
    b = cooler.binnify(pd.Series({c: 8 * BIN for c in names}), BIN)
    px = []
    for k, c in enumerate(names):
        px += [(k * 8, k * 8 + 1, 80), (k * 8 + 1, k * 8 + 6, 10 if c.endswith('1') else 30)]
    px.append((2, 11, 40))
    cooler.create_cooler(str(root / name), b, pd.DataFrame(sorted(px), columns=['bin1_id', 'bin2_id', 'count']),
                         ordered=True)
    return str(root / name)
two = [ordered('order_a.cool', ['chr1', 'chr2']), ordered('order_b.cool', ['2', '1'])]
(root / 'order.bedpe').write_text('chrom1\tstart1\tend1\tchrom2\tstart2\tend2\nchr1\t1000\t2000\tchr1\t6000\t7000\n')
o = job(root / 'order', 'object_change.py', {'maps': [{'label': k, 'path': f, 'group': k, 'unit': k} for k, f in
                                                       zip('AB', two)], 'objects': str(root / 'order.bedpe')},
        parameters('object_change', reference_condition='A', resolution=BIN, chroms='all', stratum_field='none'))
by_fetch = [cooler.Cooler(f).matrix(balance=False).fetch((c, 1000, 2000), (c, 6000, 7000)).item()
            for f, c in zip(two, ['chr1', '1'])]
row = pd.read_csv(o['tables']['objects'], sep='\t').iloc[0]
assert by_fetch == [10, 10] and (row.reference_count, row.condition_count) == (10, 10), (by_fetch, row)
print('object_change counting checks pass')
