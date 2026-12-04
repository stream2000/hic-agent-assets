"""reference_loops on given loop lists (pool none): near calls united by the seed rule and where each loop was selected
(selected_on).

Part 1, three samples: WT1 and WT2 (the reference condition, plain BEDPE: selected on their own labels) and KO1 (a
table with a selected_on column, as hicrun hands a loop_calls table on: the column is the declaration). One loop is
called by all three; one KO1 loop is 5 kb from a WT1 call (one loop under the sum of the anchor widths, 20 kb for
10 kb anchors); one is KO1's alone. With the union (the default set) a loop is written at its seed's coordinates (the
finest, then the one more lists called, then the first by coordinate) with the callers of every call it took (samples,
n_sets) and their selected_on; with set specific the condition's callers and every reference map selected low.

Part 2 (the seed rule, reference_loops/seeds): three samples S1-S3. The same 5 kb loop called by each one bin further
(S1 at x, S2 x + 5 kb, S3 x + 10 kb: within 10 kb of S1, the seed); two different 5 kb loops 20 kb apart on the left
anchor (P by S1, Q by S2) and a 25 kb loop R (by S3) between them, within the rule of both (a chain P-R-Q). Uniting by
connected neighbours makes the chain one loop; the seed rule makes two: P takes R, Q stays its own. A 10 kb loop called
by two lists and a 5 kb loop called by one, matching each other: the finer is the seed. The hand table gives the
loops, their samples and selected_on; connected components over the same pairs give one fewer loop on the chain."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
from _fixture import job, parameters
from _loops import BEDPE, loop_pairs

root = Path(sys.argv[1])
SET = Path(__file__).resolve().parents[2]
DATA = SET / 'tests' / 'data' / 'reference_loops'
cols = BEDPE


def loops_of(res):
    t = pd.read_csv(res['tables']['loops'], sep='\t', keep_default_na=False)
    return {tuple(r[c] for c in cols): (r['samples'], r['selected_on'], r['n_sets']) for r in t.to_dict('records')}


def written(frame, name, header=False):
    frame.to_csv(root / name, sep='\t', index=False, header=header)
    assert (root / name).read_bytes() == (DATA / name).read_bytes(), name


p = parameters('reference_loops', pool='none')
assert p['set'] == 'union' and p['match_tolerance_bp'] == 'auto', p

# part 1
shared = ('chr1', 100_000, 110_000, 'chr1', 400_000, 410_000)
wt1 = pd.DataFrame([shared, ('chr1', 500_000, 510_000, 'chr1', 900_000, 910_000)], columns=cols)
wt2 = pd.DataFrame([shared, ('chr2', 200_000, 210_000, 'chr2', 600_000, 610_000)], columns=cols)
ko1 = pd.DataFrame([shared, ('chr1', 505_000, 515_000, 'chr1', 905_000, 915_000),       # WT1's second loop, 5 kb off
                    ('chr2', 300_000, 310_000, 'chr2', 800_000, 810_000)], columns=cols)  # KO1's alone
ko1['selected_on'] = 'KO1'                     # as hicrun writes it on a loop_calls table it hands on (label_column)
written(wt1, 'wt1.bedpe')
written(wt2, 'wt2.bedpe')
written(ko1, 'ko1.tsv', header=True)
calls = [{'label': 'WT1', 'path': str(DATA / 'wt1.bedpe'), 'group': 'WT'},
         {'label': 'WT2', 'path': str(DATA / 'wt2.bedpe'), 'group': 'WT'},
         {'label': 'KO1', 'path': str(DATA / 'ko1.tsv'), 'group': 'KO'}]
res = job(root / 'union', 'reference_loops.py', {'calls': calls}, p)
got = loops_of(res)
want = {shared: ('WT1,WT2,KO1', 'WT1;WT2;KO1', 3),
        ('chr1', 500_000, 510_000, 'chr1', 900_000, 910_000): ('WT1,KO1', 'WT1;KO1', 2),     # the seed: first start
        ('chr2', 200_000, 210_000, 'chr2', 600_000, 610_000): ('WT2', 'WT2', 1),
        ('chr2', 300_000, 310_000, 'chr2', 800_000, 810_000): ('KO1', 'KO1', 1)}
assert got == want, got
assert res['facts']['set_lines'] == {'WT1': "2 loops given, 0 of the set's loops in it alone",
                                     'WT2': "2 loops given, 1 of the set's loops in it alone",
                                     'KO1': "3 loops given, 1 of the set's loops in it alone"}, res['facts']['set_lines']
chosen = res['facts']['choices']['match_tolerance_bp']
assert list(chosen['chosen']) == ['sum of anchor widths (anchors 10,000 bp; tolerance 20,000 bp)'], chosen

got = loops_of(job(root / 'specific', 'reference_loops.py', {'calls': calls}, dict(p, set='specific', reference='WT')))
assert got == {('chr2', 300_000, 310_000, 'chr2', 800_000, 810_000): ('KO1', 'KO1;WT1:low;WT2:low', 1)}, got

# a declared selected_on column is read as it is (a registered table that names other maps), a list without one is
# selected on its own label
declared = ko1.assign(selected_on='OTHER')
declared.to_csv(root / 'declared.tsv', sep='\t', index=False)
got = loops_of(job(root / 'declared', 'reference_loops.py',
                   {'calls': {'KO1': str(root / 'declared.tsv'), 'WT2': str(DATA / 'wt2.bedpe')}}, p))
assert got[('chr2', 300_000, 310_000, 'chr2', 800_000, 810_000)] == ('KO1', 'OTHER', 1), got
assert got[('chr2', 200_000, 210_000, 'chr2', 600_000, 610_000)] == ('WT2', 'WT2', 1), got

# calls given with a pool that calls maps: refused, saying which input goes with which value
try:
    job(root / 'refused', 'reference_loops.py', {'calls': calls}, parameters('reference_loops'))
    raise AssertionError('calls with pool full_depth must refuse')
except ValueError as e:
    assert "calls= are read with pool none only" in str(e) and "pool='none'" in str(e), e
try:
    job(root / 'nothing', 'reference_loops.py', {'maps': []}, p)
    raise AssertionError('pool none without calls must refuse')
except ValueError as e:
    assert 'pool none unites given loop lists: give calls=' in str(e), e

# part 2: the seed rule
x = 3_000_000
s1 = pd.DataFrame([('chr1', x, x + 5_000, 'chr1', x + 600_000, x + 605_000),               # the shifted loop
                   ('chr1', 1_000_000, 1_005_000, 'chr1', 1_500_000, 1_505_000),            # P
                   ('chr3', 100_000, 105_000, 'chr3', 700_000, 705_000)], columns=cols)     # the 5 kb of one list
s2 = pd.DataFrame([('chr1', x + 5_000, x + 10_000, 'chr1', x + 605_000, x + 610_000),
                   ('chr1', 1_020_000, 1_025_000, 'chr1', 1_500_000, 1_505_000),            # Q: 20 kb from P
                   ('chr3', 100_000, 110_000, 'chr3', 700_000, 710_000)], columns=cols)     # the 10 kb of two lists
s3 = pd.DataFrame([('chr1', x + 10_000, x + 15_000, 'chr1', x + 610_000, x + 615_000),
                   ('chr1', 1_000_000, 1_025_000, 'chr1', 1_500_000, 1_525_000),            # R: 25 kb, between P and Q
                   ('chr3', 100_000, 110_000, 'chr3', 700_000, 710_000)], columns=cols)
for f, name in ((s1, 's1.bedpe'), (s2, 's2.bedpe'), (s3, 's3.bedpe')):
    written(f, name)
seeds = [{'label': f'S{i}', 'path': str(DATA / f's{i}.bedpe'), 'group': f'S{i}'} for i in (1, 2, 3)]
got = loops_of(job(root / 'seeds', 'reference_loops.py', {'calls': seeds}, p))
want = {('chr1', x, x + 5_000, 'chr1', x + 600_000, x + 605_000): ('S1,S2,S3', 'S1;S2;S3', 3),
        ('chr1', 1_000_000, 1_005_000, 'chr1', 1_500_000, 1_505_000): ('S1,S3', 'S1;S3', 2),
        ('chr1', 1_020_000, 1_025_000, 'chr1', 1_500_000, 1_505_000): ('S2', 'S2', 1),
        ('chr3', 100_000, 105_000, 'chr3', 700_000, 705_000): ('S1,S2,S3', 'S1;S2;S3', 3)}
assert got == want, got

# connected components over the same pairs: the chain is one loop, so one fewer than the seed rule
every = pd.concat([s1, s2, s3], ignore_index=True).drop_duplicates(BEDPE).reset_index(drop=True)
pairs = loop_pairs(every, every)
graph = sp.coo_matrix((np.ones(len(pairs)), (pairs.i, pairs.j)), shape=(len(every), len(every)))
n_components = cg.connected_components(graph, directed=False)[0]
assert n_components == len(want) - 1, (n_components, len(want))
print(f'reference_loops ok: seed rule {len(want)} loops, connected components {n_components}')
