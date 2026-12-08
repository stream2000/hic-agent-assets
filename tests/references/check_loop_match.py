"""Matching two loop lists (_loops.loop_pairs; loop_retention, reference_loops): by default both ends of the left
anchors within the sum of the two left-anchor widths and both ends of the right anchors within the sum of the two
right-anchor widths, inclusive; match_tolerance_bp = one tolerance at all four ends.

Two hand-made lists A (the fixed set) and B (one sample's calls), one case a region of chr1 (2 Mb apart, so no case
reaches another): 5 kb and 25 kb anchors, left and right widths different on one loop, starts 0, 1, 2 and 3 bins
apart, pairs exactly on the boundary of the sum, a loop written with its two anchors the other way round, and the same
loop on chr2. The hand table names, for each case, whether the pair matches under the sum rule and under 10 kb.
References:
- the hand table, for loop_pairs both ways (A against B and B against A), and after swapping the two anchors of every
  loop in both lists (the rule reads each anchor's own widths, so the pairs stay);
- Juicer Tools 1.22.01 `compare -m 10000 0` (CompareLists, Feature2D.equals: all four ends within 10 kb) on the 5 kb
  against 5 kb cases: the sum rule is Juicer's there; and on every case against match_tolerance_bp=10000;
- the loop_retention rows (loop_match/sum, loop_match/fixed): which fixed loops are retained and how many calls are in
  the set; loop_match/same_condition: the set one sample's own calls, its row empty and the floor of another
  condition's row the share on the other samples of the set's condition."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
from _fixture import job, parameters
from _loops import BEDPE, loop_pairs, matched_mask

root = Path(sys.argv[1])
JUICER = '/opt/juicer/juicer_tools.1.22.01.jar'
SET = Path(__file__).resolve().parents[2]
DATA = SET / 'tests' / 'data' / 'loop_match'

# (name, A loop, B loop, matches under the sum rule, under 10 kb at all four ends); a loop: (chrom, left start, left
# width, right start, right width), the right anchor 400 kb on
K = 1000
CASES = [
    ('5/5 same', (0, 5, 0, 5), (0, 5, 0, 5), True, True),
    ('5/5 one bin', (0, 5, 0, 5), (5, 5, 5, 5), True, True),
    ('5/5 two bins (the sum, 10 kb)', (0, 5, 0, 5), (10, 5, 10, 5), True, True),
    ('5/5 three bins', (0, 5, 0, 5), (15, 5, 15, 5), False, False),
    ('5/5 left two bins, right three', (0, 5, 0, 5), (10, 5, 15, 5), False, False),
    ('25/25 one bin', (0, 25, 0, 25), (25, 25, 25, 25), True, False),
    ('25/25 two bins (the sum, 50 kb)', (0, 25, 0, 25), (50, 25, 50, 25), True, False),
    ('25/25 three bins', (0, 25, 0, 25), (75, 25, 75, 25), False, False),
    ('5 against 25, same start', (0, 5, 0, 5), (0, 25, 0, 25), True, False),
    ('5 against 25, the 5 kb bin at its end', (20, 5, 20, 5), (0, 25, 0, 25), True, False),
    ('5 against 25, one 25 kb bin before', (0, 5, 0, 5), (-25, 25, -25, 25), True, False),
    ('5 against 25, one 25 kb bin after', (0, 5, 0, 5), (25, 25, 25, 25), False, False),
    ('left 5 right 25, right 40 kb off', (0, 5, 0, 25), (0, 5, 40, 25), True, False),
    ('left 5 right 25, right 50 kb off (the sum)', (0, 5, 0, 25), (0, 5, 50, 25), True, False),
    ('left 5 right 25, left 15 kb off', (0, 5, 0, 25), (15, 5, 0, 25), False, False),
    ('left 25 right 5, left 40 kb off', (0, 25, 0, 5), (40, 25, 0, 5), True, False),
]


def loop(chrom, origin, spec):
    l0, lw, r0, rw = spec
    return (chrom, origin + l0 * K, origin + l0 * K + lw * K, chrom, origin + 400 * K + r0 * K,
            origin + 400 * K + r0 * K + rw * K)


a_rows, b_rows, want_sum, want_10 = [], [], set(), set()
for k, (name, a, b, sum_rule, ten) in enumerate(CASES):
    origin = 2_000 * K * (k + 1)
    a_rows.append(loop('chr1', origin, a))
    b_rows.append(loop('chr1', origin, b))
    if sum_rule:
        want_sum.add((k, k))
    if ten:
        want_10.add((k, k))
# the same loop written with its anchors the other way round (right anchor first): not the same row of a BEDPE
origin = 2_000 * K * (len(CASES) + 1)
a_rows.append(loop('chr1', origin, (0, 5, 0, 5)))
x = loop('chr1', origin, (0, 5, 0, 5))
b_rows.append((x[3], x[4], x[5], x[0], x[1], x[2]))
# the same coordinates on another chromosome
a_rows.append(loop('chr1', origin + 2_000 * K, (0, 5, 0, 5)))
b_rows.append(loop('chr2', origin + 2_000 * K, (0, 5, 0, 5)))
A, B = pd.DataFrame(a_rows, columns=BEDPE), pd.DataFrame(b_rows, columns=BEDPE)
pairs = lambda p: set(zip(p.i, p.j))

# the archived inputs are these lists
for frame, name in ((A, 'a.bedpe'), (B, 'b.bedpe')):
    frame.to_csv(root / name, sep='\t', index=False, header=False)
    assert (root / name).read_bytes() == (DATA / name).read_bytes(), name

# the hand table, both ways, and with the anchors swapped in both lists
got = pairs(loop_pairs(A, B))
assert got == want_sum, sorted(got ^ want_sum)
assert pairs(loop_pairs(B, A)) == {(j, i) for i, j in want_sum}
swap = lambda f: f.rename(columns=dict(zip(BEDPE, BEDPE[3:] + BEDPE[:3])))[BEDPE]
assert pairs(loop_pairs(swap(A), swap(B))) == want_sum
assert pairs(loop_pairs(A, B, 10_000)) == want_10
# distance: the largest of the four end offsets
d = loop_pairs(A, B).set_index(['i', 'j']).distance
assert d[(2, 2)] == 10_000 and d[(6, 6)] == 50_000 and d[(13, 13)] == 50_000, d

# Juicer CompareLists at 10 kb: the 5 kb against 5 kb cases (the sum rule is Juicer's there), and every case against
# the 10 kb override
(root / 'chrom.sizes').write_text('chr1\t248956422\nchr2\t242193529\n')
JUICER_HEAD = ['chr1', 'x1', 'x2', 'chr2', 'y1', 'y2']


def juicer_matched(a, b, name):
    """Rows of a that Juicer compare 0 finds in b (exact or within 10 kb)."""
    a.to_csv(root / f'{name}_a.bedpe', sep='\t', index=False, header=JUICER_HEAD)
    b.to_csv(root / f'{name}_b.bedpe', sep='\t', index=False, header=JUICER_HEAD)
    out = root / f'{name}_cmp.bedpe'
    run = subprocess.run(['java', '-Xmx1g', '-jar', JUICER, 'compare', '-m', '10000', '0', str(root / 'chrom.sizes'),
                          str(root / f'{name}_a.bedpe'), str(root / f'{name}_b.bedpe'), str(out)],
                         capture_output=True, text=True, check=True)
    text = run.stdout
    table = pd.read_csv(out, sep='\t', comment=None)
    table = table.loc[~table.iloc[:, 0].astype(str).str.startswith('#')]
    parent = table['parent_list'].astype(str)
    rows = table.loc[parent.isin(['Common', 'A']), table.columns[:6]]
    rows.columns = BEDPE
    for c in ('start1', 'end1', 'start2', 'end2'):
        rows[c] = rows[c].astype(int)
    rows['chrom1'] = 'chr' + rows.chrom1.astype(str).str.removeprefix('chr')
    rows['chrom2'] = 'chr' + rows.chrom2.astype(str).str.removeprefix('chr')
    keys = set(map(tuple, rows[BEDPE].astype(str).to_numpy()))
    return [tuple(map(str, r)) in keys for r in a[BEDPE].itertuples(index=False)], text


five = [k for k, (_, a, b, _, _) in enumerate(CASES) if a[1] == a[3] == b[1] == b[3] == 5]
j5, text5 = juicer_matched(A.loc[five].reset_index(drop=True), B.loc[five].reset_index(drop=True), 'five')
ours5 = matched_mask(A.loc[five].reset_index(drop=True), B.loc[five].reset_index(drop=True))
assert list(ours5) == j5, (list(ours5), j5, text5)
j_all, text_all = juicer_matched(A, B, 'all')
assert list(matched_mask(A, B, 10_000)) == j_all, (list(matched_mask(A, B, 10_000)), j_all, text_all)
print('Juicer compare 10 kb on the 5 kb cases:', sum(j5), 'of', len(j5), 'matched; ours the same')
print('Juicer compare 10 kb on every case:', sum(j_all), 'of', len(j_all), '; match_tolerance_bp=10000 the same')

# the rows: loop_retention of B on the fixed set A, by the sum rule and by the 10 kb override
calls = {'B': str(DATA / 'b.bedpe')}
for name, over, want in (('sum', {}, want_sum), ('fixed', {'match_tolerance_bp': 10_000}, want_10)):
    res = job(root / name, 'loop_retention.py', {'calls': calls, 'loops': str(DATA / 'a.bedpe')},
              parameters('loop_retention', **over))
    status = pd.read_csv(res['tables']['status'], sep='\t')
    assert list(status.retained) == [(k, k) in want for k in range(len(A))], (name, list(status.retained))
    summary = pd.read_csv(res['tables']['summary'], sep='\t').iloc[0]
    assert summary.n_retained == len(want) and summary.n_calls_in_fixed == len(want), (name, summary)
    if not over:
        chosen = res['facts']['choices']['match_tolerance_bp']['chosen']
        assert list(chosen) == ['sum of anchor widths (anchors 5,000, 25,000 bp; tolerance 10,000-50,000 bp)'], chosen
        assert res['facts']['match']['tolerance_bp'] is None
    else:
        assert 'choices' not in res['facts'] and res['facts']['match']['tolerance_bp'] == 10_000

# the set read against itself (loop_match/same_condition): the fixed set is A1's own calls, so A1's row is empty; A2,
# A1's condition, gives the floor of B's row (its own share), as the mean over the other A samples
groups = [{'label': 'A1', 'group': 'A', 'path': str(DATA / 'a.bedpe')},
          {'label': 'A2', 'group': 'A', 'path': str(DATA / 'b.bedpe')},
          {'label': 'B1', 'group': 'B', 'path': str(DATA / 'b.bedpe')}]
res = job(root / 'same', 'loop_retention.py', {'calls': groups, 'loops': str(DATA / 'a.bedpe')},
          parameters('loop_retention'))
summary = pd.read_csv(res['tables']['summary'], sep='\t').set_index('sample')
assert summary.frac_retained.isna()['A1'] and summary.frac_retained['A2'] == len(want_sum) / len(A), summary
assert summary.frac_retained_same_condition['B1'] == summary.frac_retained['A2'], summary
assert (summary.set_condition == 'A').all() and res['facts']['set_from'] == 'A1', (summary, res['facts'])
# the set's sample named by where its table came from (sources), its calls made again (another table): its row stays,
# the floor is still the other samples of its condition
redrawn = [{'label': 'A1', 'group': 'A', 'path': str(DATA / 'b.bedpe')}, *groups[1:]]
res = job(root / 'redrawn', 'loop_retention.py', {'calls': redrawn, 'loops': str(DATA / 'a.bedpe')},
          parameters('loop_retention'), sources={'loops': {'measure': 'loop_calls', 'label': 'A1'}})
again = pd.read_csv(res['tables']['summary'], sep='\t').set_index('sample')
assert again.frac_retained.notna()['A1'] and res['facts']['set_from'] == 'A1', (again, res['facts'])
assert again.frac_retained_same_condition['B1'] == again.frac_retained['A2'], again
# two samples' calls alike and no source: which one selected the set is not known, no floor is made up
alike = [{'label': 'A1', 'group': 'A', 'path': str(DATA / 'a.bedpe')},
         {'label': 'A2', 'group': 'A', 'path': str(DATA / 'a.bedpe')}, groups[2]]
res = job(root / 'alike', 'loop_retention.py', {'calls': alike, 'loops': str(DATA / 'a.bedpe')},
          parameters('loop_retention'))
assert 'set_from' not in res['facts'] and 'frac_retained_same_condition' not in pd.read_csv(
    res['tables']['summary'], sep='\t'), res['facts']
# given as {name: path}: a name that is a registered sample takes its condition (the job's input_groups), so the
# same floor; a name that is none carries no condition, and the floor says how to get it
named_calls = {'A1': str(DATA / 'a.bedpe'), 'A2': str(DATA / 'b.bedpe'), 'B1': str(DATA / 'b.bedpe')}
res = job(root / 'named-groups', 'loop_retention.py', {'calls': named_calls, 'loops': str(DATA / 'a.bedpe')},
          parameters('loop_retention'), input_groups={'calls': {'A1': 'A', 'A2': 'A', 'B1': 'B'}})
named = pd.read_csv(res['tables']['summary'], sep='\t').set_index('sample')
assert named.frac_retained_same_condition['B1'] == summary.frac_retained_same_condition['B1'], named
res = job(root / 'named', 'loop_retention.py', {'calls': named_calls, 'loops': str(DATA / 'a.bedpe')},
          parameters('loop_retention'))
named = pd.read_csv(res['tables']['summary'], sep='\t').set_index('sample')
assert 'names no registered sample' in named.frac_retained_same_condition_why_empty['B1'], named
print('loop matching ok:', len(want_sum), 'pairs by the sum of the anchor widths,', len(want_10), 'within 10 kb;',
      'the set read against itself: its own row empty, the floor from its condition\'s other samples')
