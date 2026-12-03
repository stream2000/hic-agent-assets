"""The compartment queries' decision page records (_compartments.py: axis_records, switching_records,
segregation_records, others_records). The A/B axis fork: each branch names its conclusion (direction, strength
change), so branches that reach other conclusions are never agree. The other axis whose compared maps correlate more
where they take different vectors (verdict 'other') is a validity gate of E1 and an open fork; E1 that compares the
more alike vectors in every map settles a fork whose conclusion moves (status settled, chosen E1, why) and agrees where
it does not; maps that differ leave it open. A condition whose E1 no longer follows the reference (e1_concordance kappa
gate) reads no switches and no axis fork. Other conditions are placed against the reference one by one, no series.
The libraries of one unit are named as the ruler. Stubbed steps, no maps."""
import csv
import importlib.util
import sys
from pathlib import Path

from hicrun import page as hicpage

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cc', here.parent / 'queries' / '_compartments.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

REF, COND = 'ctrl', 'ko'
CHROMS = [f'chr{i}' for i in range(1, 9)]


def write(path, rows):
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    return str(path)


class Job:
    def __init__(self, tables):
        self.tables, self.notes, self.facts = tables, [], {}


class Result:
    def __init__(self, tables, rows=(), problems=()):
        self.jobs = {'group': Job(tables)}
        self._rows, self.problems = list(rows), list(problems)

    def values(self):
        return self._rows


class Compared:
    def __init__(self, effect, p=0.03, ci=None):
        self.rows = [{'contrast': f'{COND} vs {REF}', 'primary': 'True', 'test': 'rank_sum', 'n_reference': 4,
                      'n_condition': 4, 'effect': effect, 'p': p, 'p_floor': 0.0286,
                      **({'ci_low': ci[0], 'ci_high': ci[1]} if ci else {})}]


class S:
    def __init__(self, name, cond=COND):
        self.name, self.condition, self.unit, self.pair_with = name, cond, name, None


def concordance(name, ab, ba, n=1000, match=(), pairs=None, problems=()):
    """A concordance step: condition means of E1 on 2n bins (n A, n B on the reference) with `ab` A->B and `ba` B->A
    switches dealt over eight chromosomes in turn; by_sample rows with the r where the compared maps take different
    vectors (`match`: (sample, r on this axis's other vector, r on E1 there))."""
    bins = []
    for i in range(2 * n):
        a = 1.0 if i < n else -1.0
        b = -a if (i < ab) or (n <= i < n + ba) else a
        bins.append({'chrom': CHROMS[i % 8], 'start': i, 'end': i + 1, f'mean_E1_{REF}': a, f'mean_E1_{COND}': b})
    rows = [{'sample': s, 'condition': COND, 'regions_other_vector': 2, 'regions_compared': 40, 'r_other_vector': r,
             'r_other_vector_E1': r1, 'switched_other_vector': 0.1, 'switched_other_vector_E1': 0.4,
             'mean_r_to_reference': 0.9, 'kappa_to_reference': 0.8, 'mean_switched_to_reference': 0.1}
            for s, r, r1 in match] or [{'sample': 'ko0', 'condition': COND, 'regions_other_vector': 0, 'regions_compared': 40,
                                        'mean_r_to_reference': 0.9, 'kappa_to_reference': 0.8,
                                        'mean_switched_to_reference': 0.1}]
    tables = {'consensus_bins': write(root / f'{name}_bins.tsv', bins)}
    if pairs:
        tables['pairs'] = write(root / f'{name}_pairs.tsv', pairs)
    return Result(tables, rows, problems)


def state(main, axis, n_cond=3, collapsed=(), others=()):
    cond_s = [S(f'ko{i}') for i in range(n_cond)]
    return dict(ref=REF, cond=COND, others=list(others), axis='genes', conc=main, conc_axis=axis, ok=cond_s,
                ref_s=[S('c0', REF)], cond_s=cond_s, collapsed=list(collapsed), at_chance=[], e1_axis=Result({}))


# the direction: chromosome draws only; the binomial is described beside it
spread = lambda ab, ba: {c: [ab // 8 + (i < ab % 8), ba // 8 + (i < ba % 8)] for i, c in enumerate(CHROMS)}
assert cc.side(5, 2, spread(5, 2)) == 'A->B more' and cc.hicresult.binomial_p(5, 2) > 0.4
assert cc.side(60, 23, {'chr1': [60, 2], **{c: [0, 3] for c in CHROMS[1:]}}) == 'no direction'
assert 'binomial p' in cc.dir_text(60, 20, spread(60, 20)) and 'bins as independent' in cc.dir_text(60, 20, spread(60, 20))

strength = ('strength_own', 'strength_own_axis')
comparisons = {'strength_own': Compared(-0.5, ci=(-0.7, -0.3)), 'strength_own_axis': Compared(-0.45, ci=(-0.6, -0.3))}

# 1. the other axis compares one pattern where the maps take different vectors: E1 fails there (validity gate), open
s = state(concordance('m1', 60, 20), concordance('a1', 60, 20, match=[('ko0', 0.909, -0.004)]))
fork, gate = cc.axis_records(s, comparisons, 's', strength)
assert fork['status'] == 'open' and gate is not None and gate['kind'] == 'validity', (fork, gate)
assert '{F:axis}' in gate['text'] and 'r -0.004' in gate['text'] and 'r 0.909' in gate['text'], gate
assert cc.OFF_GENE_AXIS in [tuple(r) for r in fork['reads']] and cc.OTHER_VECTOR in [tuple(r) for r in fork['reads']]
assert any(f.startswith('anchor:') for f in fork['facts']), fork['facts']
assert any('r there higher on the gene axis than on E1 in 1 of 1' in f for f in fork['facts']), fork['facts']
assert [b['name'] for b in fork['branches']] == ['E1 (axis used)', 'gene axis'], fork['branches']
assert all(b['conclusion'] for b in fork['branches']), fork['branches']
text = hicpage.page('query', 'q', 'ko vs ctrl', [gate], [], 'd', [hicpage.reading('a', '1', section='s')], [fork], [])
assert text.splitlines()[0] == '# query q: 1 problem, 1 open fork (F1 in Result)', text

# 2. E1 compares the more alike vectors in every map and the other axis moves the direction: settled on E1, with why
s = state(concordance('m2', 300, 100), concordance('a2', 100, 101, match=[('ko0', 0.2, 0.95)]))
fork, gate = cc.axis_records(s, comparisons, 's', strength)
assert fork['status'] == 'settled' and fork['chosen'] == 'E1 (axis used)' and gate is None, fork
assert 'orthogonal' in fork['why'] and 'no direction' in fork['why'], fork['why']
text = hicpage.page('query', 'q', 'ko vs ctrl', [], [], 'd', [hicpage.reading('a', '1', section='s')], [fork], [])
assert hicpage.SETTLED_HEAD in text and hicpage.AGREE_HEAD not in text and 'open fork' not in text.splitlines()[0]
#    the same conclusion on both axes: agree
s = state(concordance('m3', 300, 100), concordance('a3', 290, 101, match=[('ko0', 0.2, 0.95)]))
fork, _ = cc.axis_records(s, comparisons, 's', strength)
assert fork['status'] == 'agree' and len({b['conclusion'] for b in fork['branches']}) == 1, fork

# 3. maps that differ (no verdict): open, though the conclusions agree
s = state(concordance('m4', 300, 100), concordance('a4', 290, 101, match=[('ko0', 0.9, 0.5), ('ko1', 0.4, 0.8)]))
fork, gate = cc.axis_records(s, comparisons, 's', strength)
assert fork['status'] == 'open' and gate is None, fork

# 4. no map on another vector: the same direction and a strength inside the E1 interval agree; the other-axis strength
#    outside it, or another direction, is no agree
s = state(concordance('m5', 300, 100), concordance('a5', 290, 101))
assert cc.axis_records(s, comparisons, 's', strength)[0]['status'] == 'agree'
fork, _ = cc.axis_records(s, {**comparisons, 'strength_own_axis': Compared(-0.1, ci=(-0.2, 0.0))}, 's', strength)
assert fork['status'] == 'open', fork
s = state(concordance('m6', 300, 100), concordance('a6', 200, 201))
fork, _ = cc.axis_records(s, comparisons, 's', strength)
assert fork['status'] == 'open' and {b['conclusion'].split(',')[0] for b in fork['branches']} == {'A->B more',
                                                                                                   'no direction'}, fork

# 5. collapse: E1 of every condition sample no longer follows the reference (kappa gate): no axis fork, no switches
gated = [{'kind': 'validity', 'object': cc.COLLAPSED, 'measure': 'e1_concordance', 'items': ['ko0']}]
main = concordance('m7', 450, 450, problems=gated)
s = state(main, concordance('a7', 450, 450), n_cond=1, collapsed=cc._items(main, cc.COLLAPSED))
fork, gate = cc.axis_records(s, comparisons, 's', strength)
assert fork is None and gate['object'] == cc.COLLAPSED and gate['measure'] == 'e1_concordance', gate
assert set(gate['reads']) == {cc.OFF_GENE_AXIS, cc.OTHER_VECTOR}, gate
R, sec = cc.switching_records(s, [], {}, fixed=Compared(-0.6))
labels = [r['label'] for r in R]
assert labels[0] == 'switching not read' and 'A stay A / B stay B' not in labels, labels
assert any(l.startswith('saddle strength on the fixed ctrl classes') for l in labels), labels

# 5b. every condition sample switches at chance on split halves: no switch direction on either axis
s = state(concordance('m11', 300, 100), concordance('a11', 290, 101), n_cond=1)
s['at_chance'] = ['ko0']
fork, gate = cc.axis_records(s, {}, 's')
assert fork is None and gate['object'] == cc.AT_CHANCE and gate['items'] == ['ko0'], gate
fork, _ = cc.axis_records(s, comparisons, 's', strength)
assert fork['changes'] == 'own-class strength' and all('/' not in b['value'] for b in fork['branches']), fork

# 6. switching: retention by starting class first; the ruler of libraries of one unit named
pairs = [{'sample_a': 'c0', 'sample_b': 'c1', 'condition_a': REF, 'condition_b': REF, 'same_unit': 'True',
          'pearson': 0.806, 'median_chrom_pearson': 0.894, 'frac_switched': 0.144, 'same_stratum': 'True'},
         {'sample_a': 'c0', 'sample_b': 'ko0', 'condition_a': REF, 'condition_b': COND, 'same_unit': 'False',
          'pearson': 0.7, 'median_chrom_pearson': 0.8, 'frac_switched': 0.2, 'same_stratum': 'True'}]
s = state(concordance('m8', 60, 20, pairs=pairs), concordance('a8', 60, 20))
R, sec = cc.switching_records(s, [], {})
labels = [r['label'] for r in R]
assert labels[0] == 'A stay A / B stay B' and labels[1] == 'switched, all bins', labels
ruler = next(r for r in R if r['label'].startswith('libraries of one unit'))
assert 'c0 vs c1: r 0.806 (median per chromosome 0.894), 14.4% switched' in ruler['value'], ruler
assert any('above the libraries of one unit' in r['against'] for r in R), R

# 7. other conditions: one row each against the reference, no order, no arrow
main = concordance('m9', 60, 20)
main._rows += [{'sample': 'o0', 'condition': 'other', 'mean_r_to_reference': 0.7, 'kappa_to_reference': 0.5,
                'mean_switched_to_reference': 0.2}]
R, sec = cc.others_records(state(main, concordance('a9', 60, 20), others=['other']))
assert len(R) == 1 and R[0]['label'] == 'other' and '->' not in R[0]['value'] and 'no order' in sec, R
assert 'series' not in Path(cc.__file__).read_text()

# 8. segregation: the class set and statistic fork is agree only where every branch reaches one conclusion
rows = [{'sample': f'{c}{i}', 'condition': c, 'unit': f'{c}{i}'} for c in (REF, COND) for i in range(4)]
seg = {'strength_own': Compared(-0.5, ci=(-0.7, -0.3)), 'strength_pooled': Compared(-0.4, ci=(-0.6, -0.2)),
       'segregation_pooled': Compared(-0.2, ci=(-0.3, -0.1))}
s = state(concordance('m10', 60, 20), concordance('a10', 60, 20))
R, F, sec, cols = cc.segregation_records(s, rows, seg, {})
cs = next(f for f in F if f['key'] == 'segregation:class set')
assert cs['status'] == 'agree', cs
assert sec == 'segregation (ko minus ctrl)' and cols[sec] == ('ko minus ctrl', 'p'), (sec, cols)
assert [r['label'] for r in R][:2] == ['saddle strength, own E1 classes (each map its layout)',
                                       'saddle strength, pooled-map classes (same regions in every map)'], R
R, F, sec, cols = cc.segregation_records(s, rows, {**seg, 'segregation_pooled': Compared(0.3, ci=(0.1, 0.5))}, {})
assert next(f for f in F if f['key'] == 'segregation:class set')['status'] == 'open'
#    equal depth: the own-class strength redone at equal depth where drawn
R, F, sec, cols = cc.segregation_records(s, rows, {**seg, 'strength_own_equal_depth': Compared(0.02, ci=(-0.1, 0.1))},
                                         {}, draws=1, ratio=107.0)
assert any('equal depth (depth ratio 107x)' in r['label'] for r in R), [r['label'] for r in R]
depth = next(f for f in F if f['key'] == 'segregation:depth')
assert depth['status'] == 'settled' and depth['chosen'] == 'equal depth' and '107x' in depth['why'], depth
assert cc.draws_of({}, 107.0) == 1 and cc.draws_of({}, 2.0) == 0 and cc.draws_of({'depth_draws': 0}, 107.0) == 0
print('ok')
