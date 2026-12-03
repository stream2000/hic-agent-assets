"""The compartment queries' decision page records (_compartments.py: no_switch_gate, structure_reading,
structure_report, switching_records, segregation_records, others_records). No second axis is run: the regions where
the compared maps' axes are different structures (e1_concordance other_structure) are left out of every count and
named in one reading; a map's own axis that is no checkerboard is listed in REPORT.md from axes.tsv. A condition whose
E1 no longer follows the reference (e1_concordance kappa gate), or whose every sample switches at chance on split
halves, reads no switches (one validity gate). Other conditions are placed against the reference one by one, no
series. The libraries of one unit are named as the ruler. Stubbed steps, no maps."""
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


def concordance(name, ab, ba, n=1000, structure=(), left=0, pairs=None, problems=()):
    """A concordance step: condition means of E1 on 2n bins (n A, n B on the reference) with `ab` A->B and `ba` B->A
    switches dealt over eight chromosomes in turn; by_sample rows with the regions where the compared maps' axes are
    different structures (`structure`: (sample, names)), and `left` bins left out of the condition comparison."""
    bins = []
    for i in range(2 * n):
        a = 1.0 if i < n else -1.0
        b = -a if (i < ab) or (n <= i < n + ba) else a
        bins.append({'chrom': CHROMS[i % 8], 'start': i, 'end': i + 1, f'mean_E1_{REF}': a, f'mean_E1_{COND}': b})
    base = {'condition': COND, 'regions_compared': 40, 'mean_r_to_reference': 0.9, 'kappa_to_reference': 0.8,
            'mean_switched_to_reference': 0.1}
    rows = [{'sample': x, **base, 'regions_other_structure': 1, 'regions_other_structure_names': names,
             'bins_other_structure': 300} for x, names in structure] or \
        [{'sample': 'ko0', **base, 'regions_other_structure': 0, 'regions_other_structure_names': '',
          'bins_other_structure': 0}]
    tables = {'consensus_bins': write(root / f'{name}_bins.tsv', bins),
              'consensus_switches': write(root / f'{name}_cs.tsv', [{'condition': COND, 'bins_left_out': left}])}
    if pairs:
        tables['pairs'] = write(root / f'{name}_pairs.tsv', pairs)
    return Result(tables, rows, problems)


def state(main, n_cond=3, collapsed=(), others=(), e1=None):
    cond_s = [S(f'ko{i}') for i in range(n_cond)]
    return dict(ref=REF, cond=COND, others=list(others), conc=main, ok=cond_s, ref_s=[S('c0', REF)], cond_s=cond_s,
                collapsed=list(collapsed), at_chance=[], e1=e1 or Result({}))


# the direction: chromosome draws only; the binomial is described beside it
spread = lambda ab, ba: {c: [ab // 8 + (i < ab % 8), ba // 8 + (i < ba % 8)] for i, c in enumerate(CHROMS)}
assert cc.side(5, 2, spread(5, 2)) == 'A->B more' and cc.hicresult.binomial_p(5, 2) > 0.4
assert cc.side(60, 23, {'chr1': [60, 2], **{c: [0, 3] for c in CHROMS[1:]}}) == 'no direction'
assert 'binomial p' in cc.dir_text(60, 20, spread(60, 20)) and 'bins as independent' in cc.dir_text(60, 20, spread(60, 20))

# 1. regions where the compared maps' axes are different structures: one reading, named, with the bins left out
s = state(concordance('m1', 60, 20, structure=[('ko0', 'ko0: chr10 against c0: a\'s axis follows b\'s E2 (r2 0.81)')],
                      left=618))
r = cc.structure_reading(s, 's')
assert r is not None and 'chr10 against c0' in r['value'] and '618 bins left out of ko vs ctrl' in r['against'], r
assert r['label'].startswith("regions where the compared maps' axes are different structures"), r
assert cc.structure_rows(s) and cc.no_switch_gate(s) is None
#    none: no reading
s = state(concordance('m2', 60, 20))
assert cc.structure_reading(s, 's') is None and cc.structure_rows(s) == []

# 2. REPORT.md: the different-structure regions per sample and each map's axes that are no checkerboard
axes = write(root / 'axes.tsv', [{'region': 'chr10_p', 'not_checkerboard': 'True', 'minority_share': 0.04,
                                  'axis_step_r2': 0.84},
                                 {'region': 'chr1_p', 'not_checkerboard': 'False', 'minority_share': 0.4,
                                  'axis_step_r2': 0.1}])
s = state(concordance('m3', 60, 20, structure=[('ko0', 'ko0: chr10 against c0: x')]), e1=Result({'axes': axes}))
text = '\n'.join(cc.structure_report(s))
assert '| ko0 | 1 | 40 | 300 | ko0: chr10 against c0: x |' in text, text
assert 'not a checkerboard (1): group chr10_p (minority share 4.0%, two-block fit 0.84)' in text, text
#    a map of another condition with such a region: named in REPORT.md (as the problem does), not in the reading
main = concordance('m5', 60, 20)
main._rows += [{'sample': 'o0', 'condition': 'other', 'regions_other_structure': 1, 'regions_compared': 40,
                'bins_other_structure': 50, 'regions_other_structure_names': 'o0: chr3 against c0: y'}]
s = state(main, others=['other'])
assert cc.structure_reading(s, 's') is None and '| o0 | 1 | 40 | 50 | o0: chr3 against c0: y |' in '\n'.join(cc.structure_report(s))
text = '\n'.join(cc.structure_report(state(concordance('m4', 60, 20))))
assert '| (none) |' in text and 'not a checkerboard (0): none' in text, text

# 3. no other axis is left anywhere in the queries
src = Path(cc.__file__).read_text()
assert 'axis_records' not in src and 'strength_own_axis' not in src and 'concordance_axis' not in src
assert all(m not in cc.SEGREGATION_METRICS for m in ('strength_own_axis',))

# 5. collapse: E1 of every condition sample no longer follows the reference (kappa gate): one gate, no switches
gated = [{'kind': 'validity', 'object': cc.COLLAPSED, 'measure': 'e1_concordance', 'items': ['ko0']}]
main = concordance('m7', 450, 450, problems=gated)
s = state(main, n_cond=1, collapsed=cc._items(main, cc.COLLAPSED))
gate = cc.no_switch_gate(s)
assert gate['object'] == cc.COLLAPSED and gate['measure'] == 'e1_concordance' and gate['kind'] == 'validity', gate
R, sec = cc.switching_records(s, [], {}, fixed=Compared(-0.6))
labels = [r['label'] for r in R]
assert labels[0] == 'switching not read' and 'A stay A / B stay B' not in labels, labels
assert any(l.startswith('saddle strength on the fixed ctrl classes') for l in labels), labels

# 5b. every condition sample switches at chance on split halves: one gate; a partial share is no gate
s = state(concordance('m11', 300, 100), n_cond=1)
s['at_chance'] = ['ko0']
gate = cc.no_switch_gate(s)
assert gate['object'] == cc.AT_CHANCE and gate['items'] == ['ko0'], gate
s = state(concordance('m12', 300, 100), n_cond=2)
s['at_chance'] = ['ko0']
assert cc.no_switch_gate(s) is None

# 6. switching: retention by starting class first; the ruler of libraries of one unit named
pairs = [{'sample_a': 'c0', 'sample_b': 'c1', 'condition_a': REF, 'condition_b': REF, 'same_unit': 'True',
          'pearson': 0.806, 'median_chrom_pearson': 0.894, 'frac_switched': 0.144, 'same_stratum': 'True'},
         {'sample_a': 'c0', 'sample_b': 'ko0', 'condition_a': REF, 'condition_b': COND, 'same_unit': 'False',
          'pearson': 0.7, 'median_chrom_pearson': 0.8, 'frac_switched': 0.2, 'same_stratum': 'True'}]
s = state(concordance('m8', 60, 20, pairs=pairs))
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
R, sec = cc.others_records(state(main, others=['other']))
assert len(R) == 1 and R[0]['label'] == 'other' and '->' not in R[0]['value'] and 'no order' in sec, R
assert 'series' not in Path(cc.__file__).read_text()

# 8. segregation: the class set and statistic fork is agree only where every branch reaches one conclusion
rows = [{'sample': f'{c}{i}', 'condition': c, 'unit': f'{c}{i}'} for c in (REF, COND) for i in range(4)]
seg = {'strength_own': Compared(-0.5, ci=(-0.7, -0.3)), 'strength_pooled': Compared(-0.4, ci=(-0.6, -0.2)),
       'segregation_pooled': Compared(-0.2, ci=(-0.3, -0.1))}
s = state(concordance('m10', 60, 20))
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
