"""compartment_comparison's result answer block (the top of REPORT.md and the query's run log entry): switching is read
as retention by starting class with the replicate-consistent switch beside it, segregation on classes no condition
chose, and a qualifier sits in the part it qualifies when readings disagree by sign (a fixed class set, a class-pair
block under the two class tracks). The readings are stubbed: this checks the block, the measures have their own checks."""
import csv
import importlib.util
import sys
from pathlib import Path

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cc', here.parent / 'queries' / 'compartment_comparison.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

REF, COND = 'normal', 'tumour'


def write(path, rows):
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    return path


class Job:
    def __init__(self, tables):
        self.tables, self.notes, self.facts = tables, [], {}


class Result:
    def __init__(self, tables):
        self.jobs = {'group': Job(tables)}

    def table(self, name):
        return self.jobs['group'].tables[name]


class Compared:
    def __init__(self, effect, p=0.03, ci=None):
        self.rows = [{'contrast': f'{COND} vs {REF}', 'primary': 'True', 'test': 'rank_sum', 'n_reference': 4,
                      'n_condition': 4, 'p_counts': 'registered units', 'effect': effect, 'p': p, 'p_floor': 0.0286,
                      **({'ci_low': ci[0], 'ci_high': ci[1]} if ci else {})}]


switches = write(root / 'switches.tsv', [
    {'condition': COND, 'n_start_A': 1000, 'A_retained': 0.8, 'A_to_B': 0.05, 'A_to_mixed': 0.15, 'n_start_B': 900,
     'B_retained': 0.7, 'B_to_A': 0.1, 'B_to_mixed': 0.2, 'consistent_bins': 1500, 'switched_consistent': 0.09,
     'mixed_share_reference': 0.1, 'mixed_share_condition': 0.2}])
blocks = write(root / 'blocks.tsv', [
    {'scope': 'genome', 'classes_from': REF, 'block': 'AA', 'mean_log2fc': -0.1},
    {'scope': 'genome', 'classes_from': REF, 'block': 'AB', 'mean_log2fc': 0.2},
    {'scope': 'genome', 'classes_from': COND, 'block': 'AA', 'mean_log2fc': 0.05},
    {'scope': 'genome', 'classes_from': COND, 'block': 'AB', 'mean_log2fc': 0.15},
    {'scope': 'chr1', 'classes_from': COND, 'block': 'AA', 'mean_log2fc': 9}])
pairs = write(root / 'pairs.tsv', [
    {'sample_a': 'normal0', 'sample_b': 'tumour0', 'condition_a': REF, 'condition_b': COND, 'same_unit': 'False',
     'median_chrom_pearson': 0.932},
    {'sample_a': 'normal0', 'sample_b': 'normal1', 'condition_a': REF, 'condition_b': REF, 'same_unit': 'False',
     'median_chrom_pearson': 0.97}])
results = {'concordance': Result({'consensus_switches': switches, 'pairs': pairs}),
           'contact_change': Result({'blocks': blocks})}
rows = [{'sample': f'{c}{i}', 'condition': c, 'unit': f'u{i}'} for c in (REF, COND) for i in range(4)]
comparisons = {'segregation_pooled': Compared(-0.2), 'strength_own': Compared(-0.5), 'strength_pooled': Compared(-0.4),
               'segregation': Compared(-0.3), 'chr_seg_cond_classes': Compared(0.1), 'r_to_ref_samples': Compared(-0.02)}
params = {'split_half': 'auto'}
gene_axis = {'has_genes': False, 'result': None}
block = '\n'.join(cc._answer(params, results, rows, comparisons, REF, COND, gene_axis, [], []))
print(block)

assert block.startswith('## For your answer')
assert 'Design: normal 4 and tumour 4 units (n counts registered units); rank_sum, smallest p 0.0286' in block
conc = block.split('**concordance**')[1].split('**strength**')[0]
# the switches every sample shows answer another question: a subset whose rule tightens with the number of samples,
# (retention by starting class is the main reading's, not repeated here; the shares of bins whose samples disagree
# are not printed: no answer used them)
assert 'Another question, the switches every sample shows (all samples of both conditions share the sign' in conc, conc
assert '9.0% of 1,500 bins' in conc and 'stay A' not in conc, conc
assert 'bins whose samples disagree' not in conc, conc
# track similarity leads with the per-chromosome E1 correlation (the papers' statistic); the mean r beside it
assert 'Track similarity: E1 correlation per chromosome' in conc and 'tumour vs normal: normal0/tumour0 0.932' in conc
assert conc.index('0.932') < conc.index('Beside it, the mean r of E1 with the normal samples')
strength = block.split('**strength**')[1].split('**fixed_set**')[0]
# own E1 and the pooled-map classes answer two questions, one main row each (class_set=both); the contact
# ratio is another statistic on the pooled classes, beside them
assert 'Main reading, each map on its own layout' in strength and 'Main reading, the same regions in every sample' in strength
assert strength.index('(strength_own)') < strength.index('(strength_pooled)') < strength.index('(segregation_pooled)')
assert 'not robust' not in strength and 'give both' not in strength                  # all three agree in sign
# class_set=pooled makes that row the main reading; the own-E1 row is still given (no reading is hidden)
pooled = '\n'.join(cc._answer({**params, 'class_set': 'pooled'}, results, rows, comparisons, REF, COND, gene_axis, [], []))
pooled = pooled.split('**strength**')[1].split('**fixed_set**')[0]
assert pooled.index('Main reading, the same regions in every sample') < pooled.index('The other question (class_set=own)'), pooled
fixed = block.split('**fixed_set**')[1].split('**class_contacts**')[0]
assert 'The sign depends on the class set' in fixed and 'class contact ratio (AA+BB)/2AB, tumour classes (chr_seg_cond_classes) +0.1' in fixed
contacts = block.split('**class_contacts**')[1]
assert 'The direction of AA differs between the two class tracks' in contacts and '+9' not in contacts
assert 'not robust' not in block                                   # no label we cannot infer
# the readings that differ here change statistic and class set at once (A/B contact ratio on two sets agree; the class
# contact ratio on the condition classes is the one of the other sign): said so, and a problem
assert 'The sign depends on the class set and statistic at once' in fixed, fixed
forks = []
cc._answer(params, results, rows, comparisons, REF, COND, gene_axis, [], [], forks=forks)
assert [f['object'] for f in forks] == ['total change by class set and statistic'], forks
assert 'class_set' in forks[0]['action'] and 'pooled-map reading' not in fixed
# one statistic on two class sets with opposite signs: the class-set fork; saddle strength on the reference and the
# pooled-map classes
flip = {**comparisons, 'chr_seg_cond_classes': Compared(-0.1), 'strength_baseline': Compared(0.3)}
forks = []
fx = '\n'.join(cc._answer(params, results, rows, flip, REF, COND, gene_axis, [], [], forks=forks))
fx = fx.split('**fixed_set**')[1].split('**class_contacts**')[0]
assert 'The sign depends on the class set and on the statistic (signs differ, no spread):' in fx, fx
assert 'Give the reading on the class set the question asks for (class_set)' in fx
assert [f['object'] for f in forks] == ['total change by class set and statistic'], forks
assert 'One statistic on two class sets: saddle strength.' in forks[0]['text'], forks[0]
# no flip anywhere: no fork problem
same_sign = {k: Compared(-abs(v.rows[0]['effect']) or -0.1) for k, v in comparisons.items()}
forks = []
cc._answer(params, results, rows, same_sign, REF, COND, gene_axis, [], [], forks=forks)
assert forks == [], forks
# A17: on the pooled-map classes saddle strength and the A/B contact ratio differ in sign: a fork of the statistic
forks = []
st = '\n'.join(cc._answer(params, results, rows, {**same_sign, 'segregation_pooled': Compared(0.2)}, REF, COND,
                          gene_axis, [], [], forks=forks)).split('**strength**')[1].split('**fixed_set**')[0]
assert 'on pooled-map classes the readings differ in sign (strength_pooled -0.4 against segregation_pooled +0.2)' in st, st
assert 'strength by statistic (pooled-map classes)' in [f['object'] for f in forks], forks
# own E1 against the pooled-map classes alone: two questions (class_set), no statistic fork
forks = []
st = '\n'.join(cc._answer(params, results, rows, {**same_sign, 'strength_own': Compared(0.5)}, REF, COND, gene_axis,
                          [], [], forks=forks)).split('**strength**')[1].split('**fixed_set**')[0]
assert 'own E1 and pooled-map classes answer two questions (class_set)' in st and 'fork of the statistic' not in st, st
assert not [f for f in forks if f['object'].startswith('strength by statistic')], forks
# A16: own-class strength on E1 and on the gene axis with opposite signs: a problem
forks = []
cc._answer(params, results, rows, {**same_sign, 'strength_own_gene_axis': Compared(0.3)}, REF, COND, gene_axis, [], [],
           forks=forks)
assert [f['object'] for f in forks] == ['strength by axis'], forks
forks = []
cc._answer(params, results, rows, {**same_sign, 'strength_own_gene_axis': Compared(-0.3)}, REF, COND, gene_axis, [], [],
           forks=forks)
assert forks == [], forks
# a sign turn is a fork only where the core's admission takes it (hicresult.admit('sign')): two
# readings whose intervals both hold 0 are no fork, and the line says so; both apart with opposite signs is one
forks = []
ax = '\n'.join(cc._answer(params, results, rows, {**same_sign, 'strength_own': Compared(-0.5, ci=(-0.9, 0.1)),
                                                 'strength_own_gene_axis': Compared(0.3, ci=(-0.2, 0.8))},
                          REF, COND, gene_axis, [], [], forks=forks))
assert not [f for f in forks if f['object'] == 'strength by axis'], forks
assert 'no value of the other sign is apart from 0' in ax.split('**strength**')[1].split('**fixed_set**')[0], ax
forks = []
cc._answer(params, results, rows, {**same_sign, 'strength_own': Compared(-0.5, ci=(-0.9, -0.1)),
                                   'strength_own_gene_axis': Compared(0.3, ci=(0.1, 0.8))}, REF, COND, gene_axis, [], [],
           forks=forks)
f = [f for f in forks if f['object'] == 'strength by axis']
assert f and f[0]['fork']['kinds'] == [('opposite signs', 1, 1, 'readings')], forks
# a statistic fork where one reading holds 0 and the other gives no spread is no fork either
forks = []
st = '\n'.join(cc._answer(params, results, rows, {**same_sign, 'segregation_pooled': Compared(0.2, ci=(-0.1, 0.5))},
                          REF, COND, gene_axis, [], [], forks=forks)).split('**strength**')[1].split('**fixed_set**')[0]
assert not [f for f in forks if f['object'].startswith('strength by statistic')], forks
assert 'on pooled-map classes the readings differ in sign' in st and 'no value of the other sign is apart' in st, st

# an other condition placed against the three r ranges on the track similarity statistic, no undefined word
opairs = write(root / 'opairs.tsv', [
    {'sample_a': a, 'sample_b': b, 'condition_a': ca, 'condition_b': cb, 'same_unit': 'False', 'median_chrom_pearson': v}
    for a, b, ca, cb, v in (('normal0', 'normal1', REF, REF, 0.98), ('normal0', 'tumour0', REF, COND, 0.93),
                            ('normal1', 'tumour0', REF, COND, 0.90), ('tumour0', 'tumour1', COND, COND, 0.85),
                            ('tumour0', 'tumour2', COND, COND, 0.88),
                            ('lineA0', 'normal0', 'lineA', REF, 0.70), ('lineA0', 'normal1', 'lineA', REF, 0.72),
                            ('lineB0', 'normal0', 'lineB', REF, 0.86), ('lineB0', 'normal1', 'lineB', REF, 0.87),
                            ('lineB0', 'tumour0', 'lineB', COND, 0.80))])
line = cc._conditions_r_line(Result({'pairs': opairs}), REF, COND, ['lineA', 'lineB'])
assert 'lineA 0.700 to 0.720 (2 pairs): below every range of normal and tumour samples' in line, line
assert 'lineB 0.860 to 0.870 (2 pairs): below within normal, tumour vs normal; overlapping within tumour (with tumour 0.800)' in line, line
assert 'ranges within normal 0.980, tumour vs normal 0.900 to 0.930, within tumour 0.850 to 0.880' in line, line
assert 'far below' not in line and 'No threshold with a source' in line
assert cc._conditions_r_line(Result({'pairs': opairs}), REF, COND, []) == ''

# each condition sample against the reference range of its own stratum; the range of every stratum together beside it
# where the count differs (one stratum sits higher: a sample below its own range is inside the whole one)
prow_s = [{'sample': n, 'condition': c, 'stratum': st, 'strength_pooled': v}
          for n, c, st, v in (('n1', REF, '1', 4.2), ('n2', REF, '1', 4.7), ('n3', REF, '2', 4.6), ('n4', REF, '2', 4.7),
                              ('t1', COND, '1', 3.2), ('t2', COND, '1', 4.66), ('t3', COND, '2', 4.3), ('t4', COND, '2', 3.0))]
line = cc._placement_line(prow_s, REF, COND, ['strength_pooled', 'strength_own'])
assert 'of its own registered stratum' in line and 'strength_pooled 3 of 4 below, 1 within, 0 above' in line, line
assert 'stratum 1: 1 of 2 below the range 4.2 to 4.7; stratum 2: 2 of 2 below the range 4.6 to 4.7' in line, line
assert 'against every normal sample together 2 below and 0 above (range 4.2 to 4.7)' in line, line
assert 'strength_own' not in line
flat = cc._placement_line([dict(r, stratum='') for r in prow_s], REF, COND, ['strength_pooled'])
assert 'strength_pooled 2 of 4 below, 2 within, 0 above.' in flat and 'stratum' not in flat, flat

# three or more conditions: the pairs of conditions from most to least alike (median over their sample pairs)
line = cc._alike_line(Result({'pairs': opairs}), [REF, COND, 'lineA', 'lineB'])
assert ('most alike first: normal and tumour 0.915 (2 pairs); normal and lineB 0.865 (2 pairs); tumour and lineB 0.800; '
        'normal and lineA 0.710 (2 pairs).') in line, line
assert 'strata' not in line
assert cc._alike_line(Result({'pairs': opairs}), [REF, COND]) == ''

# the ruler, one clause of the switching main reading: the compared pairs (within one stratum here) against two
# libraries of one unit of the reference (no condition between them): yes when every pair switches more, no when none
# does, partly between; the condition's libraries beside it when they answer otherwise
upairs = write(root / 'upairs.tsv', [
    {'sample_a': a, 'sample_b': b, 'condition_a': ca, 'condition_b': cb, 'same_unit': u, 'same_stratum': st,
     'median_chrom_pearson': v, 'frac_switched': f}
    for a, b, ca, cb, u, st, v, f in (('normalN', 'normalD', REF, REF, 'True', 'False', 0.894, 0.144),
                                      ('tumourN', 'tumourD', COND, COND, 'True', 'False', 0.961, 0.08),
                                      ('normalN', 'tumourN', REF, COND, 'False', 'True', 0.93, 0.17),
                                      ('normalD', 'tumourD', REF, COND, 'False', 'True', 0.95, 0.11),
                                      ('normalN', 'tumourD', REF, COND, 'False', 'False', 0.87, 0.2))])
names = ['normalN', 'normalD', 'tumourN', 'tumourD']
groups = cc._r_groups({'concordance': Result({'pairs': upairs})}, REF, COND, names, col='frac_switched')
sw = cc._beyond_libraries(groups, REF, COND)
assert sw.startswith('tumour vs normal, one stratum pairs 11.0%, 17.0%; switch more than two libraries of one normal '
                     'unit (no condition between them, only their library or method; 14.4%): partly (1 of 2 pairs above '
                     'it); against the tumour libraries of one unit (8.0%): yes (2 of 2 pairs above it)'), sw
assert 'against the tumour' not in cc._beyond_libraries(
    {k: v for k, v in groups.items() if k != f'libraries of one unit, {COND}'}, REF, COND)
assert cc._beyond_libraries({k: v for k, v in groups.items() if not k.startswith('libraries')}, REF, COND) == ''
# a pair of one unit across the conditions (one donor) is a registered pair, not two libraries with no condition
# between them: its own group, and the ruler reads it before the pairs within one stratum
ppairs = write(root / 'ppairs.tsv', [
    {'sample_a': a, 'sample_b': b, 'condition_a': ca, 'condition_b': cb, 'same_unit': 'True', 'frac_switched': v}
    for a, b, ca, cb, v in (('normalA', 'tumourA', REF, COND, 0.05), ('normalA', 'normalA2', REF, REF, 0.10))])
pg = cc._r_groups({'concordance': Result({'pairs': ppairs})}, REF, COND, ['normalA', 'tumourA', 'normalA2'],
                  col='frac_switched')
assert [x[0] for x in pg['libraries of one unit']] == [0.10] and [x[0] for x in pg['tumour vs normal, one unit']] == [0.05], pg
assert 'tumour vs normal, one unit pairs 5.0%; switch more than' in cc._beyond_libraries(pg, REF, COND)
# in the block: the ruler sits in the switching main reading only; the track similarity sentence has no ruler (its
# answer forked by whose libraries were the ruler and no answer used it), and the count of cross-strata pairs beside
# the mean r is printed there
urows = [{'sample': n, 'condition': REF if n.startswith('normal') else COND, 'unit': n[:-1] + '0',
          'n_ref_other_stratum': 1, 'n_ref_compared': 2} for n in names]
ublock = '\n'.join(cc._answer(params, {**results, 'concordance': Result({'consensus_switches': switches, 'pairs': upairs})},
                               urows, comparisons, REF, COND, gene_axis, [], []))
sim = next(x for x in ublock.splitlines() if x.startswith('- Track similarity'))
assert 'On the r per pair' not in sim and 'less alike than' not in ublock, sim
assert 'those across registered strata' in sim, sim

# a series of conditions with one split map each: the split switching between every pair of the other conditions too
class Split:
    def __init__(self, halves):
        self.jobs = {n: Job({'halves': write(root / f'halves_{n}.tsv', [
            {'chrom': 'c', 'start': i, 'E1_half1': a, 'E1_half2': b} for i, (a, b) in enumerate(h)])})
            for n, h in halves.items()}
        self._rows = {n: {'sample': n, 'sign_agreement': 1, 'heldout_strength': 1, 'insample_strength': 1}
                      for n in halves}

    def values(self):
        return self._rows.values()


Sample = __import__('types').SimpleNamespace
stage = {'s0': [(1, 1)] * 4, 's1': [(1, 1)] * 3 + [(-1, -1)], 's2': [(1, 1)] * 2 + [(-1, -1)] * 2,
         's3': [(-1, -1)] * 4}
ok = [Sample(name=n, condition=n.upper(), unit=n) for n in stage]
lines, srows, _ = cc._split_readings(Split(stage), ok, 'S0', 'S1', ['S2', 'S3'], root)
assert [(r['reference_condition'], r['condition']) for r in srows] == [
    ('S0', 'S1'), ('S0', 'S2'), ('S0', 'S3'), ('S1', 'S2'), ('S1', 'S3'), ('S2', 'S3')], srows
other = [x for x in lines if x.startswith('Between the other conditions')]
assert other and 'every pair' in other[0] and 'S2 vs S1 25.0% of bins switch the same way on both halves' in other[0], lines
assert 'most switches: S3 vs S1' in other[0], other
noise = '\n'.join(cc._answer(params, results, rows, comparisons, 'S0', 'S1', gene_axis, srows, [], ['S2', 'S3']))
assert '- Between the other conditions' in noise.split('**noise_floor**')[1], noise
from hicrun.result import problem
assert cc.split_problems(problem, srows, [], 'S1') == []
two = cc._split_readings(Split({k: stage[k] for k in ('s0', 's1')}), ok[:2], 'S0', 'S1', [], root)[1]
assert len(two) == 1 and two[0]['reference_condition'] == 'S0'

# the gene-axis tracks gave a condition sample another vector than a reference sample: one line with the regions,
# the r of the two axes and the switches on them and on E1 of both; none when every map took one vector
gene_by = write(root / 'gene_by_sample.tsv', [
    {'sample': 'tumour0', 'group': COND, 'regions_compared': 41, 'regions_other_vector': 22, 'r_other_vector': -0.019,
     'switched_other_vector': 0.512, 'r_other_vector_E1': 0.941, 'switched_other_vector_E1': 0.112},
    {'sample': 'normal0', 'group': REF, 'regions_compared': 41, 'regions_other_vector': 0, 'r_other_vector': '',
     'switched_other_vector': '', 'r_other_vector_E1': '', 'switched_other_vector_E1': ''}])
vm = cc._vector_match_lines({'result': Result({'by_sample': gene_by})}, REF, COND)
assert len(vm) == 1 and 'tumour0 22 of 41 regions, r of the two axes there -0.019, switched 51.2% (E1 of both: r 0.941, 11.2%)' in vm[0], vm
assert 'normal0' not in vm[0]
none = write(root / 'gene_by_none.tsv', [{'sample': 'tumour0', 'group': COND, 'regions_compared': 41, 'regions_other_vector': 0}])
assert cc._vector_match_lines({'result': Result({'by_sample': none})}, REF, COND) == []
assert cc._vector_match_lines({'result': None}, REF, COND) == []
assert 'Not run: switch counts with the vector that follows gene density best (genes=' in block
assert 'one map a side' not in conc                    # no split warning: no line beside the counts

# one map a side and a map's own sign noise as large as the switching: a problem of the query (Problems, before the
# answer), not a line of the answer block; the noise_floor part still gives the halves
from hicrun.result import problem
split_rows = [{'condition': COND, 'sample_condition': 'tumour0', 'sample_reference': 'normal0',
               'switched_both_halves': 0.01, 'disagreement_ref': 0.05, 'disagreement_cond': 0.3}]
warn = ['tumour0 vs normal0: tumour0\'s two halves disagree in sign on 30.0% of bins, as many as the two maps do']
block = '\n'.join(cc._answer(params, results, rows, comparisons, REF, COND, gene_axis, split_rows, warn))
conc = block.split('**concordance**')[1].split('**noise_floor**')[0]
assert 'one map a side' not in conc, conc
assert '30.0% of bins' in block.split('**noise_floor**')[1]
found = cc.split_problems(problem, split_rows, warn, COND)
assert len(found) == 1 and found[0]['kind'] == 'validity' and found[0]['n'] == 1 and found[0]['of'] == 1, found
assert 'one map a side' in found[0]['text'] and '30.0% of bins' in found[0]['text'] and found[0]['items'] == ['tumour0 vs normal0']
assert cc.split_problems(problem, split_rows, [], COND) == []                        # no split warning: no problem
assert cc.split_problems(problem, split_rows, warn, 'other') == []                   # a warning of another contrast
# two contrasts with the noise: the text names both, not the first and '+1 more'
two = split_rows + [dict(split_rows[0], sample_condition='tumour1', sample_reference='normal1')]
warn2 = warn + ['tumour1 vs normal1: tumour1\'s two halves disagree in sign on 25.0% of bins, as many as the two maps do']
found = cc.split_problems(problem, two, warn2, COND)
assert '30.0% of bins' in found[0]['text'] and '25.0% of bins' in found[0]['text'] and 'more' not in found[0]['text'], found

# a pair whose strength change turns sign with the class set, and an other condition whose place against the
# reference range turns with it: a row in fixed_set and a problem each (the total effect agrees in sign)
vals = {'normal0': (2.0, 2.0, 2.4), 'tumour0': (2.55, 2.03, 1.9),       # (own, pooled, reference classes)
        'normal1': (2.2, 2.1, 2.5), 'tumour1': (1.8, 1.7, 1.9), 'line0': (3.0, 1.5, 1.4)}
prow = [{'sample': n, 'condition': n.rstrip('0123456789').replace('line', 'cell line'), 'unit': f'P{n[-1]}' if n[0] != 'l' else n,
         'pair_with': {'tumour0': 'normal0', 'tumour1': 'normal1'}.get(n, ''),
         'strength_own': v[0], 'strength_pooled': v[1], 'strength_baseline': v[2], 'r_with_baseline': r}
        for (n, v), r in zip(vals.items(), (0.99, 0.93, 0.98, 0.91, 0.59))]
lines, facts = cc.class_set_rows(prow, REF, COND, ['cell line'])
text = '\n'.join(lines)
# every pair is listed (up to 8), the turning ones named first, with no interval per pair said
assert '1 of 2 pairs change sign with the class set (P0; signs differ, no spread): P0 +0.55 / +0.03 / -0.5; P1 -0.4 / -0.4 / -0.6' in text, text
assert 'Each pair is one map a side: no interval per pair' in text
assert 'Placement depends on the class set: cell line above the normal range under own E1' in text, text
assert 'below the normal range under pooled-map classes' in text
found = cc.class_set_problems(problem, facts, REF, COND)
assert [f['object'] for f in found] == ['registered pairs by class set', 'placement of cell line by class set'], found
assert found[0]['n'] == 1 and found[0]['of'] == 2 and found[0]['items'] == ['P0'] and 'class_set' in found[0]['action']
assert 'Every pair, tumour minus its paired normal: P0 +0.55 / +0.03 / -0.5; P1 -0.4 / -0.4 / -0.6' in found[0]['text'], found[0]
# A15: the placement problem carries the values and the range, as the Result line does
assert 'above the normal range under own E1 (3 against 2 to 2.2)' in found[1]['text'], found[1]
# more than 8 pairs: the turning ones and the two nearest 0, the rest counted
many = [('P0', [0.5, -0.1, 0.2])] + [(f'P{i}', [-0.1 * i, -0.1 * i, -0.1 * i]) for i in range(1, 12)]
shown, more = cc._pairs_shown(many, many[:1])
assert [lab for lab, _ in shown] == ['P0', 'P1', 'P2'] and more == 9, (shown, more)
fit = cc._fit_line(prow, REF, COND, ['cell line'])[0]
assert 'cell line 0.590' in fit and 'agrees with these classes less than every normal and tumour sample' in fit, fit
# above the range under one class set and within it under another is no turn (opposite sides only)
within = [dict(r, strength_pooled=2.05, strength_baseline=2.45) if r['sample'] == 'line0' else r for r in prow]
assert 'places' not in cc.class_set_rows(within, REF, COND, ['cell line'])[1]
same = [dict(r, strength_own=r['strength_pooled'], strength_baseline=r['strength_pooled'] + 0.2) for r in prow]
assert cc.class_set_problems(problem, cc.class_set_rows(same, REF, COND, ['cell line'])[1], REF, COND) == []
assert '0 of 2 pairs change sign with the class set: P0 +0.03 / +0.03 / +0.03; P1 -0.4' in '\n'.join(cc.class_set_rows(same, REF, COND, [])[0])

# the chromosomes a question compares are read apart. Homolog contigs of contig_base are parts of
# their own with a design problem; a sex chromosome beside autosomes is a part, with a problem where it leans the other way
base = {'chrXmat': 'chrX', 'chrXpat': 'chrX'}
parts, homologs = cc._parts(['chr1', 'chr2', 'chrXmat', 'chrXpat'], base)
assert parts == [('autosomes', ['chr1', 'chr2']), ('chrXmat', ['chrXmat']), ('chrXpat', ['chrXpat'])] and homologs == {'chrX': ['chrXmat', 'chrXpat']}
assert cc._parts(['chr1', 'chr2'], base) == ([], {})                      # autosomes alone: nothing to set apart
assert cc._parts(['chrX'], {}) == ([], {})                                # one sex chromosome alone: nothing either
assert cc._parts(['chr1', 'chrX'], {})[0] == [('autosomes', ['chr1']), ('chrX', ['chrX'])]
by_chrom = write(root / 'by_chrom.tsv', [
    {'sample_a': 'normal0', 'sample_b': 'tumour0', 'chrom': c, 'pearson': r} for c, r in
    (('chr1', 0.95), ('chr2', 0.93), ('chrXmat', 0.657), ('chrXpat', 0.884))])
pres = {'concordance': Result({'consensus_switches': switches, 'pairs': pairs, 'by_chrom': by_chrom}),
        'contact_change': Result({'blocks': blocks})}
per_chrom = {'values': {'strength_pooled': {c: {REF: [a], COND: [b]} for c, a, b in
                                            (('chr1', 2.0, 1.9), ('chr2', 2.1, 2.0), ('chrXmat', 1.2, 0.9), ('chrXpat', 2.4, 2.4))}}}
sw = [{'condition': COND, '_blocks': {'chr1': [30, 10], 'chr2': [25, 12], 'chrXmat': [2, 40], 'chrXpat': [3, 3]}}]
ptext = '\n'.join(cc._parts_lines(pres, sw, per_chrom, parts, homologs, REF, COND))
assert ptext.startswith('**parts**: the chromosomes the question may set against each other, read apart (chrXmat and chrXpat are the copies of chrX')
assert '- chrXmat: switches A->B 2 / B->A 40 (B->A more on this one chromosome' in ptext, ptext
assert 'saddle strength on the pooled-map classes normal 1.2, tumour 0.9 (-0.3); E1 r tumour vs normal 0.657' in ptext, ptext
assert '- chrXpat:' in ptext and 'E1 r tumour vs normal 0.884' in ptext
found = cc.parts_problems(problem, pres, sw, per_chrom, parts, homologs, REF, COND)
assert [f['kind'] for f in found] == ['design'] and found[0]['items'] == ['chrXmat', 'chrXpat'], found
assert 'the median r of E1 over chromosomes' in found[0]['text']
# a sex chromosome whose switches lean against 19 autosomes that switch A->B
auto = {f'chr{i}': [70, 30] for i in range(1, 20)}
sp, sh = cc._parts([*auto, 'chrX'], {})
found = cc.parts_problems(problem, pres, [{'condition': COND, '_blocks': {**auto, 'chrX': [10, 90]}}], {}, sp, sh, REF, COND)
assert [f['object'] for f in found] == ['sex chromosomes in the compartment change'] and 'chrX A->B 10 against B->A 90' in found[0]['text'], found
assert cc.parts_problems(problem, pres, [{'condition': COND, '_blocks': {**auto, 'chrX': [70, 30]}}], {}, sp, sh, REF, COND) == []
# strength: every autosome falls (-0.3 to -0.1); chrX rises beyond them is a problem, chrX within their range is none
strength = lambda x: {'values': {'strength_pooled': {**{c: {REF: [2.0], COND: [2.0 - 0.1 - 0.01 * i]} for i, c in enumerate(auto)},
                                                     'chrX': {REF: [2.0], COND: [2.0 + x]}}}}
found = cc.parts_problems(problem, pres, [], strength(0.5), sp, sh, REF, COND)
assert len(found) == 1 and 'chrX normal 2, tumour 2.5 (+0.5), outside the autosomes' in found[0]['text'], found
assert cc.parts_problems(problem, pres, [], strength(-0.15), sp, sh, REF, COND) == []
# A11: the split problem says the fractions cannot be told from the noise, not that they are no change
found = cc.split_problems(problem, split_rows, warn, COND)
assert 'cannot be told from the sign noise of one map' in found[0]['means'] and 'not a' not in found[0]['means'], found
assert 'beside those fractions' in found[0]['action']

print('ok')

# the gene-axis track is written only when its content changes, so a second call with the same eigenvectors
# leaves the file (and its time) as it was and the e1_concordance jobs that read it are reused
class S:
    def __init__(self, name):
        self.name, self.condition, self.unit, self.pair_with = name, REF, name, None


class E1Job:
    def __init__(self):
        self.facts = {'regions': [{'region': 'chr1', 'chrom': 'chr1', 'chosen': 'E1', cc.GENE_BEST: 'E2',
                                   cc.GENE_RHOS: {'E1': 0.1, 'E2': -0.6}}]}


class E1:
    def __init__(self, path):
        self.path, self.jobs = path, {'s1': E1Job()}

    def tables(self):
        return {'s1': self.path}


class Refuse:
    class MeasureError(ValueError):
        pass

    def measure(self, *a, **kw):
        raise self.MeasureError('stub')


track = write(root / 'e1_s1.tsv', [{'chrom': 'chr1', 'start': i * 10, 'end': i * 10 + 10, 'E1': 0.5 - i,
                                    'E2_raw': 0.2 * i} for i in range(4)])
axis_folder = root / 'axis'
axis_folder.mkdir()
info = cc._gene_axis(Refuse(), None, E1(track), [S('s1')], None, REF, axis_folder)
written = axis_folder / 'gene_axis_tracks' / 's1.tsv'
assert info['swapped'] == {'s1': ['chr1 (E2)']}, info
first = written.stat().st_mtime_ns
import time
time.sleep(0.05)
cc._gene_axis(Refuse(), None, E1(track), [S('s1')], None, REF, axis_folder)
assert written.stat().st_mtime_ns == first, 'the same gene-axis track was written again'
assert [r['E1'] for r in csv.DictReader(written.open(), delimiter='\t')] == [repr(-0.2 * i) for i in range(4)]
print('ok')

# two registered pairs of one donor share the unit; each is named by unit and samples, a pair alone in
# its unit by the unit
keys = [k for k, _ in cc.CLASS_SETS]
row = lambda s, c, u, mate, v: {'sample': s, 'condition': c, 'unit': u, 'pair_with': mate, **{k: v for k in keys}}
pair_rows = [row('N415A', REF, '415', '', 1.0), row('T415A', COND, '415', 'N415A', 0.4),
             row('N415B', REF, '415', '', 1.0), row('T415B', COND, '415', 'N415B', 1.4),
             row('N7', REF, '7', '', 1.0), row('T7', COND, '7', 'N7', 0.9)]
labels = [lab for lab, _ in cc._pairs_by_class_set(pair_rows, REF, COND)]
assert labels == ['415 (T415A/N415A)', '415 (T415B/N415B)', '7'], labels
print('ok')

# a baseline track whose pooled map takes a vector GC does not follow in some region: a problem naming the
# region, the rho of each vector and the readings on that track; a track on the GC vector everywhere raises none
axes_off = write(root / 'axes_off.tsv', [
    {'region': 'chrXmat', 'chrom': 'chrXmat', 'start': 0, 'end': 100, 'chosen': 'E1', 'gc_rho_E1': 0.03,
     'gc_rho_E2': 0.66, 'gc_rho_E3': 0.15, 'best_gc_vector': 'E2'},
    {'region': 'chrXpat', 'chrom': 'chrXpat', 'start': 0, 'end': 100, 'chosen': 'E1', 'gc_rho_E1': 0.63,
     'gc_rho_E2': 0.04, 'gc_rho_E3': 0.18, 'best_gc_vector': 'E1'}])
axes_on = write(root / 'axes_on.tsv', [
    {'region': 'chrXmat', 'chrom': 'chrXmat', 'start': 0, 'end': 100, 'chosen': 'E1', 'gc_rho_E1': 0.6,
     'gc_rho_E2': 0.04, 'gc_rho_E3': 0.06, 'best_gc_vector': 'E1'}])
found = cc.baseline_axis_problems(problem, {'baseline_pooled': Result({'axes': axes_off}),
                                            'baseline_reference': Result({'axes': axes_on}),
                                            'baseline_condition': Result({'axes': axes_on})}, REF, COND)
assert len(found) == 1 and found[0]['object'] == 'pooled baseline track off the GC axis', found
assert found[0]['items'] == ['chrXmat'] and found[0]['n'] == 1, found[0]
assert 'chrXmat: E1 used, E2 follows GC best (rho with GC E1 +0.03, E2 +0.66, E3 +0.15)' in found[0]['text'], found[0]
assert 'strength_pooled, segregation_pooled' in found[0]['text'] and 'axis=gc' in found[0]['action'], found[0]
assert cc.baseline_axis_problems(problem, {'baseline_pooled': Result({'axes': axes_on})}, REF, COND) == []
print('ok')

# the class-pair change on the reference classes read as pixel means of every classed bin and as
# the saddle corners' mean O/E; a block whose sign differs between them is a fork of the summary, with both values
corners = {**comparisons, 'corner_AA': Compared(0.05, p=0.2), 'corner_BB': Compared(0.02), 'corner_AB': Compared(0.1)}
forks = []
cb = '\n'.join(cc._answer(params, results, rows, corners, REF, COND, gene_axis, [], [], forks=forks))
cb = cb.split('**class_contacts**')[1]
assert 'At the saddle corners of the normal classes' in cb and 'AA +0.05, p 0.2' in cb, cb
assert 'The direction of AA differs between every classed bin and the saddle corners' in cb, cb
fork = [f for f in forks if f['object'] == 'class contacts by summary']
assert len(fork) == 1 and fork[0]['items'] == ['AA'] and 'every classed bin' in fork[0]['text'] and '-0.1' in fork[0]['text'], forks
forks = []
cb = '\n'.join(cc._answer(params, results, rows, {**corners, 'corner_AA': Compared(-0.05)}, REF, COND, gene_axis, [], [],
                          forks=forks)).split('**class_contacts**')[1]
assert 'differs between every classed bin' not in cb and not [f for f in forks if f['object'] == 'class contacts by summary']
print('ok')


# the switching on the condition means is the main reading, read against each sample's switching beside the
# reference samples' own (the criterion on these data, in the line under it); the switches every sample shows answer
# another question
bins = []
for c in range(1, 7):
    for i in range(100):
        a = 1.0 if i < 50 else -1.0
        b = -a if (i < 10 or i == 50) else a
        bins.append({'chrom': f'chr{c}', 'start': i * 100000, 'end': (i + 1) * 100000,
                     f'mean_E1_{REF}': a, f'mean_E1_{COND}': b})
cbins = write(root / 'consensus_bins.tsv', bins)
strength_rows = write(root / 'switching_by_strength.tsv', [
    {'condition': COND, 'quintile': 1, 'bins': 100, 'switched_mean_sign': 0.2, 'mixed_share_either': 0.5},
    {'condition': COND, 'quintile': 5, 'bins': 100, 'switched_mean_sign': 0.01, 'mixed_share_either': 0.02}])
zero_row = {'condition': COND, 'n_start_A': 0, 'A_retained': '', 'A_to_B': 0, 'A_to_mixed': '', 'n_start_B': 0,
            'B_retained': '', 'B_to_A': 0, 'B_to_mixed': '', 'consistent_bins': 0, 'switched_consistent': 0,
            'mixed_share_reference': 0.9, 'mixed_share_condition': 0.9, 'n_samples_reference': 7,
            'n_samples_condition': 7, 'n_mean_A_to_B': 60, 'n_mean_B_to_A': 6, 'switched_mean_sign_all': 0.11}


def section(row, rows=rows, comparisons=comparisons):
    table = write(root / 'switches_many.tsv', [row])
    res = {**results, 'concordance': Result({'consensus_switches': table, 'pairs': pairs, 'consensus_bins': cbins,
                                             'switching_by_strength': strength_rows})}
    text = '\n'.join(cc._answer(params, res, rows, comparisons, REF, COND, gene_axis, [], []))
    return text.split('**concordance**')[1].split('**strength**')[0]


# the per-sample reading against the reference samples of other units is the criterion, right under the main reading,
# with the reference samples among themselves (their own variation) and compare's test; the direction likewise
per = [{**r, 'switched_to_ref_samples': (0.10 if r['condition'] == COND else 0.05) + 0.001 * k,
        'direction_to_ref_samples': (0.04 if r['condition'] == COND else 0.0) + 0.001 * k}
       for k, r in enumerate(rows)]
tested = {**comparisons, 'switched_to_ref_samples': Compared(0.05, p=0.03),
          'direction_to_ref_samples': Compared(0.04, p=0.03)}
conc = section(zero_row, per, tested)
print(conc)
# the main reading is the retention by starting class: what stays and what switches, from A and from B
assert conc.index('Main reading, the retention of each starting class (answer with A and B apart') < conc.index(
    'On these data, the criterion')
assert 'of the 300 bins A on the normal mean, 80.0% stay A (60, 20.0%, have a B tumour mean)' in conc, conc
assert 'of the 300 B, 98.0% stay B (6, 2.0%, have an A mean); together 66 of 600 bins (11.0%) switch. On the condition means' in conc, conc
assert 'the normal samples among themselves median 5.2%' in conc, conc
assert 'bins whose samples disagree' not in conc, conc
assert 'more switching between the conditions than among the normal samples' in conc, conc
assert 'A->B beyond the samples\' own variation' in conc, conc
assert conc.index('On these data, the criterion') < conc.index('Another question, the switches every sample shows')
assert '(all 7 + 7 samples share the sign' in conc, conc
assert 'weakest fifth' in conc and 'strongest' in conc
# the share of the switched bins the weakest fifth holds: 100 x 0.2 of 100 x 0.2 + 100 x 0.01
assert 'the weakest fifth holds 95.2% of the switched bins' in conc, conc
# with the criterion there is no fact line on readings without one
assert 'The larger switching direction differs' not in conc, conc
# the ruler sits in the main reading's sentence: the compared pairs against two libraries of one unit, yes / no / partly
res = {**results, 'concordance': Result({'consensus_switches': write(root / 'switches_u.tsv', [zero_row]), 'pairs': upairs,
                                         'consensus_bins': cbins})}
main = next(x for x in '\n'.join(cc._answer(params, res, urows, comparisons, REF, COND, gene_axis, [], [])).splitlines()
            if x.startswith('- Main reading, the retention'))
assert main.endswith('Per pair of samples (pairs.tsv frac_switched): tumour vs normal, one stratum pairs 11.0%, 17.0%; '
                     'switch more than two libraries of one normal unit (no condition between them, only their library '
                     'or method; 14.4%): partly (1 of 2 pairs above it); against the tumour libraries of one unit (8.0%): '
                     'yes (2 of 2 pairs above it).'), main

# the label exchange within registered units (e1_concordance label_exchange.tsv) under the criterion: what it asks; where
# the criterion and the exchange give different evidence, the line says the answer gives both and a problem forks
xrow = {'condition': COND, 'reference_condition': REF, 'units_exchanged': 6, 'units': 'a,b,c,d,e,f', 'labelings': 64,
        'exact': 'True', 'bins': 25091, 'switched_share': 0.0359, 'null_median_share': 0.022, 'p_share': 0.03125,
        'direction': -0.0003, 'null_median_direction': 0.0, 'p_direction': 0.9, 'smallest_p': 0.015625}
xres = {**results, 'concordance': Result({'consensus_switches': write(root / 'switches_x.tsv', [zero_row]), 'pairs': pairs,
                                          'consensus_bins': cbins, 'label_exchange': write(root / 'exchange.tsv', [xrow])})}
calm = {**tested, 'switched_to_ref_samples': Compared(0.003, p=0.344)}
xconc = '\n'.join(cc._answer(params, xres, per, calm, REF, COND, gene_axis, [], []))
xline = next(x for x in xconc.splitlines() if x.startswith('- Beside the criterion, exchanging'))
assert xconc.index('On these data, the criterion') < xconc.index('- Beside the criterion, exchanging'), xconc
assert ('within the 6 registered units with samples in both (all 64 labelings; label_exchange.tsv): the condition means '
        'switch in 3.6% of bins against a median 2.2% under exchanged labels, p 0.0312') in xline, xline
assert 'Here the two give different evidence (criterion p 0.344, exchange p 0.0312): the answer gives both' in xline, xline
found = cc.exchange_problems(problem, xres, calm, REF, COND)
assert len(found) == 1 and found[0]['kind'] == 'depends on choice' and 'p 0.0312' in found[0]['text'], found
assert cc.exchange_problems(problem, xres, tested, REF, COND) == []          # both under 0.05: one evidence, no fork
assert 'give different evidence' not in next(
    x for x in '\n'.join(cc._answer(params, xres, per, tested, REF, COND, gene_axis, [], [])).splitlines()
    if x.startswith('- Beside the criterion'))
assert '- Beside the criterion' not in conc                                    # no label_exchange table: no line

# no difference beyond the samples' own variation says so
conc = section(zero_row, per, {**tested, 'switched_to_ref_samples': Compared(0.001, p=0.6),
                               'direction_to_ref_samples': Compared(0.0, p=0.9)})
assert 'no more switching between the conditions than among the normal samples' in conc, conc
assert 'no direction beyond the samples\' own variation' in conc, conc

# without per-sample values (one sample a condition) the direction has its fact line over the readings
conc = section(zero_row)
assert 'On these data, the criterion' not in conc, conc
assert 'The larger switching direction differs by what makes a bin A or B in a condition' in conc, conc
assert 'condition means A->B 60 / B->A 6 (A->B more' in conc, conc
print('ok')
