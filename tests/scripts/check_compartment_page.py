"""The records the compartment queries give (_compartments.py: no_switch_gate, structure_reading, direction_records,
switching_records, segregation_records, others_records), on stubbed steps, no maps: which gates, readings and forks,
each reading's conclusion, each fork's status and whether the page opens it, and what the third column (basis) carries.
No wording or layout: the core tests the page. The regions where the compared maps' axes are different structures are
one reading whose basis gives the bins the comparison lost. The direction of every sign change and of the large changes
are declared as one fork, open where their two directions differ. A condition whose E1 no longer follows the
reference, or whose every sample switches at chance on split halves, reads no switches (one validity gate). Other
conditions stand against the reference one by one. The product strength's two sides moving opposite ways is a fact in
its basis, no fork; own E1 and held-out corners of opposite sign are a settled fork (held-out on its own evidence, else
no difference), no gate. In batches the strength rows carry each batch's change and the depth ratio each batch's; where
the registry orders the conditions, one row gives the steps (in each batch), the largest step and the trend; the class
contacts are each map's mean O/E by class pair, compared over units."""
import csv
import importlib.util
import math
import sys
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

from hicrun import page as hicpage
from hicrun.api import _input_tables
import numpy as np

from _fixture import BIN, RECIPES, SET, gc_table, job, page_of, parameters, result_table, toy
import yaml
from concordance import heldout_change, switch_direction

root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('cc', RECIPES.parent / 'queries' / '_compartments.py')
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


def direction_fields(bins, threshold=None):
    ref, cond, chrom = (np.array([r[k] for r in bins]) for k in (f'mean_E1_{REF}', f'mean_E1_{COND}', 'chrom'))
    flip = (ref > 0) != (cond > 0)
    counts = switch_direction(ref, flip, np.ones(len(ref), bool), chrom, 'mean')
    if threshold is not None:
        counts.update(switch_direction(ref, flip, np.abs(cond - ref) > threshold, chrom, 'large'))
    return counts


def concordance(name, ab, ba, n=1000, regions='', left=0, pairs=None, problems=()):
    """A concordance step: condition means of E1 on 2n bins (n A, n B on the reference) with `ab` A->B and `ba` B->A
    switches dealt over eight chromosomes in turn; `left` bins of `regions` left out of the condition comparison."""
    bins = []
    for i in range(2 * n):
        a = 1.0 if i < n else -1.0
        b = -a if (i < ab) or (n <= i < n + ba) else a
        bins.append({'chrom': CHROMS[i % 8], 'start': i, 'end': i + 1, f'mean_E1_{REF}': a, f'mean_E1_{COND}': b})
    base = {'condition': COND, 'regions_compared': 40, 'mean_r_to_reference': 0.9, 'kappa_to_reference': 0.8,
            'mean_switched_to_reference': 0.1}
    rows = [{'sample': 'ko0', **base}]
    tables = {'consensus_bins': write(root / f'{name}_bins.tsv', bins),
              'consensus_switches': write(root / f'{name}_cs.tsv', [{
                  'condition': COND, 'reference_condition': REF, 'bins_left_out': left, 'regions_left_out': regions,
                  'n_mean_A': n, 'n_mean_B': n, 'threshold_large': '', 'switched_consistent': (ab + ba) / (2 * n),
                  'n_start_A': n, 'n_start_B': n, 'A_retained': 1 - ab / n, 'B_retained': 1 - ba / n,
                  'A_to_mixed': 0, 'B_to_mixed': 0,
                  'consistent_bins': 2 * n, 'n_switched_consistent': ab + ba, **direction_fields(bins)}])}
    if pairs:
        tables['pairs'] = write(root / f'{name}_pairs.tsv', pairs)
    return Result(tables, rows, problems)


def state(main, n_cond=3, collapsed=(), others=(), e1=None):
    cond_s = [S(f'ko{i}') for i in range(n_cond)]
    return dict(ref=REF, cond=COND, others=list(others), conc=main, ok=cond_s, ref_s=[S('c0', REF)], cond_s=cond_s,
                collapsed=list(collapsed), at_chance=[], e1=e1 or Result({}))


# 1. regions where the compared maps' axes are different structures: one reading with the regions and the bins lost
s = state(concordance('m1', 60, 20, regions='chr10_p; chr10_q', left=618))
r = cc.structure_reading(s, 's')
assert r is not None and r['value'] == 'chr10_p; chr10_q' and '618' in r['basis'], r
assert cc.no_switch_gate(s) is None
#    none: no reading
assert cc.structure_reading(state(concordance('m2', 60, 20)), 's') is None

# 1b. the large changes beside every sign change: declared as one fork wherever there is a cut, opened by the page only
#     where the two directions differ. Many small A->B sign changes (delta 0.1) against fewer large B->A ones (delta
#     2), cut 0.5
def directions(name, big_ba):
    bins = []
    for i in range(1600):
        c = CHROMS[i % 8]
        if i < 800:
            a, b = 0.05, (-0.05 if i < 400 else 0.05)
        else:
            a, b = -1.0, (1.0 if i < 800 + big_ba else -1.0)
        bins.append({'chrom': c, 'start': i, 'end': i + 1, f'mean_E1_{REF}': a, f'mean_E1_{COND}': b})
    return Result({'consensus_bins': write(root / f'{name}_bins.tsv', bins),
                   'consensus_switches': write(root / f'{name}_cs.tsv', [{'condition': COND, 'reference_condition': REF, 'threshold_large': 0.5,
                       'threshold_large_sd_reference': 1.1, 'threshold_large_sd_delta': 3.0,
                       **direction_fields(bins, 0.5)}])})
R, F = cc.direction_records(state(directions('d1', 200)), 's')
page_of(R, F)
said = {r['key']: r['conclusion'] for r in R}
assert said == {'switching:direction': 'A->B more', 'switching:direction large': 'B->A more'}, said
assert [f['key'] for f in F] == ['fork:every sign change of the condition means, or the large changes'], F
assert F[0]['status'] == 'open' and F[0]['choose_by'], F
assert hicpage.opens(F[0], {r['key']: r for r in R})
R, F = cc.direction_records(state(directions('d2', 0)), 's')       # no large change: no direction there, not opened
said = {r['key']: r['conclusion'] for r in R}
assert said['switching:direction large'] == '' and len(F) == 1 and not hicpage.opens(F[0], {r['key']: r for r in R}), (R, F)

# 5. collapse: E1 of every condition sample no longer follows the reference (kappa gate): one gate, no switches
gated = [{'kind': 'validity', 'object': cc.COLLAPSED, 'measure': 'e1_concordance', 'items': ['ko0']}]
main = concordance('m7', 450, 450, problems=gated)
s = state(main, n_cond=1, collapsed=cc._items(main, cc.COLLAPSED))
gate = cc.no_switch_gate(s)
assert gate['object'] == cc.COLLAPSED and gate['measure'] == 'e1_concordance' and gate['kind'] == 'validity', gate
R, sec = cc.switching_records(s, [], {}, fixed=Compared(-0.6))
labels = [r['label'] for r in R]
assert 'switching not read' in labels and 'A stay A / B stay B' not in labels, labels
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
assert {'A stay A / B stay B', 'switched, all bins'} <= set(labels), labels
ruler = next(r for r in R if r['label'].startswith('libraries of one unit'))
assert 'c0 vs c1' in ruler['value'], ruler

# A mixed outcome counts against unanimous retention even if the condition mean keeps its sign.
tables = s['conc'].jobs['group'].tables
cs = cc._read(tables['consensus_switches'])[0]
cs.update(n_start_A=800, n_start_B=900, A_retained=0.75, B_retained=0.9, A_to_mixed=0.22, B_to_mixed=0.1,
          consistent_bins=1434, n_switched_consistent=24)
tables['consensus_switches'] = write(root / 'unanimous.tsv', [cs])
tables['pairs'] = write(root / 'lines.tsv', pairs + [
    dict(pairs[1], sample_b='c2', condition_b=REF, median_chrom_pearson=0.95),
    dict(pairs[1], sample_b='o0', condition_b='line', median_chrom_pearson=0.72),
    dict(pairs[1], sample_b='o1', condition_b='line', median_chrom_pearson=0.77)])
tables['by_chrom'] = write(root / 'pair_chrom.tsv', [
    dict(sample_a='c0', sample_b=b, chrom=c, pearson=v)
    for b, c, v in [('ko0', 'chr1', 0.9), ('ko0', 'chr2', -0.15), ('ko0', 'chr3', ''),
                    ('o0', 'chr2', -0.4), ('c2', 'chr1', -0.8)]])
R, _ = cc.switching_records(dict(s, others=['line']), [], {})
assert '94.0% of 1,000' in R[0]['value'] and 'mean E1' in R[0]['basis'], R[:2]
assert '75.0% of 800 (22.0% mixed)' in R[1]['value'] and '90.0% of 900' in R[1]['value'], R[:2]
assert any('24 of 1,434 bins' in r['value'] and 'excluding mixed' in r['basis'] for r in R)
line = next(r for r in R if r['label'].startswith('line E1'))
assert '0.720 to 0.770' in line['value'] and '0.950' in line['basis'] and '0.800' in line['basis'], line
chrom = next(r for r in R if 'lowest' in r['basis'])
assert 'lowest chr2 -0.150' in chrom['basis'] and chrom['value'] == 'chr2 -0.150, chr1 0.900', chrom

# 7. other conditions: one row each against the reference, no order, no arrow
main = concordance('m9', 60, 20)
main._rows += [{'sample': 'o0', 'condition': 'other', 'mean_r_to_reference': 0.7, 'kappa_to_reference': 0.5,
                'mean_switched_to_reference': 0.2}]
R, sec = cc.others_records(state(main, others=['other']))
assert len(R) == 1 and R[0]['label'] == 'other', R
assert 'saddle strength' not in R[0]['value'], R
#    with a segregation, each other condition carries the strength change compare already tested for it (own E1,
#    held out beside); the fixed reference classes when every compared E1 collapsed
both = Compared(0.4)
both.rows += [{**both.rows[0], 'contrast': f'other vs {REF}', 'effect': -0.25, 'p': 0.2}]
held = Compared(0.3)
held.rows += [{**held.rows[0], 'contrast': f'other vs {REF}', 'effect': -0.1, 'p': 0.5}]
R, _ = cc.others_records(state(main, others=['other']), {'strength_own': both, 'strength_heldout': held})
assert R[0]['value'].endswith('; saddle strength, own E1 classes -0.25 log2, p 0.2; own E1 held out -0.1 log2, p 0.5'), R
R, _ = cc.others_records(state(main, others=['other']), {'strength_own': both, 'strength_baseline': held})
assert 'own E1 classes -0.25' in R[0]['value'] and f'fixed {REF} classes -0.1' in R[0]['value'], R
R, _ = cc.others_records(state(main, others=['other'], collapsed=[f'ko{i}' for i in range(3)]),
                         {'strength_baseline': both})
assert R[0]['value'].endswith(f'; saddle strength, fixed {REF} classes -0.25 log2, p 0.2'), R
R, _ = cc.others_records(state(main, others=['other']), {'strength_own': Compared(0.4)})
assert 'saddle strength' not in R[0]['value'], R   # compared condition only: nothing to say of the other one

# 8. A product strength change adds its two log2 side changes (compare's beside readings of the product); A and B
#    moving opposite ways is a fact in the product row's basis, not a fork.
before = cc._corner.corner_product([4, 4, 4, 4, 4, 4])
after = cc._corner.corner_product([8, 4, 3, 4, 4, 4])
changes = [math.log2(y / x) for x, y in zip(before, after)]
assert changes[1] > 0 > changes[2] and math.isclose(changes[0], changes[1] + changes[2])
own = Compared(changes[0])
own.beside = dict(zip(cc.SIDES, map(Compared, changes[1:])))
seg = {'strength_own': own, 'strength_pooled': Compared(0.1), 'strength_heldout': Compared(0.2)}
rows = []
s = state(concordance('m10', 60, 20))
assert cc.side_effects(own, COND) == tuple(changes[1:])
R, F, sec, cols = cc.segregation_records(s, rows, seg, {})
strength = {r['key']: r for r in R if r['label'].startswith('saddle strength')}
assert set(strength) == {'segregation:own', 'segregation:pooled', 'segregation:heldout'}, strength
assert all(cc._signed(effect) in strength['segregation:own']['value'] for effect in changes), R
assert 'opposite' in strength['segregation:own']['basis'] and F == [], (strength, F)
assert 'of step strength_own' in strength['segregation:own']['table'], strength   # the row names its step
own.beside = {}
R, F, *_ = cc.segregation_records(s, rows, seg, {})
assert 'opposite' not in next(r for r in R if r['key'] == 'segregation:own')['basis'] and F == []
# the main strength's change by distance band, from the band comparisons compare ran beside it (across); the
# reference band (the all-distance one) is the row above, not repeated
own.across = {'band': {'ref': 'all', 'subs': {'all': Compared(0.9), '0-1Mb': Compared(-0.02, p=1),
                                              '1Mb-10Mb': Compared(0.52, p=0.333), '10Mb-': 'not compared'}}}
R, *_ = cc.segregation_records(s, rows, seg, {})
band = next(r for r in R if r['key'] == 'segregation:band')
assert band['value'] == '0-1Mb -0.02, 1Mb-10Mb +0.52' and band['basis'] == 'p 1 / p 0.333', band
assert 'strength_by_distance' in band['table'], band
del own.across
# with both class sets asked, the fixed reference classes' strength is on the page through the same row; a set whose
# strength moves the other way from the main one says so in its basis (the third column), not in a note
R, F, *_ = cc.segregation_records(s, rows, {**seg, 'strength_baseline': Compared(-0.3)}, {'class_set': 'both'})
strength = {r['key']: r for r in R if r['label'].startswith('saddle strength')}
assert set(strength) == {'segregation:own', 'segregation:pooled', 'segregation:reference', 'segregation:heldout'}
assert strength['segregation:reference']['basis'].endswith('opposite direction to own E1 classes'), strength
assert 'opposite' not in strength['segregation:pooled']['basis'] and not strength['segregation:reference']['note']
assert [r['key'] for r in R[:3]] == ['segregation:own', 'segregation:reference', 'segregation:pooled'], R
assert all('main:' not in r['label'] for r in R[:3])
page_of(R, F)
# 9. Explicit depth matching adds a reading beside full depth and keeps the comparison's cis ratio visible.
R, F, sec, cols = cc.segregation_records(s, rows, {**seg, 'strength_own_equal_depth': Compared(-0.02)},
                                         {}, draws=1, ratio=8.0)
assert any('equal depth' in r['label'] for r in R) and any('8×' in r['value'] for r in R), R
paired = [dict(sample='c0', condition=REF, strength_heldout=2, strength_heldout_equal_depth=1.8),
          dict(sample='ko0', condition=COND, strength_heldout=4, strength_heldout_equal_depth=1.2)]
R, *_ = cc.segregation_records(state(main, n_cond=1), paired,
                               {**seg, 'strength_heldout': Compared(1),
                                'strength_heldout_equal_depth': Compared(math.log2(1.2 / 1.8))}, {}, draws=1)
held = [r for r in R if (r.get('key') or '').startswith('segregation:heldout')]
assert len(held) == 2 and '2 → 4' in held[0]['value'] and '1.8 → 1.2' in held[1]['value'], held
assert held[0]['value'].startswith('+') and held[1]['value'].startswith('-'), held
ref_depths, cond_depths = [50, 100, 185], [110, 126, 260]
by_depth = {f'{c}{i}': {'cis_contacts': value} for c, depths in ((REF, ref_depths), (COND, cond_depths))
            for i, value in enumerate(depths)}
ratio = cc.depth_ratio(SimpleNamespace(depth=by_depth), [S(f'{REF}{i}', REF) for i in range(3)],
                       [S(f'{COND}{i}') for i in range(3)])
assert ratio == 1.26
R, *_ = cc.segregation_records(s, rows, seg, {}, ratio=ratio)
depth_read = next(r for r in R if r['value'] == '1.26×')
assert not depth_read.get('note')
# 9b. One map a condition in each batch: no test over units, and the row sets the change against compare's yardstick
#     (the difference between batches at the reference), so the change is not read without it.
one = Compared(0.196, p='')
one.yardstick = {f'{COND} vs {REF}': {'field': 'batch', 'spread': 0.491, 'larger': 0, 'of': 2}}
R, *_ = cc.segregation_records(s, rows, {'strength_own': one}, {})
row = next(r for r in R if r['label'].startswith('saddle strength'))
assert '0.491' in str(row) and 'batch' in str(row), row
one.yardstick = {}
assert '0.491' not in str(next(r for r in cc.segregation_records(s, rows, {'strength_own': one}, {})[0]
                               if r['label'].startswith('saddle strength'))), row

# 9c. Strata (batches): the main and held-out strength rows carry each batch's change and how many share the pooled
#     sign (compare's stratum rows); the depth ratio is given per batch too, each pair a stratified test reads
def batched(effect, each, field='batch'):
    c = Compared(effect, p=1)
    c.design = {'strata_field': field}
    c.rows += [{'contrast': f'{COND} vs {REF}', 'scope': f'stratum {k}', 'design': 'stratum', 'effect': v}
               for k, v in each.items()]
    return c


class B(S):
    def __init__(self, name, cond, batch):
        super().__init__(name, cond)
        self.batch = batch

    def stratum(self, field):
        return self.batch if field == 'batch' else ''


bs = [B('c_b1', REF, 'b1'), B('c_b2', REF, 'b2'), B('k_b1', COND, 'b1'), B('k_b2', COND, 'b2')]
depths = {'c_b1': {'cis_contacts': 100}, 'c_b2': {'cis_contacts': 800}, 'k_b1': {'cis_contacts': 150},
          'k_b2': {'cis_contacts': 1000}}
sb = dict(state(concordance('m12', 60, 20)), ref_s=bs[:2], cond_s=bs[2:], e1=SimpleNamespace(depth=depths))
own = batched(0.4, {'b1': -0.2, 'b2': 0.9})
R, *_ = cc.segregation_records(sb, rows, {'strength_own': own, 'strength_heldout': batched(0.5, {'b1': -0.1, 'b2': 0.8})},
                               {}, ratio=1.3)
got = {r['key']: r for r in R}
for key, each in (('segregation:own', ('-0.2', '+0.9')), ('segregation:heldout', ('-0.1', '+0.8'))):
    assert all(x in got[key]['value'] for x in (*each, 'b1', 'b2', '1 of 2')), got[key]
depth_read = next(r for r in R if r['value'].startswith('1.3×'))
assert '1.5×' in depth_read['value'] and '1.25×' in depth_read['value'], depth_read
# 9d. Conditions the registry orders: the strength every condition is read on (own E1) gives each step on one scale,
#     inside each batch, the largest step and the trend (compare's order reading), one row
own.order = {'field': 'stage_order', 'levels': [REF, COND, 'late'], 'strata_field': 'batch',
             'trend': {'test': 'Jonckheere-Terpstra over units within batch', 'p': 0.3, 'p_floor': 0.06,
                       'p_greater': 0.15, 'p_less': 0.95, 'p_floor_one_sided': 0.03, 'effect': 0.7},
             'steps': [{'step': f'{REF} to {COND}', 'effect': 0.4, 'by_stratum': {'b1': -0.2, 'b2': 0.9}},
                       {'step': f'{COND} to late', 'effect': 1.5, 'by_stratum': {'b1': 1.7, 'b2': 1.3}}],
             'largest': {'step': f'{COND} to late', 'strata': 2, 'of': 2}}
own.folder = root
baseline = batched(-0.3, {'b1': -0.4, 'b2': -0.2})
baseline.folder = root
baseline.order = dict(own.order, steps=[dict(own.order['steps'][0], effect=-0.3), own.order['steps'][1]])
R, *_ = cc.segregation_records(sb, rows, {'strength_own': own, 'strength_baseline': baseline}, {})
assert '-0.4' in R[1]['value'] and '-0.2' in R[1]['value'], R
assert '-0.3' in next(r for r in R if r['key'] == 'segregation:order_reference')['value'], R
order = next(r for r in R if r['key'] == 'segregation:order')
assert all(x in order['value'] for x in ('+0.4', '+1.5', '-0.2', '+1.7', '+0.9', '+1.3')), order
assert f'{COND} to late' in order['basis'] and '2 of 2' in order['basis'] and '0.15' in order['basis'], order
del own.order
assert not [r for r in cc.segregation_records(sb, rows, {'strength_own': own}, {})[0] if r['key'] == 'segregation:order']
# 9e. Class contacts by class pair: each map's mean O/E (values class_<block>_<side>), the two conditions' ranges and the
#     change compare tested over units, on the reference's classes and the condition's
oe = {'AA': ((1.112, 1.118), (1.131, 1.135)), 'BB': ((1.402, 1.406), (1.391, 1.395)), 'AB': ((0.712, 0.716), (0.722, 0.726))}
crow = [{'sample': f'{c}{i}', 'condition': c, **{f'class_{b}_ref': v[k][i] for b, v in oe.items()}}
        for k, c in enumerate((REF, COND)) for i in range(2)]
cmp_ = {f'class_{b}_ref': Compared(sum(v[1]) / 2 - sum(v[0]) / 2, p=0.333) for b, v in oe.items()}
R, *_ = cc.segregation_records(s, crow, {**seg, **cmp_}, {})
cls = next(r for r in R if r['label'].startswith(f'class contacts on {REF} classes'))
assert all(x in cls['value'] for x in ('1.112 to 1.118', '1.391 to 1.395', '0.712 to 0.716', '0.722 to 0.726')), cls
assert cls['basis'].count('p 0.333') == 3 and 'validity' not in cls['basis'], cls
assert not [r for r in R if r['label'].startswith(f'class contacts on {COND} classes')], R


# 9f. The fixed reference classes with each reference unit held out of the classes it is read on: the held-out change
#     is the second number of the fixed-classes reading where the two agree in sign; of opposite signs a validity gate,
#     the held-out direction on its own evidence (every unit beyond every other; one unit a side: the chromosome-block
#     interval of the change), else no difference
fixed = {**seg, 'strength_baseline': Compared(-0.3), cc.FIXED_HELD: Compared(-0.28, p=0.333)}
R, *_ = cc.segregation_records(s, rows, fixed, {'class_set': 'both'})
ref_row = next(r for r in R if r['key'] == 'segregation:reference')
assert '-0.28' in ref_row['value'] and '-0.3' in ref_row['value'], ref_row
R, *_ = cc.segregation_records(s, rows, fixed, {'class_set': 'reference'})
assert '-0.28' in next(r for r in R if r['key'] == 'segregation:reference')['value'], R
assert cc.held_out_gates(None, None, s, rows, {}, fixed, root, None) == []
turned = {**fixed, cc.FIXED_HELD: Compared(0.25, p=0.333)}
hs = dict(s, ok=[S('c0', REF), S('c1', REF), S('k0'), S('k1')])


def unit_rows(values):
    return [{'sample': n, 'condition': REF if n.startswith('c') else COND, 'unit': n, cc.FIXED_HELD: v}
            for n, v in values.items()]


G = cc.held_out_gates(None, None, hs, unit_rows({'c0': 4.0, 'c1': 4.2, 'k0': 4.5, 'k1': 4.6}), {}, turned, root, None)
assert len(G) == 1 and G[0]['kind'] == 'validity' and G[0]['items'] == [COND], G
assert 'held out up on its own evidence' in G[0]['text'], G
G = cc.held_out_gates(None, None, hs, unit_rows({'c0': 4.0, 'c1': 4.6, 'k0': 4.5, 'k1': 4.3}), {}, turned, root, None)
assert len(G) == 1 and 'no difference' in G[0]['text'], G
hs1 = dict(s, ok=[S('c0', REF), S('c1', REF), S('k0')])
by_chrom = {n: write(root / f'held_{n}.tsv', [{'chrom': c, 'strength_product': v} for c, v in zip(CHROMS, vals)])
            for n, vals in (('c0', [4] * 8), ('c1', [4.1] * 8), ('k0', [4.4] * 8))}
results = {'strength_baseline_without_1': SimpleNamespace(jobs={'c0': Job({'by_chrom': by_chrom['c0']}),
                                                                 'k0': Job({'by_chrom': by_chrom['k0']})}),
           'strength_baseline_without_2': SimpleNamespace(jobs={'c1': Job({'by_chrom': by_chrom['c1']}),
                                                                 'k0': Job({'by_chrom': by_chrom['k0']})})}
seen = {}


def fake_compare(path, ds, **options):
    seen.update(options, rows=list(csv.DictReader(open(path), delimiter='\t')))
    return SimpleNamespace(paired={f'{COND} vs {REF}': {'interval': (0.1, 0.2, 8)}})


hic1 = SimpleNamespace(compare=fake_compare, MeasureError=RuntimeError)
G = cc.held_out_gates(hic1, None, hs1, unit_rows({'c0': 4.0, 'c1': 4.1, 'k0': 4.4}), results, turned, root, None)
assert len(G) == 1 and 'held out up on its own evidence' in G[0]['text'] and 'chromosome-block' in G[0]['text'], G
assert seen['pair_by'] == 'chrom' and {r['sample'] for r in seen['rows']} == {'c0', 'c1', 'k0'}, seen
assert sum(r['sample'] == 'k0' for r in seen['rows']) == len(CHROMS), seen   # one value a chromosome: the sets' mean
page_of(R, [], G)
#     of opposite signs, the rows on the same fixed classes (A/B contact ratio, corners, class contacts on the reference
#     classes) are named in the problem and point to it in their basis; of the same sign, neither
beside = {'segregation': Compared(-0.5), **{f'corner_{b}': Compared(-0.4) for b in cc.CORNER_BLOCKS},
          **{f'class_{b}_ref': Compared(-0.1, p=0.333) for b in cc.CORNER_BLOCKS}}
fixed_rows = (f'A/B contact ratio, fixed {REF} classes', f'saddle corners on {REF} classes', f'class contacts on {REF} classes')
for comps, pointed in (({**turned, **beside}, True), ({**fixed, **beside}, False)):
    R, *_ = cc.segregation_records(s, crow, comps, {'class_set': 'both'})
    for label in fixed_rows:
        r = next(x for x in R if x['label'].startswith(label))
        assert ('validity problem' in r['basis']) == pointed, (label, r)
G = cc.held_out_gates(None, None, hs, unit_rows({'c0': 4.0, 'c1': 4.2, 'k0': 4.5, 'k1': 4.6}), {}, {**turned, **beside},
                      root, None)
assert all(label in G[0]['means'] for label in fixed_rows), G
#     the held-out sets: one per reference unit, pooled without it; a reference map is read only on its unit's set (never
#     on classes it chose), so is a map of another condition paired with that unit (the same unit, or its registered
#     paired control); an unpaired map on every set (their geometric mean); a set that gives a map no number is named;
#     one reference unit: none
class U(S):
    def __init__(self, name, cond, unit, pair_with=None):
        super().__init__(name, cond)
        self.unit, self.pair_with = unit, pair_with


class Read:
    def __init__(self, rows):
        self.rows, self.errors = rows, None

    def values(self):
        return self.rows


reads, blank = {}, set()


def held_measure(name, ds, samples, label='', track=None, **options):
    if name == 'compartment_baseline':
        return SimpleNamespace(members={x.name for x in samples}, label=label, errors=None)
    reads[label] = {x.name for x in samples}
    factor = 2.0 if 'without-1' in label else 8.0
    return Read([{'sample': x.name, 'strength_product': None if (x.name, label) in blank else 9.0 if x.name in
                  track.members else (factor if x.condition == COND else 4.0)} for x in samples])


refs = [U('cA1', REF, 'A'), U('cA2', REF, 'A'), U('cB1', REF, 'B')]
conds = [U('kA', COND, 'A'), U('kB', COND, 'kB', pair_with='cB1'), U('k0', COND, 'k0')]
hs2 = dict(s, ok=refs + conds, ref_s=refs, common={}, orient={})
hic2 = SimpleNamespace(measure=held_measure, MeasureError=RuntimeError)
cc.reference_held_out(hic2, None, hs2, 'q')
assert reads['baseline-without-1-others'] == {'kA', 'k0'} and reads['baseline-without-2-others'] == {'kB', 'k0'}, reads
assert hs2['held_out'] == {'cA1': 4.0, 'cA2': 4.0, 'cB1': 4.0, 'kA': 2.0, 'kB': 8.0, 'k0': 4.0}, hs2['held_out']
assert not hs2['held_out_short'] and '(' not in cc.held_out_text(hs2, {cc.FIXED_HELD: Compared(0.2)}, COND)
blank.add(('k0', 'baseline-without-2-others'))
cc.reference_held_out(hic2, None, hs2, 'q')
assert hs2['held_out']['k0'] == 2.0 and hs2['held_out_short'] == {'k0': (1, 2)}, hs2
assert 'k0 on 1 of 2 held-out sets' in cc.held_out_text(hs2, {cc.FIXED_HELD: Compared(0.2)}, COND)
hs2 = dict(hs2, ok=refs[:2] + [U('k0', COND, 'k0')], ref_s=refs[:2])
assert cc.reference_held_out(SimpleNamespace(measure=held_measure), None, hs2, 'q') == {} and not hs2['held_out']
#     when a held-out fold leaves one reference map (len(without) == 1) and s['e1'].tables() has its E1 path,
#     reference_held_out reuses that path directly as track= instead of calling compartment_baseline; folds with >= 2
#     remaining reference maps still fall back to compartment_baseline
reused_baselines, reused_tracks = [], {}


def reused_measure(name, ds, samples, label='', track=None, **options):
    if name == 'compartment_baseline':
        reused_baselines.append((label, [x.name for x in samples]))
        return SimpleNamespace(members={x.name for x in samples}, label=label, errors=None)
    reused_tracks[label] = track
    factor = 2.0 if 'without-1' in label else 8.0
    members = {Path(track).stem} if isinstance(track, (str, Path)) else track.members
    return Read([{'sample': x.name, 'strength_product': 9.0 if x.name in members else (factor if x.condition == COND
                  else 4.0)} for x in samples])


e1_paths = {x.name: str(root / f'{x.name}.tsv') for x in refs}
hs3 = dict(s, ok=refs + conds, ref_s=refs, common={}, orient={}, e1=SimpleNamespace(tables=lambda: e1_paths))
out3 = cc.reference_held_out(SimpleNamespace(measure=reused_measure, MeasureError=RuntimeError), None, hs3, 'q')
# fold 1 (unit A held out) leaves [cB1] -> reuses e1_paths['cB1']; fold 2 (unit B held out) leaves [cA1, cA2] -> baseline
assert reused_baselines == [('reference-without-2', ['cA1', 'cA2'])], reused_baselines
assert 'baseline_reference_without_1' not in out3 and 'baseline_reference_without_2' in out3, out3
assert reused_tracks['baseline-without-1'] == e1_paths['cB1']
assert reused_tracks['baseline-without-1-others'] == e1_paths['cB1']
assert hs3['held_out'] == {'cA1': 4.0, 'cA2': 4.0, 'cB1': 4.0, 'kA': 2.0, 'kB': 8.0, 'k0': 4.0}, hs3['held_out']
# 8b. corners chosen, the two-step rule: own E1 and held-out (H) of opposite sign veto the own direction (a settled
#     fork, no gate); the H direction is read only on its own evidence. Replicates whose H overlap: no difference. One map a
#     side: the chromosome-block interval of the H change without 0 (e1_concordance heldout_change.tsv, made here by
#     the recipe's own function from by_chrom corner sums): the held-out direction
class Split:
    def __init__(self, held):
        self._rows = [{'sample': k, 'heldout_strength': v, 'insample_strength': v + 0.3} for k, v in held.items()]

    def values(self):
        return self._rows


def two_step(split, ref_s, cond_s, by_chrom=None):
    conc = concordance('m11', 60, 20)
    if by_chrom:
        bound = [{'label': k, 'group': REF if k.startswith('c') else COND,
                  'path': write(root / f'{k}_by_chrom.tsv', rows)} for k, rows in by_chrom.items()]
        conc.jobs['group'].tables['heldout_change'] = write(root / 'heldout_change.tsv', heldout_change(bound, REF))
    s = dict(state(conc), ref_s=ref_s, cond_s=cond_s, ok=ref_s + cond_s, split=split)
    seg = {'strength_own': Compared(0.2), 'strength_heldout': Compared(-0.02), 'strength_insample': Compared(0.36)}
    R, F, sec, cols = cc.segregation_records(s, [], seg, {})
    page_of(R, F)
    return next(f for f in F if f['by'].startswith('corners chosen')), R


ref_s, cond_s = [S(f'c{i}', REF) for i in range(3)], [S(f'k{i}') for i in range(3)]
fork, R = two_step(Split({'c0': 1.5, 'c1': 1.6, 'c2': 1.4, 'k0': 1.45, 'k1': 1.7, 'k2': 1.3}), ref_s, cond_s)
assert fork['status'] == 'settled' and fork['chosen'] == 'no difference', fork
assert fork['readings'] == ['segregation:own', 'segregation:insample', 'segregation:heldout'], fork
assert {r['key'] for r in R} >= set(fork['readings']) and 'overlap' in fork['why'], fork
sums = lambda h: [{'chrom': c, 'primary_part': True, **{f'{k}_{d}': v for d in ('1to2', '2to1') for k, v in
                                  zip(cc._corner.GENOME_SUMS,
                                      (h * (100 + 7 * i), 100 + 7 * i, 100, 100, 100.0 + i, 100.0 + i))}} for i, c in enumerate(CHROMS)]
lower = [{**r, 'aa_sum_genome_1to2': r['aa_sum_genome_1to2'] * (0.97 + 0.002 * i)} for i, r in enumerate(sums(1.5))]
fork, R = two_step(Split({'c0': 1.5, 'k0': 1.48}), ref_s[:1], cond_s[:1], {'c0': sums(1.5), 'k0': lower})
assert fork['status'] == 'settled' and fork['chosen'].startswith('held-out'), fork
assert 'chromosome-block' in fork['why'] and 'over 8 chromosomes' in fork['why'], fork
# the recipe's point estimate is the change of log2 H on the summed corners (each direction's AA BB / AB^2)
change = next(iter(csv.DictReader(open(root / 'heldout_change.tsv'), delimiter='\t')))
H = lambda rows, d: (sum(r[f'aa_sum_genome_{d}'] for r in rows) / sum(r[f'aa_count_genome_{d}'] for r in rows)) * (
    sum(r[f'bb_sum_genome_{d}'] for r in rows) / sum(r[f'bb_count_genome_{d}'] for r in rows)) / (
    sum(r[f'ab_sum_genome_{d}'] for r in rows) / sum(r[f'ab_count_genome_{d}'] for r in rows)) ** 2
held = lambda rows: (H(rows, '1to2') + H(rows, '2to1')) / 2
assert math.isclose(float(change['heldout_change']), math.log2(held(lower)) - math.log2(held(sums(1.5))), rel_tol=1e-9)
assert float(change['heldout_change_block_high']) < 0 and int(change['heldout_change_blocks']) == 8, change
# fewer than three common chromosomes: no interval, said so
fork, R = two_step(Split({'c0': 1.5, 'k0': 1.48}), ref_s[:1], cond_s[:1], {'c0': sums(1.5)[:2], 'k0': lower[:2]})
assert fork['chosen'] == 'no difference' and '2 chromosomes common' in fork['why'], fork
# D08 takes only the compared maps that need a second layer and have it registered. H values from both
# jobs remain facts on the page and in the per-chromosome report, even when the coarse interval includes 1.
def split_job(sample, bp, values, interval):
    return Job({
        'split': write(root / f'{sample}-{bp}-split.tsv', [
            dict(chroms=', '.join(CHROMS[:len(values)]), heldout_strength=values[0], heldout_low=interval[0],
                 heldout_high=interval[1])]),
        'by_chrom': write(root / f'{sample}-{bp}-chrom.tsv', [
            dict(chrom=c, heldout_strength=v) for c, v in zip(CHROMS, values)]),
    })


names = ('weak', 'resolved', 'no_interval', 'no_layer', 'no_split')
samples = [SimpleNamespace(name=n, resolutions=lambda n=n: [100000] if n == 'no_layer' else [100000, 250000])
           for n in names]
fine = SimpleNamespace(params={'resolution': 100000}, jobs={
    'weak': split_job('weak', 100000, [0.9, 1.0, 1.2], (0.8, 1.2)),
    'resolved': split_job('resolved', 100000, [2.0, 1.9, 2.2], (1.5, 2.4)),
    'no_interval': split_job('no_interval', 100000, [1.8, 1.7], (None, None)),
    'no_layer': split_job('no_layer', 100000, [0.9, 1.0, 1.2], (0.8, 1.2)),
})
coarse = SimpleNamespace(params={'resolution': 250000}, jobs={
    'weak': split_job('weak', 250000, [1.3, 1.0, 2.4], (0.9, 1.8)),
    'no_interval': split_job('no_interval', 250000, [1.8, 1.9], (None, None)),
})
calls = []


def measure(name, ds, **options):
    calls.append((name, options))
    return coarse


hic = SimpleNamespace(measure=measure)
common = {'resolution': 100000, 'chroms': 'autosomes'}
# the orientation the query was given reaches the step (orientation_of: gene density needs the genes it reads)
orient = cc.orientation_of({'orientation': 'gene_density', 'genes': 'genes.tsv'})
assert orient == {'orientation': 'gene_density', 'genes': 'genes.tsv'} and cc.orientation_of({'genes': 'genes.tsv'}) == {}
try:
    cc.orientation_of({'orientation': 'gene_density'})
    raise AssertionError('gene_density without genes')
except ValueError:
    pass
assert cc.coarse_split(hic, None, common, samples, fine, orient) == coarse
name, options = calls.pop()
assert name == 'compartment_split_half' and options['resolution'] == 250000 and options['chroms'] == 'autosomes'
assert options['orientation'] == 'gene_density' and options['genes'] == 'genes.tsv'
assert [s.name for s in options['samples']] == ['weak', 'no_interval']
assert cc.coarse_split(hic, None, dict(common, resolution=250000), samples, coarse, {}) is None
assert cc.coarse_split(hic, None, common, samples, None, {}) is None and not calls
readings, detail = cc.resolution_records({'split': fine, 'split_coarse': coarse})
assert len(readings) == 2 and all('100 kb H' in r['value'] and '250 kb H' in r['value'] for r in readings)
assert len([line for line in detail if line.startswith('| weak |')]) == 3
assert any('1.2 | 2.4' in line for line in detail if line.startswith('| weak |'))
# an interval missing because the map has under three chromosomes says so (the demo map has two)
assert [r['value'] for r in readings if r['label'] == 'no_interval'] == [
    '100 kb H 1.8 (no interval: 2 chromosomes, a chromosome draw needs three) · 250 kb H 1.8 (no interval: 2 '
    'chromosomes, a chromosome draw needs three)'], readings
# Run concordance from the query setup using the runtime's table selection. Simulate single-file
# binds with the halves and split summary in different directories, neither beside the other.
record = yaml.safe_load((SET / 'measures/e1_concordance.yaml').read_text())
test_samples = [S('a', REF), S('b')]
paths = {key: {} for key in ('halves', 'parts')}
tracks = []
for sample in test_samples:
    coords = [dict(chrom=c, start=i, end=i + 1) for c in CHROMS[:3] for i in range(40)]
    sign = 1 if sample.condition == REF else -1
    axis = [sign * (i - 19.5) for i in range(40)] * 3
    tracks.append(dict(label=sample.name, group=sample.condition, path=write(
        root / f'{sample.name}-e1.tsv', [dict(r, E1=x) for r, x in zip(coords, axis)])))
    for key in paths:
        directory = root / f'{sample.name}-{key}'
        directory.mkdir()
        rows = ([dict(r, E1_half1=x, E1_half2=x) for r, x in zip(coords, axis)] if key == 'halves'
                else [dict(part='autosomes', heldout_strength=2.1, heldout_low=1.8, heldout_high=2.4)])
        paths[key][sample.name] = write(directory / f'{key}.tsv', rows)
split_result = SimpleNamespace(name='compartment_split_half', jobs={}, tables=paths.__getitem__,
                               record={'outputs': {}})     # a Result: its measure's record (no label column)
e1_rows = [{'sample': x.name, 'regions_unoriented': 0, 'regions_with_axis': 3} for x in test_samples]
steps = {'compartment_eigenvector': SimpleNamespace(tables=lambda: {x.name: '' for x in test_samples}, params={},
                                                    values=lambda: e1_rows),
         'compartment_baseline': object(), 'compartment_split_half': split_result}


def query_measure(name, ds, **options):
    if name in steps:
        return steps[name]
    mounted = {k: [{'label': label, 'path': path} for label, path in _input_tables(record, k, options[k]).items()]
               for k in ('halves', 'split_summary') if k in options}
    raw = job(root / 'query-concordance', 'concordance.py', {'tracks': tracks, **mounted},
              parameters('e1_concordance', reference_condition=REF))
    return Result(raw['tables'], result_table(raw, 'by_sample').to_dict('records'))


with patch.object(cc, 'conditions', return_value=(REF, COND, [], dict(common, resolution=250000), test_samples)):
    setup = cc.setup(SimpleNamespace(measure=query_measure), None, {}, 'compartment_switching')
by_sample = {r['sample']: r for r in setup['conc'].values()}
# signed by gene density, every step that decomposes a map gets orientation and genes once (E1 reads genes either way)
seen = {}


def recording_measure(name, ds, **options):
    seen[name] = options
    return query_measure(name, ds, **options)


with patch.object(cc, 'conditions', return_value=(REF, COND, [], dict(common, resolution=250000), test_samples)):
    cc.setup(SimpleNamespace(measure=recording_measure), None, {'orientation': 'gene_density', 'genes': 'genes.tsv'},
             'compartment_switching')
for name in ('compartment_eigenvector', 'compartment_baseline', 'compartment_split_half'):
    assert (seen[name]['orientation'], seen[name]['genes']) == ('gene_density', 'genes.tsv'), (name, seen[name])
# conditions(): default balancing stays out of common; non-default cis_ice passes through
stub_ds = SimpleNamespace(
    conditions=[REF, COND],
    check_conditions=lambda *a, **kw: None,
    samples=lambda condition: [SimpleNamespace(name=c, condition=c, has_layer=lambda r: True) for c in condition],
)
base_p = {'reference': REF, 'condition': COND, 'resolution': 100000, 'chroms': 'autosomes'}
assert cc.conditions(None, stub_ds, base_p, 'q')[3] == {'resolution': 100000, 'chroms': 'autosomes'}
assert cc.conditions(None, stub_ds, {**base_p, 'balancing': 'stored'}, 'q')[3] == {
    'resolution': 100000, 'chroms': 'autosomes'}
assert cc.conditions(None, stub_ds, {**base_p, 'balancing': 'cis_ice'}, 'q')[3] == {
    'resolution': 100000, 'chroms': 'autosomes', 'balancing': 'cis_ice'}
# one-map compartment_baseline equals that map's compartment_eigenvector E1 under default settings (held-out fold reuse)
one_src = toy(root / 'one_map.cool', ('chr1', 'chr2'))
one_gc = root / 'one_map_gc.parquet'
gc_table(one_gc, one_src)
one_e1 = job(root / 'one_e1', 'e1.py', {'map': one_src.uri},
             parameters('compartment_eigenvector', resolution=BIN), {'gc': one_gc})
one_base = job(root / 'one_base', 'pooled_e1.py',
               {'maps': [{'label': 'a', 'path': one_src.uri, 'group': 'g'}]},
               parameters('compartment_baseline', resolution=BIN), {'gc': one_gc})
e1_tbl, base_tbl = result_table(one_e1, 'e1'), result_table(one_base, 'reference')
assert list(e1_tbl['chrom']) == list(base_tbl['chrom']) and list(e1_tbl['start']) == list(base_tbl['start'])
assert np.array_equal(e1_tbl['E1'].to_numpy(float), base_tbl['E1'].to_numpy(float), equal_nan=True), (e1_tbl, base_tbl)
# a map no region of which has an A/B sign has no E1: the query stops there and says what to give
e1_rows[0].update(regions_unoriented=3)
with patch.object(cc, 'conditions', return_value=(REF, COND, [], dict(common, resolution=250000), test_samples)):
    try:
        cc.setup(SimpleNamespace(measure=query_measure, MeasureError=ValueError), None, {}, 'compartment_switching')
        raise AssertionError('a map with no A/B sign was read')
    except ValueError as exc:
        assert test_samples[0].name in str(exc) and 'orientation=gene_density' in str(exc), exc
assert (by_sample['b']['heldout_strength'], by_sample['b']['heldout_low'],
        by_sample['b']['heldout_high'], by_sample['b']['own_segregation']) == (2.1, 1.8, 2.4, 'a pattern of its own')

# 12. one row over the split-half pairs where there are several (each pair is a row of split_switching.tsv): the median
#     and range of the fold over chance and how many pairs' block interval leaves out 1; one pair keeps its own row
def halves(name, folds):
    main = concordance(name, 60, 20)
    main.jobs['group'].tables['split_switching'] = write(root / f'{name}_split.tsv', [{
        'condition': COND, 'sample_condition': f'ko{i}', 'sample_reference': 'c0', 'n_same_way': 30, 'n_A_to_B_both': 20,
        'n_B_to_A_both': 10, 'expected_same_way': 30 / fold, 'same_way_over_chance': fold, 'over_chance_low': lo,
        'over_chance_high': hi, 'at_chance': '', 'disagreement_reference': 0.1, 'disagreement_condition': 0.1}
        for i, (fold, lo, hi) in enumerate(folds)])
    R, _ = cc.switching_records(state(main), [], {})
    return [r for r in R if r['label'].startswith('switched the same way')]
rows = halves('h1', [(1.5, 1.2, 1.8), (2.0, 1.5, 2.5), (0.9, 0.7, 1.1)])
assert len(rows) == 1 and '3 pairs' in rows[0]['label'], rows
assert rows[0]['value'] == 'median 1.5x the chance count (range 0.9 to 2x)', rows
assert rows[0]['basis'].startswith('block interval leaves out 1 in 2 of 3 pairs'), rows
page_of(rows)
rows = halves('h2', [(1.5, 1.2, 1.8)])
assert len(rows) == 1 and 'ko0 vs c0' in rows[0]['label'], rows

# 13. a part of the map: the samples of one state are named in one sentence
main = concordance('p1', 60, 20)
main.jobs['group'].tables['parts'] = write(root / 'p1_parts.tsv', [
    {'condition_a': REF, 'condition_b': COND, 'part': part, 'pearson': 0.8, 'n': 100} for part in ('autosomes', 'chrX')])
main.jobs['group'].tables['by_sample_parts'] = write(root / 'p1_states.tsv', [
    {'group': COND, 'part': 'chrX', 'sample': f'ko{i}', 'shares_little': 'False', 'heldout_strength': 0.4,
     'heldout_low': '', 'heldout_high': '', 'own_segregation': 'cannot be judged (no interval: fewer than three '
                                                               'chromosomes)'} for i in range(3)]
    + [{'group': COND, 'part': 'chrX', 'sample': 'ko3', 'shares_little': 'False', 'heldout_strength': 0.4,
        'heldout_low': 0.2, 'heldout_high': 0.6, 'own_segregation': 'follows the reference'}])
chrx = next(r for r in cc.parts_records(state(main)) if r['label'] == 'chrX')
assert ('ko0, ko1, ko2 cannot be judged (no interval: fewer than three chromosomes); ko3 follows the reference '
        '(held-out strength 0.4 [0.2, 0.6])') in chrx['value'], chrx
# 14. the class transition table (compartment_quartile_classes against the reference's pooled map): the share in the
#     same quartile class per condition, the reference maps first, then where each reference class went for the
#     condition's maps (the mean of their shares); other conditions carry their share in their own row
class Transitions:
    def __init__(self, shares):
        self.shares = shares

    def values(self):
        return [{'sample': x, 'same_class_share': v} for x, v in self.shares.items()]

    def tables(self, table):
        out = {}
        for x, v in self.shares.items():
            rows = [{'level': 'class', 'reference_class': a, 'class': b,
                     'share_of_reference_class': (v if a == b else 1 - v) if (a, b) in (('StrongA', 'StrongA'),
                                                                                       ('StrongA', 'WeakA'))
                     else float(a == b)} for a in ('StrongA', 'WeakA') for b in ('StrongA', 'WeakA')]
            out[x] = write(root / f'{x}_transitions.tsv', rows)
        return out


main = concordance('t1', 60, 20)
main._rows += [{'sample': 'o0', 'condition': 'other', 'mean_r_to_reference': 0.7, 'kappa_to_reference': 0.5,
                'mean_switched_to_reference': 0.2}]
s = state(main, others=['other'])
s['ok'] = s['ref_s'] + s['cond_s'] + [S('o0', 'other')]
s['transitions'] = Transitions({'c0': 0.9, 'ko0': 0.5, 'ko1': 0.6, 'ko2': 0.7, 'o0': 0.8})
R, _ = cc.switching_records(s, [], {})
same = next(r for r in R if r['label'].startswith('same quartile class'))
assert same['value'] == f'{REF} 90.0%; {COND} 60.0% (50.0% to 70.0%, 3)', same
went = next(r for r in R if r['label'].startswith('where each'))
assert went['value'] == 'Strong A -> Strong A 60.0%, Weak A 40.0%; Weak A -> Strong A 0.0%, Weak A 100.0%', went
R, _ = cc.others_records(s)
assert '; same quartile class as the ctrl pooled map 80.0%' in R[0]['value'], R
#    without the step (a query that did not run it): no row
s.pop('transitions')
assert not any(r['label'].startswith('same quartile class') for r in cc.switching_records(s, [], {})[0])

# 15. equal-depth draw uses the compared pair (reference + condition) for both own-E1 and held-out,
#     sharing one target; prints the all-selected-maps target beside it and puts the scope sentence on RESULT.md.
c0_ch = write(root / 'c0_chroms.tsv', [{'chrom': 'chr1', 'cis_contacts': 1000}, {'chrom': 'chr2', 'cis_contacts': 2000}])
ko0_ch = write(root / 'ko0_chroms.tsv', [{'chrom': 'chr1', 'cis_contacts': 1500}, {'chrom': 'chr2', 'cis_contacts': 1200}])
o0_ch = write(root / 'o0_chroms.tsv', [{'chrom': 'chr1', 'cis_contacts': 400}, {'chrom': 'chr2', 'cis_contacts': 500}])
e1_depth = SimpleNamespace(depth={
    'c0': {'cis_contacts': 3000, 'chroms_table': c0_ch},
    'ko0': {'cis_contacts': 2700, 'chroms_table': ko0_ch},
    'o0': {'cis_contacts': 900, 'chroms_table': o0_ch},
})
s_pair = [S('c0', REF), S('ko0', COND)]
s_other = S('o0', 'other')
dt = cc.draw_targets_summary(e1_depth, s_pair, s_pair + [s_other])
assert dt == {'pair_cis': 2200, 'pair_chroms': 2, 'n_pair': 2, 'n_all': 3, 'all_cis': 900, 'all_chroms': 2}, dt
assert cc.draw_targets_summary(e1_depth, s_pair, s_pair) == {'pair_cis': 2200, 'pair_chroms': 2, 'n_pair': 2, 'n_all': 2}

# verify setup() and segregation_steps() pass only the compared pair to both equal-depth draws (and E1 input) when others is non-empty
calls_seen = []


def spy_measure(name, ds, **options):
    sample_names = [x.name for x in options.get('samples', ())]
    calls_seen.append((name, options.get('label'), sample_names, options.get('depth_draws'), options.get('track')))
    if name == 'compartment_eigenvector':
        return SimpleNamespace(
            sample_names=sample_names,
            tables=lambda: {x.name: '' for x in options['samples']}, params={}, depth=e1_depth.depth,
            values=lambda: [{'sample': x.name, 'regions_unoriented': 0, 'regions_with_axis': 2} for x in options['samples']])
    if name == 'compartment_split_half':
        return SimpleNamespace(name=name, jobs={}, tables=lambda *a: {}, record={'outputs': {}},
                               values=lambda: [{'sample': x.name, 'heldout_strength': 2.0, 'insample_strength': 2.5,
                                                **({'heldout_strength_equal_depth': 1.9} if options.get('depth_draws') else {})}
                                               for x in options['samples']])
    return Result({}, [{'sample': x.name, 'strength_product': 2.0,
                        **({'strength_product_equal_depth': 1.8} if options.get('depth_draws') else {})}
                       for x in options.get('samples', ())])


with patch.object(cc, 'conditions', return_value=(REF, COND, ['other'], dict(common, resolution=250000), s_pair + [s_other])):
    s_eq = cc.setup(SimpleNamespace(measure=spy_measure), None, {'depth_draws': 1}, 'compartment_comparison')
    cc.segregation_steps(SimpleNamespace(measure=spy_measure), None, s_eq, {}, 'compartment_comparison')
split_calls = [c for c in calls_seen if c[0] == 'compartment_split_half']
assert len(split_calls) == 2, split_calls
assert (split_calls[0][2], split_calls[0][3]) == (['c0', 'ko0', 'o0'], None), split_calls
assert (split_calls[1][1], split_calls[1][2], split_calls[1][3]) == ('split-compared', ['c0', 'ko0'], 1), split_calls
e1_calls = [c for c in calls_seen if c[0] == 'compartment_eigenvector']
assert len(e1_calls) == 2, e1_calls
assert e1_calls[0][2] == ['c0', 'ko0', 'o0'] and (e1_calls[1][1], e1_calls[1][2]) == ('e1-compared', ['c0', 'ko0']), e1_calls
own_eq_calls = [c for c in calls_seen if c[0] == 'compartment_strength' and c[1] == 'own-compared']
assert len(own_eq_calls) == 1 and own_eq_calls[0][2] == ['c0', 'ko0'] and own_eq_calls[0][3] == 1, own_eq_calls
# D3 item 8: equal-depth strength receives the pair-scoped E1 input (not all-sample s_eq['e1']) so _redo_inputs does not draw others
assert own_eq_calls[0][4] is not s_eq['e1'] and own_eq_calls[0][4].sample_names == ['c0', 'ko0'], own_eq_calls
assert s_eq['draw_targets'] == dt and 'split_equal_depth' in cc.steps_of(s_eq), s_eq

# with others=[] a single split_half call with depth_draws=1 runs for both full and equal depth, and no extra e1-compared call is made
calls_seen.clear()
with patch.object(cc, 'conditions', return_value=(REF, COND, [], dict(common, resolution=250000), s_pair)):
    s_no_other = cc.setup(SimpleNamespace(measure=spy_measure), None, {'depth_draws': 1}, 'compartment_comparison')
    cc.segregation_steps(SimpleNamespace(measure=spy_measure), None, s_no_other, {}, 'compartment_comparison')
split_calls_2 = [c for c in calls_seen if c[0] == 'compartment_split_half']
assert len(split_calls_2) == 1 and split_calls_2[0][2] == ['c0', 'ko0'] and split_calls_2[0][3] == 1, split_calls_2
e1_calls_2 = [c for c in calls_seen if c[0] == 'compartment_eigenvector']
assert len(e1_calls_2) == 1 and e1_calls_2[0][2] == ['c0', 'ko0'], e1_calls_2
own_eq_calls_2 = [c for c in calls_seen if c[0] == 'compartment_strength' and c[1] == 'own-compared']
assert len(own_eq_calls_2) == 1 and own_eq_calls_2[0][4] is s_no_other['e1'], own_eq_calls_2
assert s_no_other['split_equal_depth'] is s_no_other['split'] and 'split_equal_depth' not in cc.steps_of(s_no_other)

# RESULT.md carries the pair scope on both equal-depth rows and prints pair + all-selected-maps targets beside each other
s_rec = dict(state(main, n_cond=1, others=['other']), ok=s_pair + [s_other], draw_targets=dt, split_equal_depth=Result({}))
R_eq, F_eq, *_ = cc.segregation_records(
    s_rec, paired,
    {**seg, 'strength_own_equal_depth': Compared(0.233), 'strength_heldout_equal_depth': Compared(-0.05)},
    {}, draws=1, ratio=1.42)
page_of(R_eq, F_eq)
eq_labels = [r['label'] for r in R_eq if 'equal depth' in r['label']]
assert len(eq_labels) == 2 and all('ctrl + ko pair, 2 maps' in lbl for lbl in eq_labels), eq_labels
tgt_row = next(r for r in R_eq if r.get('key') == 'segregation:equal_depth_target')
assert '2,200 cis contacts across 2 chromosomes' in tgt_row['value'], tgt_row
assert 'all 3 selected maps (including other) would target 900 cis contacts' in tgt_row['value'], tgt_row
assert 'shared by own-E1 and held-out draws' in tgt_row['basis'] and 'other conditions stay at full depth' in tgt_row['basis'], tgt_row
assert tgt_row['table'] == 'values.tsv strength_own_equal_depth, strength_heldout_equal_depth', tgt_row
own_row = next(r for r in R_eq if r.get('key') == 'segregation:own_equal_depth')
assert 'E1 and split halves are recomputed' in own_row['note'], own_row

# D3 item 9a: split_half='none' (split halves off) -> target row still printed, describes own-E1 draw only, no split-half claim
s_nosplit = dict(state(main, n_cond=1, others=['other']), ok=s_pair + [s_other], draw_targets=dt, split=None, split_equal_depth=None)
R_ns, F_ns, *_ = cc.segregation_records(
    s_nosplit, paired, {**seg, 'strength_own_equal_depth': Compared(0.233)}, {'split_half': 'none'}, draws=1, ratio=1.42)
page_of(R_ns, F_ns)
tgt_ns = next(r for r in R_ns if r.get('key') == 'segregation:equal_depth_target')
assert '2,200 cis contacts across 2 chromosomes' in tgt_ns['value'], tgt_ns
assert 'for the own-E1 draw (split halves off)' in tgt_ns['basis'] and 'shared by' not in tgt_ns['basis'], tgt_ns
assert tgt_ns['table'] == 'values.tsv strength_own_equal_depth', tgt_ns
own_ns = next(r for r in R_ns if r.get('key') == 'segregation:own_equal_depth')
assert 'E1 is recomputed on the drawn maps.' in own_ns['note'] and 'split halves' not in own_ns['note'], own_ns

# D3 item 9b: one effect missing (held-out NaN while split halves ran) -> target row describes only the finite own-E1 branch
R_miss1, F_miss1, *_ = cc.segregation_records(
    s_rec, paired,
    {**seg, 'strength_own_equal_depth': Compared(0.233), 'strength_heldout_equal_depth': Compared(float('nan'))},
    {}, draws=1)
page_of(R_miss1, F_miss1)
tgt_m1 = next(r for r in R_miss1 if r.get('key') == 'segregation:equal_depth_target')
assert 'for the own-E1 draw (held-out equal-depth effect unavailable)' in tgt_m1['basis'], tgt_m1
assert tgt_m1['table'] == 'values.tsv strength_own_equal_depth', tgt_m1

# D3 item 9c: own-E1 omitted (collapsed) while held-out is finite -> target row describes held-out branch only
s_col = dict(state(main, n_cond=1, collapsed=['ko0'], others=['other']), ok=s_pair + [s_other], draw_targets=dt,
             split_equal_depth=Result({}))
R_col, F_col, *_ = cc.segregation_records(
    s_col, paired,
    {**seg, 'strength_own_equal_depth': Compared(0.233), 'strength_heldout_equal_depth': Compared(-0.05)},
    {}, draws=1)
page_of(R_col, F_col)
tgt_col = next(r for r in R_col if r.get('key') == 'segregation:equal_depth_target')
assert 'for the held-out draw (own-E1 omitted: E1 collapsed)' in tgt_col['basis'], tgt_col
assert tgt_col['table'] == 'values.tsv strength_heldout_equal_depth', tgt_col

# D3 item 9d: neither equal-depth effect finite, targets known -> target row is STILL printed
R_none, F_none, *_ = cc.segregation_records(
    s_rec, paired,
    {**seg, 'strength_own_equal_depth': Compared(float('nan')), 'strength_heldout_equal_depth': Compared(float('nan'))},
    {}, draws=1)
page_of(R_none, F_none)
tgt_none = next(r for r in R_none if r.get('key') == 'segregation:equal_depth_target')
assert '2,200 cis contacts across 2 chromosomes' in tgt_none['value'], tgt_none
assert 'equal-depth effects unavailable' in tgt_none['basis'], tgt_none
assert tgt_none['table'] == 'values.tsv', tgt_none

R_none_ns, F_none_ns, *_ = cc.segregation_records(
    s_nosplit, paired, {**seg, 'strength_own_equal_depth': Compared(float('nan'))}, {'split_half': 'none'}, draws=1)
page_of(R_none_ns, F_none_ns)
tgt_nns = next(r for r in R_none_ns if r.get('key') == 'segregation:equal_depth_target')
assert 'split halves off; own-E1 equal-depth effect unavailable' in tgt_nns['basis'], tgt_nns
print('ok')
