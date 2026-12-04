"""boundary_comparison binds its member measures without changing their numbers: the result answer block (the top of
REPORT.md and the query's run log entry) quotes the consensus row oriented reference -> condition (also when the
measure wrote the pair the other way round), takes the equal-depth columns when they exist, quotes the TADCompare
shares of the counts table and the comparison rows as compare gave them, and puts a qualifier in the part it qualifies
where readings disagree (callers order the classes differently; the per-boundary list shrinks at equal depth; a
fixed-position change with two signs). The measures are stubbed with fixed tables: this
checks the composition, the measures have their own checks and goldens."""
import csv
import importlib.util
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
os.environ['HICRUN_ASSETS'] = str(here.parents[1])      # the fake results read their records from this asset set
spec = importlib.util.spec_from_file_location('bc', here.parents[1] / 'queries' / 'boundary_comparison.py')
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)

REF, COND = 'ctrl', 'treat'
SAMPLES = [('c1', REF, 'u1', ''), ('c2', REF, 'u2', ''), ('t1', COND, 'u1', 'c1'), ('t2', COND, 'u2', 'c2')]


class MeasureError(ValueError):
    pass


class Sample:
    def __init__(self, name, condition, unit, pair):
        self.name, self.condition, self.unit, self.pair_with = name, condition, unit, pair or None

    def resolutions(self):
        return [25000, 50000, 100000]

    def has_layer(self, r):
        return r in self.resolutions()


class Dataset:
    name = 'toy'
    conditions = [REF, COND]

    def samples(self, condition=None):
        conds = condition if isinstance(condition, list) else [condition]
        return [Sample(*s) for s in SAMPLES if condition is None or s[1] in conds]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)
    return path


class Job:
    def __init__(self, label, tables, notes=()):
        self.label, self.tables, self.notes, self.facts = label, tables, list(notes), {}


class Result:
    def __init__(self, name, values, jobs, equal=None):
        self.name, self._values, self.jobs = name, values, jobs
        self.errors, self.notes, self.params, self.record = [], [], {}, {'title': name}
        self.folder = root / name
        self.equal_depth = [equal] if equal is not None else []

    def values(self):
        return self._values

    def tables(self):
        return {k: j.tables.get('track') for k, j in self.jobs.items()}

    def evidence(self, row, column=None):
        """As hicrun's MeasureResult.evidence: the measure's reading of the row, with its item table."""
        from hicrun import catalog, result as rs
        return rs.row_evidence(catalog.get(self.name)[1], row, list(self.jobs.values()), column)


CALLS = []
TRACK = write(root / 'track.tsv', [{'chrom': 'chr1', 'start': 0}, {'chrom': 'chr2', 'start': 0}])
# the measure wrote the pair condition-first: the query must flip it
CONS = [dict(caller='insulation', condition_a=COND, condition_b=REF, n_A=90, n_B=100, matched_A_in_B=70, share_A_in_B=0.778,
             share_B_in_A=0.70, only_A=15, only_B=25, only_A_heldout_minus_B_vs_matched=0.2,
             only_B_heldout_minus_A_vs_matched=-0.1, n_A_equal_depth=80, n_B_equal_depth=85, matched_A_in_B_equal_depth=60,
             only_A_equal_depth=12, only_B_equal_depth=20, share_A_in_B_equal_depth=0.75, share_B_in_A_equal_depth=0.706,
             only_A_heldout_minus_B_vs_matched_equal_depth=0.15, only_B_heldout_minus_A_vs_matched_equal_depth=-0.05),
        dict(caller='dihmm_domains', condition_a=COND, condition_b=REF, n_A=60, n_B=70, matched_A_in_B=20, share_A_in_B=0.33,
             share_B_in_A=0.29, only_A=35, only_B=45, n_A_equal_depth=55, n_B_equal_depth=60, matched_A_in_B_equal_depth=18,
             only_A_equal_depth=30, only_B_equal_depth=40)]
TAD = write(root / 'tad' / 'type_counts.tsv', [
    {'Type': t, 'Count': c, 'share': c / 100, 'n_boundaries': 100} for t, c in
    (('Non-Differential', 70), ('Shifted', 10), ('Merge', 5), ('Split', 5), ('Complex', 4), ('Strength Change', 6))])
TAD_EQ = write(root / 'tad_eq' / 'type_counts.tsv', [
    {'Type': t, 'Count': c, 'share': c / 80, 'n_boundaries': 80} for t, c in
    (('Non-Differential', 60), ('Shifted', 8), ('Merge', 4), ('Split', 4), ('Complex', 2), ('Strength Change', 2))])
PB = [dict(condition=COND, reference=REF, design='paired', n_boundaries=500, n_with_p=500, n_q_at_or_below_alpha=40,
           p_floor=0.5, median_effect=-0.05, n_effect_positive=100, n_effect_negative=400,
           n_q_at_or_below_alpha_equal_depth=3)]
called = []


partial = {}


def measure(name, ds, **kw):
    called.append(name)
    if name == 'dihmm_domains' and (root / 'q' / 'REPORT.md').exists():
        partial['report'] = (root / 'q' / 'REPORT.md').read_text()     # what a call stopped during DI-HMM leaves
    per = {s[0]: {'sample': s[0], 'condition': s[1]} for s in SAMPLES}
    if name == 'insulation_track':
        return Result(name, [], {s[0]: Job(s[0], {'track': TRACK}) for s in SAMPLES})
    if name == 'dihmm_domains':
        return Result(name, [{**per[k], 'n_gap_boundaries': 50} for k in per], {k: Job(k, {}) for k in per})
    if name == 'boundary_consensus_retention':
        write(root / 'by_radius.tsv', [{'caller': 'insulation', 'condition_a': COND, 'condition_b': REF,
                                        'tolerance_bins': t, 'only_A_minus_only_B': d} for t, d in ((1, -3), (2, 5))])
        return Result(name, CONS, {'group': Job('group', {'by_radius': root / 'by_radius.tsv'})})
    if name == 'reference_boundaries':
        return Result(name, [], {'reference': Job('reference', {})})
    if name == 'boundary_insulation_change':
        v = {'c1': 1.0, 'c2': 1.1, 't1': 0.9, 't2': 0.95}
        return Result(name, [{**per[k], 'median_depth': v[k], 'held_out_median_depth': v[k] - 0.1,
                              'median_depth_equal_depth': v[k] - 0.2, 'held_out_median_depth_equal_depth': v[k] - 0.3}
                             for k in per], {'group': Job('group', {})})
    if name == 'boundary_per_boundary_change':
        return Result(name, PB, {'group': Job('group', {'boundaries': root / 'pb.tsv'})})
    if name == 'insulation_variance':
        return Result(name, [{**per[k], 'variance': 0.2, 'variance_equal_depth': 0.18} for k in per], {})
    if name == 'boundary_count_change':
        return Result(name, [{**per[k], 'n_boundaries': 1000, 'n_boundaries_equal_depth': 900} for k in per], {})
    if name == 'tadcompare_boundary_classes':
        eq = Result(name, [], {'x': Job('x', {'counts': TAD_EQ})})
        return Result(name, [], {kw.get('label'): Job(kw.get('label'), {'counts': TAD})}, equal=eq)
    raise AssertionError(name)


class Compared:
    def __init__(self, metric, values):
        self.folder = root / 'compare' / metric
        e = sum(values[f't{i}'] - values[f'c{i}'] for i in (1, 2)) / 2
        # one metric gets the other sign, so the fixed-position warning must fire
        if metric == 'median_depth':
            e = -e
        self.rows = [{'contrast': f'{COND} vs {REF}', 'primary': 'True', 'test': 'sign_flip_pairs', 'n_reference': 2,
                      'n_condition': 2, 'effect': e, 'p': 0.5, 'p_floor': 0.5}]


def compare(values, ds, value=None, **kw):
    return Compared(value, values)


class QueryResult:
    def __init__(self, *a, answer='', problems=()):
        self.args, self.answer, self.problems = a, answer, list(problems)


class Hic:
    pass


hic = Hic()
hic.measure, hic.compare, hic.MeasureError, hic.QueryResult = measure, compare, MeasureError, QueryResult
hic.problem = lambda kind, object, text, means='', action='', **kw: {'kind': kind, 'object': object, 'text': text,
                                                                    'means': means, 'action': action, **kw}
params = {'reference': REF, 'condition': COND, 'others': 'all', 'samples': 'all', 'resolution': 'auto',
          'window': 500000, 'chroms': 'autosomes', 'callers': 'insulation+dihmm', 'tadcompare': 'pooled',
          'equal_depth': 'auto', 'strata': 'auto'}
folder = root / 'q'
folder.mkdir()
out = bc.run(hic, Dataset(), params, folder)
report = (folder / 'REPORT.md').read_text()
head = report.split('## Shared and specific consensus')[0]
print(head)
assert out.answer and out.answer in report and report.index(out.answer) < report.index('## Run')

# the layer: nearest 40 kb among 25/50/100 kb is 50 kb; the square 500 kb on that grid
assert 'Layer: 50000 bp' in report and 'Insulation square: 500000 bp' in report
# the consensus counts under another radius are in the report beside the consensus table
assert 'other replicate rules and radii' in report and '| by_radius |' in report and '| -3 |' in report
# sharing: the insulation row at equal depth, oriented reference -> condition (the measure wrote condition first)
sharing = head.split('**sharing**')[1].split('**change_type**')[0]
assert f'{REF} 85, {COND} 80; shared 60 (70.6% of {REF}, 75.0% of {COND}); {REF}-only 20, {COND}-only 12' in sharing, head
assert 'full depth gives the same order (shared 70, only 25 / 15)' in sharing
# the callers order the classes differently: said in the part, with DI-HMM's order
assert 'depends on the caller: under DI-HMM (Dixon et al. 2012) at equal depth it is ctrl-only 40, treat-only 30, shared 18' in sharing
# the reference-only calls keep no dip on held-out replicates at equal depth (-0.05): said beside the count
assert 'read the 20 ctrl-only boundaries as calls below treat\'s cutoff' in sharing and 'treat-only +0.15' in sharing
# change_type: equal-depth shares are the main reading, full depth beside
change = head.split('**change_type**')[1].split('**insulation_strength**')[0]
assert '80 boundaries: Non-Differential 75.0%, Shifted 10.0%, Merge 5.0%, Split 5.0%, Strength Change 2.5%, Complex 2.5%' in change
assert 'full depth 70.0% non-differential' in change and '(75.0%) with the shared share (70.6%)' in change
# insulation_strength: the held-out comparison as compare gave it; the pooled-set row has the other sign: qualified
strength = head.split('**insulation_strength**')[1].split('**per_boundary_change**')[0]
assert 'held-out insulation depth' in strength and '-0.125, p 0.5' in strength
assert 'The sign differs between readings' in strength and 'the ctrl pooled set +0.125' in strength
assert 'insulation variance at equal depth' in strength
per = head.split('**per_boundary_change**')[1]
assert 'Median effect over the 500 fixed boundaries (treat minus ctrl): -0.05 at full depth; up 100, down 400;' in per
assert per.index('Median effect') < per.index('single boundaries')     # the effect leads, the BH count beside it
assert 'single boundaries at q <= 0.05: 40 at full depth, 3 at equal depth.' in per
assert 'No single boundary can reach q <= 0.05' in per
assert 'Design: ctrl 2 and treat 2 units; sign_flip_pairs, smallest p 0.5' in head
assert 'Warnings' not in head and 'Report beside it' not in head and 'headline' not in head.lower()
assert set(called) >= {'insulation_track', 'dihmm_domains', 'boundary_consensus_retention', 'reference_boundaries',
                       'boundary_insulation_change', 'boundary_per_boundary_change', 'insulation_variance',
                       'boundary_count_change', 'tadcompare_boundary_classes'}, called
values = list(csv.DictReader(open(folder / 'values.tsv'), delimiter='\t'))
assert {r['sample']: float(r['held_out_median_depth']) for r in values}['t1'] == 0.9 - 0.1
assert 'Partial query report' not in report and 'Not run: TADCompare per unit pair' in head

# order: TADCompare and the insulation readings before DI-HMM and the consensus; the partial REPORT left before
# DI-HMM starts has the change classes and items 3 and 4, and says what is still to run
order = [n for n in called if n in ('tadcompare_boundary_classes', 'boundary_insulation_change', 'dihmm_domains',
                                    'boundary_consensus_retention')]
assert order == ['tadcompare_boundary_classes', 'boundary_insulation_change', 'dihmm_domains',
                 'boundary_consensus_retention'], order
early = partial['report']
assert 'Partial query report' in early and 'Still to run: DI-HMM calls, consensus counts (sharing)' in early, early
assert '80 boundaries: Non-Differential 75.0%' in early and '-0.125, p 0.5' in early
assert 'insulation variance at equal depth' in early and '- Still running: the consensus counts' in early


def run_with(**changed):
    called.clear()
    partial.clear()
    f = root / ('q-' + '-'.join(f'{k}{v}' for k, v in changed.items()).replace('+', ''))
    f.mkdir()
    bc.run(hic, Dataset(), {**params, **changed}, f)
    return (f / 'REPORT.md').read_text().split('## Shared and specific consensus')[0]


# callers=insulation drops DI-HMM only: TADCompare still runs, and the Not run line says what was not computed
head = run_with(callers='insulation')
assert 'dihmm_domains' not in called and 'tadcompare_boundary_classes' in called, called
assert 'Not run: DI-HMM, the second caller' in head and 'callers=insulation+dihmm' in head, head
assert '**change_type**: how each boundary changes (TADCompare classes' in head
assert 'counts of the insulation caller only' in head
# tadcompare=none: no change_type part; the Not run line names the change classes and how to add them, once
head = run_with(callers='insulation', tadcompare='none')
assert 'tadcompare_boundary_classes' not in called
assert '**change_type**' not in head and head.count('tadcompare=pooled') == 1, head
assert 'Not run: TADCompare change classes' in head
assert '**insulation_strength**' in head and '**count**' in head
print('ok')

# specific counts are set against each other only where the consensus step's evidence (chromosome draws of the
# specific boundaries, the binomial a description) sets them apart; a different order between equal and full depth
# is said, also an order beside none
name = {'shared': 'shared', 'only_ref': 'ctrl-only', 'only_cond': 'treat-only'}
line = lambda a, b, apart=None: {'only_ref': a, 'only_cond': b, 'shared': 100,
                                 'evidence': (apart, 'share of only_A 0.52 to 0.6 over 22 chromosomes')}
assert bc._specific_order(line(152, 165))[0] is None                      # no block evidence: no order
assert bc._specific_order(line(623, 533, False))[0] is None               # binomial p < 0.01, blocks hold 0.5
assert bc._specific_order(line(623, 533, True))[0] == 'only_ref'
assert bc._order_flip(line(152, 165), line(149, 144), name, 'equal depth', 'full depth') is None
flip = bc._order_flip(line(623, 533, True), line(576, 611, False), name, 'equal depth', 'full depth')
assert flip.startswith('the specific counts have an order under one reading and none'), flip
both = bc._order_flip(line(623, 533, True), line(500, 600, True), name, 'equal depth', 'full depth')
assert both.startswith('which condition has more specific boundaries depends on equal depth or full depth'), both
# the depth at fixed boundaries against the variance: a flip only where both are apart from no change
r = lambda e, p: {'effect': e, 'p': p}
assert bc._reading_flip(r(-0.05, 0.03), r(-0.03, 0.03)) is None
assert bc._reading_flip(r(-0.05, 0.03), r(0.03, 0.03)).startswith('Depends on the reading')
one = bc._reading_flip(r(-0.05, 0.03), r(0.03, 0.4))
assert one.startswith('A change apart from no change under one reading only') and 'not evidence of no change' in one
assert ' none under the other' not in one, one
assert bc._reading_flip(r(-0.05, 0.4), r(0.03, 0.5)) is None
assert 'cannot be told from noise' in bc._reading_flip(r(-0.05, None), r(0.03, None))

# A20: the same three cases reach Problems (and the run log) as one 'depends on choice' problem, not only the Result
class C:
    def __init__(self, *rows):
        self.rows = [{'contrast': f'{c} vs {REF}', 'primary': 'True', 'effect': e, 'p': p} for c, e, p in rows]


def flips(depth, var, conds=(COND,), eq=False):
    tag = bc.EQUAL if eq else ''
    return bc.flip_problems(hic.problem, {'held_out_median_depth' + tag: C(*depth), 'variance' + tag: C(*var)},
                            list(conds), eq)


assert flips([(COND, -0.05, 0.03)], [(COND, -0.03, 0.03)]) == []          # same sign: no problem
assert flips([(COND, -0.05, 0.4)], [(COND, 0.03, 0.5)]) == []             # neither apart: no problem
assert flips([(COND, -0.05, 0.03)], [(COND, 0.0, 0.03)]) == []            # a zero has no sign
both = flips([(COND, -0.05, 0.03)], [(COND, 0.03, 0.01)])
assert len(both) == 1 and both[0]['kind'] == 'depends on choice', both
assert both[0]['fork']['kinds'] == [('opposite signs', 1, 1, 'contrasts')], both[0]['fork']
assert 'two ways to read insulation strength' in both[0]['text'] and 'how deep the dips' in both[0]['text']
assert both[0]['means'].startswith('the direction of the change in insulation strength depends on'), both[0]['means']
assert both[0]['action'].startswith('give the reading the question asks for'), both[0]['action']
one = flips([(COND, -0.05, 0.03)], [(COND, 0.03, 0.4)])[0]
assert one['fork']['kinds'][0][0] == 'apart under one only' and 'not evidence of no change' in one['means'], one
none = flips([(COND, -0.05, None)], [(COND, 0.03, None)])[0]
assert none['fork']['kinds'][0][0] == 'signs differ, no spread', none
assert 'not known from this call' in none['means'] and 'depends on' not in none['means'].split('whether')[0], none
assert none['action'].startswith('a call with units per condition'), none['action']
# two compared conditions, one flips: k of N contrasts; at equal depth the equal-depth columns are named
two = flips([(COND, -0.05, 0.03), ('other', -0.05, 0.03)], [(COND, 0.03, 0.01), ('other', -0.02, 0.01)],
            conds=(COND, 'other'), eq=True)[0]
assert 'in 1 of 2 contrasts' in two['text'] and 'variance_equal_depth' in two['text'], two['text']
for p in (both[0], one, none, two):
    for said in ('neither is an error', 'either is fine', 'not robust'):
        assert said not in ' '.join((p['text'], p['means'], p['action'])), (said, p)
# the stubbed run: depth and variance share a sign there (only median_depth is turned), so no flip problem
assert out.problems == [], out.problems
print('ok')

# a design with no p for any boundary leaves n_q_at_or_below_alpha empty; the single-boundary
# line says none was tested instead of printing an empty count
saved = dict(PB[0])
PB[0].update(n_with_p=0, n_q_at_or_below_alpha='', n_q_at_or_below_alpha_equal_depth='', p_floor=1)
head = run_with(equal_depth='none')
line = next(x for x in head.splitlines() if x.startswith('- Median effect over the'))
assert line.endswith('single boundaries at q <= 0.05: none tested (0 with a p).'), line
PB[0].clear(); PB[0].update(saved)
print('ok')
