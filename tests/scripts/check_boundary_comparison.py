"""boundary_comparison binds its member measures without changing their numbers, and gives these records (the core
tests the page they make): the consensus counts oriented reference -> condition (also when the measure wrote the pair
the other way round: the shared count is then the reference's matched one), at equal depth when its columns exist;
each reading's conclusion (which condition has more specific boundaries where the chromosome-block interval leaves out
one half; which class is largest where it is ahead; up or down only where compare's primary row sets the effect apart,
for the count only where half and double the cutoff agree); the readings of one thing declared as forks, which the
page opens only where their conclusions differ; the lost-or-recovered section with the split, the higher flank, whether
the condition still calls the boundaries and the test per boundary; a row for a branch not run; the baseline's maps
passed to the per-boundary split only; TADCompare pairs within both conditions calibrating the classes. The measures
are stubbed with fixed tables: they have their own checks and goldens."""
import csv
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from hicrun import page as hicpage

from _fixture import query_result

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
os.environ['HICRUN_ASSETS'] = str(here.parents[1])      # the fake results read their records from this asset set
spec = importlib.util.spec_from_file_location('bc', here.parents[1] / 'queries' / 'boundary_comparison.py')
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)

REF, COND, BASE = 'ctrl', 'treat', 'base'
SAMPLES = [('c1', REF, 'u1', ''), ('c2', REF, 'u2', ''), ('t1', COND, 'u1', 'c1'), ('t2', COND, 'u2', 'c2'),
           ('b1', BASE, 'u1', '')]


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
    conditions = [REF, COND, BASE]

    def samples(self, condition=None):
        conds = condition if isinstance(condition, list) else [condition]
        return [Sample(*s) for s in SAMPLES if condition is None or s[1] in conds]

    def check_conditions(self, who, **given):          # as hicrun.data.Dataset.check_conditions
        bad = [f'{k}={v!r}' for k, vs in given.items() for v in ([] if vs is None else [vs] if isinstance(vs, str) else vs)
               if v not in self.conditions]
        if bad:
            raise MeasureError(f'{who}: {", ".join(bad)} is not a condition of {self.name}')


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
        self.depth_line = self.weights_line = ''          # as MeasureResult: the depth and weights facts of the call

    def values(self):
        return self._values

    def tables(self, name='track'):
        return {k: j.tables[name] for k, j in self.jobs.items() if j.tables.get(name)}

    def evidence(self, row, column=None):
        """As hicrun's MeasureResult.evidence: the measure's reading of the row, with its item table."""
        from hicrun import catalog, result as rs
        return rs.row_evidence(catalog.get(self.name)[1], row, list(self.jobs.values()), column)


CALLS = []
TRACK = write(root / 'track.tsv', [{'chrom': 'chr1', 'start': 0}, {'chrom': 'chr2', 'start': 0}])
# the measure wrote the pair condition-first: the query must flip it (shared: the reference's matched, matched_B_in_A)
CONS = [dict(caller='insulation', condition_a=COND, condition_b=REF, n_A=90, n_B=100, matched_A_in_B=72, share_A_in_B=0.8,
             matched_B_in_A=70, share_B_in_A=0.70, only_A=15, only_B=25, n_A_equal_depth=80, n_B_equal_depth=85,
             matched_A_in_B_equal_depth=62, matched_B_in_A_equal_depth=60, not_evaluable_B_in_A_equal_depth=5,
             only_A_equal_depth=12, only_B_equal_depth=20, share_A_in_B_equal_depth=0.775, share_B_in_A_equal_depth=0.706,
             only_A_lost_in_B_equal_depth=3, only_A_weakened_in_B_equal_depth=4, only_A_kept_in_B_equal_depth=5,
             only_A_unreadable_in_B_equal_depth=0, only_B_lost_in_A_equal_depth=10, only_B_weakened_in_A_equal_depth=6,
             only_B_kept_in_A_equal_depth=3, only_B_unreadable_in_A_equal_depth=1,
             matched_A_lost_in_B_share_equal_depth=0.05, matched_B_lost_in_A_share_equal_depth=0.08,
             only_B_lost_in_A_held_out_equal_depth=0.4, only_A_lost_share_equal_depth=0.231,
             only_A_lost_share_block_low_equal_depth=0.15, only_A_lost_share_block_high_equal_depth=0.3,
             only_A_lost_share_blocks_equal_depth=20,
             evaluable_B_in_A_equal_depth=80, share_B_lacking_consensus_in_A_equal_depth=0.25,
             share_B_lacking_any_call_in_A_equal_depth=0.1, share_B_lacking_in_A_per_replicate_equal_depth=0.12,
             only_A_share=0.375, only_A_share_block_low=0.3, only_A_share_block_high=0.45, only_A_share_blocks=20,
             only_A_share_equal_depth=0.375, only_A_share_block_low_equal_depth=0.3,
             only_A_share_block_high_equal_depth=0.45, only_A_share_blocks_equal_depth=20),
        dict(caller='dihmm_domains', condition_a=COND, condition_b=REF, n_A=60, n_B=70, matched_A_in_B=20, share_A_in_B=0.33,
             share_B_in_A=0.29, only_A=35, only_B=45, n_A_equal_depth=55, n_B_equal_depth=60, matched_A_in_B_equal_depth=18,
             matched_B_in_A_equal_depth=19, only_A_equal_depth=40, only_B_equal_depth=30, only_A_share_equal_depth=0.571,
             only_A_share_block_low_equal_depth=0.53, only_A_share_block_high_equal_depth=0.62,
             only_A_share_blocks_equal_depth=20)]
CLS = ('Non-Differential', 'Shifted', 'Merge', 'Split', 'Complex', 'Strength Change')
# (count, stronger in matrix 1, in matrix 2): the full-depth classes lean to matrix 1 at 20 of 30 differential rows,
# the equal-depth ones at 12 of 20
TAD = write(root / 'tad' / 'type_counts.tsv', [
    {'Type': t, 'Count': c, 'share': c / 100, 'n_boundaries': 100, 'n_stronger_in_matrix1': m1,
     'n_stronger_in_matrix2': m2} for t, (c, m1, m2) in
    zip(CLS, ((70, 35, 35), (10, 7, 3), (5, 3, 2), (5, 3, 2), (4, 2, 2), (6, 5, 1)))])
TAD_EQ = write(root / 'tad_eq' / 'type_counts.tsv', [
    {'Type': t, 'Count': c, 'share': c / 80, 'n_boundaries': 80, 'n_stronger_in_matrix1': m1,
     'n_stronger_in_matrix2': m2} for t, (c, m1, m2) in
    zip(CLS, ((60, 30, 30), (8, 6, 2), (4, 2, 2), (4, 2, 2), (2, 1, 1), (2, 1, 1)))])
PB = [dict(condition=COND, reference=REF, design='paired', n_boundaries=500, n_with_p=500, n_q_at_or_below_alpha=40,
           p_floor=0.5, median_effect=-0.05, n_effect_positive=100, n_effect_negative=400)]
RECOVERY = write(root / 'recovery.tsv', [
    dict(condition=COND, against=REF, baseline='', rule='ratio', role='main', share_not_recovered=0.35,
         share_not_recovered_block_low=0.3, share_not_recovered_block_high=0.4, share_partly_recovered=0.22,
         share_recovered=0.43, share_under_third_reference_replicate=0.05, n_boundaries=500),
    dict(condition=COND, against=REF, baseline='', rule='ratio', role='flank', share_not_recovered=0.15,
         share_not_recovered_block_low=0.12, share_not_recovered_block_high=0.18, share_partly_recovered=0.25,
         share_recovered=0.6, share_under_third_reference_replicate='', n_boundaries=500),
    dict(condition=COND, against=REF, baseline='', rule='ratio', role='beside', share_not_recovered=0.5,
         share_not_recovered_block_low='', share_not_recovered_block_high='', share_partly_recovered=0.2,
         share_recovered=0.3, share_under_third_reference_replicate='', n_boundaries=500)])
# the count at half, the given and double the shared cutoff, per map: fewer in treat at all three
BYCUT = {REF: (700, 500, 300), COND: (650, 450, 280)}
COUNT = {'c1': 500, 'c2': 520, 't1': 450, 't2': 470}
MODE = {'test': 'primary'}
called, kws, partial = [], {}, {}


def by_cutoff(sample, cond, shift=0):
    return write(root / 'by_cutoff' / f'{sample}{shift}.tsv', [
        {'shared_cutoff': c, 'n_boundaries_shared_cutoff': n - shift, 'n_minima_evaluable': 900}
        for c, n in zip((0.1, 0.2, 0.4), BYCUT[cond])])


OWN = {}          # sample -> held_out_n_selected_on_read the depth step gives (0: read at the other maps' calls)


def measure(name, ds, **kw):
    called.append(name)
    kws[name] = kw
    if name == 'dihmm_domains' and (root / 'q' / 'REPORT.md').exists():
        partial['report'] = (root / 'q' / 'REPORT.md').read_text()     # what a call stopped during DI-HMM leaves
    per = {s[0]: {'sample': s[0], 'condition': s[1]} for s in SAMPLES if s[1] != BASE}
    if name == 'insulation_track':
        names = [s.name for s in kw['samples']]
        return Result(name, [{'sample': s, 'condition': next(x[1] for x in SAMPLES if x[0] == s), 'window_bp': 500000,
                              'cutoff': 0.2} for s in names], {s: Job(s, {'track': TRACK}) for s in names})
    if name == 'dihmm_domains':
        return Result(name, [{**per[k], 'n_gap_boundaries': 50} for k in per], {k: Job(k, {}) for k in per})
    if name == 'boundary_consensus_retention':
        write(root / 'by_radius.tsv', [{'caller': 'insulation', 'condition_a': COND, 'condition_b': REF,
                                        'tolerance_bins': t, 'only_A_minus_only_B': d} for t, d in ((1, -3), (2, 5))])
        rows = CONS if 'calls' in kw else [r for r in CONS if r['caller'] == 'insulation']   # DI-HMM rows need its calls
        return Result(name, rows, {'group': Job('group', {'by_radius': root / 'by_radius.tsv'})})
    if name == 'reference_boundaries':
        return Result(name, [], {'reference': Job('reference', {})})
    if name == 'boundary_insulation_change':
        v = {'c1': 1.0, 'c2': 1.1, 't1': 0.9, 't2': 0.95}
        own = {k: OWN.get(k, 0) for k in per}           # held-out positions selected on the map read
        return Result(name, [{**per[k], 'median_depth': v[k], 'held_out_median_depth': v[k] - 0.1,
                              'held_out_n_selected_on_read': own[k]} for k in per],
                      {'group': Job('group', {'recovery': RECOVERY})})
    if name == 'boundary_per_boundary_change':
        return Result(name, PB, {'group': Job('group', {'boundaries': root / 'pb.tsv'})})
    if name == 'insulation_variance':
        return Result(name, [{**per[k], 'residual_iqr': 0.2, 'residual_iqr_equal_depth': 0.18, 'iqr': 0.3,
                              'variance': 0.05} for k in per], {})
    if name == 'boundary_count_change':
        rows = [{**per[k], 'n_boundaries': 1000, 'n_boundaries_shared_cutoff': COUNT[k],
                 'n_boundaries_shared_cutoff_equal_depth': COUNT[k] - 20, 'evaluable_mb': 2000, 'window_bp': 500000}
                for k in per]
        eq = Result(name, [], {k: Job(k, {'by_cutoff': by_cutoff(k, per[k]['condition'], 20)}) for k in per})
        return Result(name, rows, {k: Job(k, {'by_cutoff': by_cutoff(k, per[k]['condition'])}) for k in per}, equal=eq)
    if name == 'tadcompare_boundary_classes':
        eq = Result(name, [], {'x': Job('x', {'counts': TAD_EQ})})
        return Result(name, [], {kw.get('label'): Job(kw.get('label'), {'counts': TAD})}, equal=eq)
    raise AssertionError(name)


class Compared:
    def __init__(self, metric, values):
        self.folder = root / 'compare' / metric
        mean = lambda side: sum(v for k, v in values.items() if k[0] == side) / sum(k[0] == side for k in values)
        e = mean('t') - mean('c')                       # (t1 - c1 + t2 - c2) / 2 with both pairs
        # one metric gets the other sign, so the fixed-position warning must fire
        if metric == 'median_depth':
            e = -e
        p = 0.03 if metric.startswith('n_boundaries') else 0.5
        if MODE['test'] == 'confounded':
            # four units a side, batch and condition fully apart: compare gives a descriptive row only, its p not a test
            self.rows = [{'contrast': f'{COND} vs {REF}', 'primary': 'False', 'test': 'rank_sum', 'design': 'descriptive',
                          'n_reference': 4, 'n_condition': 4, 'effect': e, 'p': 0.029, 'p_floor': 0.029}]
            return
        self.rows = [{'contrast': f'{COND} vs {REF}', 'primary': 'True', 'test': 'sign_flip_pairs', 'n_reference': 2,
                      'n_condition': 2, 'effect': e, 'p': p, 'p_floor': 0.5}]


def compare(values, ds, value=None, **kw):
    return Compared(value, values)


hic = SimpleNamespace(measure=measure, compare=compare, MeasureError=MeasureError, QueryResult=query_result)
params = {'reference': REF, 'condition': COND, 'others': [], 'samples': 'all', 'resolution': 'auto',
          'window': 500000, 'chroms': 'autosomes', 'callers': 'insulation+dihmm', 'tadcompare': 'pooled',
          'equal_depth': 'auto', 'strata': 'auto', 'split_at': '1/3,2/3', 'baseline': None}
folder = root / 'q'
folder.mkdir()
out = bc.run(hic, Dataset(), params, folder)
R, F, G = out.declared['readings'], out.declared['forks'], out.declared['gates']
by_key = {r['key']: r for r in R}
by_label = {r['label']: r for r in R}
said = {r['key']: r['conclusion'] for r in R if r['conclusion']}
fork_by = {f['by']: f for f in F}
opened = {f['by'] for f in F if hicpage.opens(f, by_key)}

# the layer: nearest 40 kb among 25/50/100 kb is 50 kb; the window is the tracks' own (window_bp)
assert '50 kb' in out.declared['subject'] and 'window 500000' in out.declared['subject'], out.declared['subject']
assert [s.split(' (')[0] for s in dict.fromkeys(r['section'] for r in R)] == [
    'sharing', 'change_type', 'insulation_strength', 'lost_or_recovered', 'count'], [r['section'] for r in R]
assert G == [], G

# sharing: oriented reference -> condition; shared is the reference's matched count (matched_B_in_A here)
main = by_key['sharing:insulation']
assert main['value'] == (f'{REF} 85, {COND} 80; shared 60 (70.6% of {REF}, 77.5% of {COND}); {REF}-only 20, '
                         f'{COND}-only 12'), main
assert '62.5%' in main['basis'] and f'not evaluable in the other: {REF} 5' in main['basis'], main
assert by_key['sharing:insulation full']['value'].startswith(f'{REF} 100, {COND} 90; shared 70')
lost = by_key['sharing:insulation lost']
assert lost['value'] == (f"of 20 {REF}-only, {COND}'s dip there under 1/3 of {REF}'s at 10, 1/3 to 2/3 at 6, at least "
                         f"2/3 at 3 (1 not readable); of 12 {COND}-only, {REF}'s dip there under 1/3 of {COND}'s at 3, "
                         f"1/3 to 2/3 at 4, at least 2/3 at 5"), lost
assert '76.9%' in lost['basis'] and f'{REF}: matched 8.0%' in lost['basis'] and '40.0%' in lost['basis'], lost
# which class is largest, per caller, with the next one beside it: insulation shared, DI-HMM treat-only
assert by_key['largest:insulation']['value'] == f'shared 60, then {REF}-only 20 ({COND}-only 12)'
assert by_key['largest:dihmm_domains']['value'] == f'{COND}-only 40, then {REF}-only 30 (shared 19)'
assert bc._largest({'shared': 5, 'only_ref': 5, 'only_cond': 1}, REF, COND)[1] == ''       # a tie names none
# conclusions: specific more where the block interval leaves out one half; strength p 0.5 sets no direction; the
# count (p 0.03) falls at all three cutoffs
assert said == {'sharing:insulation': f'{REF}-only more', 'sharing:insulation full': f'{REF}-only more',
                'sharing:dihmm_domains': f'{COND}-only more', 'sharing:insulation lost': f'{REF}-only more',
                'largest:insulation': 'shared largest', 'largest:dihmm_domains': f'{COND}-only largest',
                'count:main': 'down', 'count:full': 'down'}, said
# the reading groups the page opens: the callers differ on both questions; depths, what counts as specific and the
# count's depths agree
assert opened == {'which condition has more specific boundaries, by caller', 'which class is largest, by caller'}, opened
assert {'which condition has more specific boundaries, by depth', 'which condition has more specific boundaries, by what '
        'counts as specific', 'depth at fixed boundaries, by boundary set', 'boundary count, by depth'} <= set(fork_by), F

# change classes: matrix 1 is the reference; without map pairs the classes are uncalibrated and no side is said
tad_rows = [r for r in R if r['section'].startswith('change_type')]
assert f'matrix 1 = {REF}' in tad_rows[0]['section'] and by_key['change:direction']['value'] == '60.0% of 20'
assert by_label['non-differential against two maps of one condition']['value'] == 'not run'

# insulation strength at fixed positions: full depth only (no draws passed); the pooled set says its other sign
held = by_key['strength:held_out_median_depth']
assert held['value'] == '-0.125', held
assert 'opposite sign' in by_key['strength:median_depth']['basis']
# beside it the whole-track spread (equal depth, full depth beside); iqr and variance stay in values.tsv only
assert {'strength:spread', 'strength:spread full'} <= set(by_key), sorted(by_key)


def positions_said(R, F, own):
    """The held-out row and both reading groups say where the positions come from by the one judgement `own`."""
    h = {r['key']: r for r in R}['strength:held_out_median_depth']
    forks = {f['by']: f for f in F}
    assert bc.POSITIONS[own].format(ref=REF) in h['basis'], (own, h)
    assert forks['depth at fixed boundaries, by boundary set']['choose_by'] == bc.HELD_BY[own].format(ref=REF), own
    assert bc.STRENGTH_BY[own].format(ref=REF) in forks[f'insulation strength, by {bc.FLIP_CHOICE}']['choose_by'], own


# two reference units, each map read at the other's calls (the depth step's count is 0): not self-selected
values_rows = list(csv.DictReader(open(folder / 'values.tsv'), delimiter='\t'))
assert bc.read_at_own_calls(values_rows, REF) is False
positions_said(R, F, False)
assert 'depth_draws' not in kws['boundary_insulation_change'] and 'depth_draws' not in kws['boundary_per_boundary_change']
assert kws['boundary_count_change']['depth_draws'] == 1 and kws['boundary_count_change']['shared_cutoff'] == 0.2

# lost or recovered: the split (main), the higher flank, whether the condition still calls them, the test per boundary
lr = [r for r in R if r['section'].startswith('lost_or_recovered')]
assert len(lr) == 4, lr
assert lr[0]['value'] == 'under 1/3 35.0% [30.0%-40.0%], 1/3 to 2/3 22.0%, at least 2/3 43.0%', lr[0]
assert f'one {REF} sample against its others under 1/3: 5.0%' in lr[0]['basis'] and 'should' not in lr[0]['basis']
assert lr[1]['value'].startswith('under 1/3 15.0%') and 'one rising flank' in lr[1]['label']
assert lr[2]['value'].startswith('lacks 25.0% with no treat consensus nearby (upper bound), 10.0% with no treat call'), lr[2]
assert lr[3]['value'] == '40 at q <= 0.05' and 'median effect -0.05' in lr[3]['basis'], lr[3]

# the count: the main reading at the shared cutoff, with half and double beside it and each map's own cutoff named
cnt = by_key['count:main']
assert cnt['value'] == '-50' and '0.1: ctrl 680, treat 630' in cnt['basis'], cnt
assert 'own Li cutoff' in cnt['note'] and 'follows each map' in cnt['note'], cnt

assert set(called) >= {'insulation_track', 'dihmm_domains', 'boundary_consensus_retention', 'reference_boundaries',
                       'boundary_insulation_change', 'boundary_per_boundary_change', 'insulation_variance',
                       'boundary_count_change', 'tadcompare_boundary_classes'}, called
values = list(csv.DictReader(open(folder / 'values.tsv'), delimiter='\t'))
assert {r['sample']: float(r['held_out_median_depth']) for r in values}['t1'] == 0.9 - 0.1
assert {'residual_iqr', 'iqr', 'variance'} <= set(values[0]), values[0]
# order: TADCompare and the insulation readings before DI-HMM and the consensus; a partial REPORT is left before DI-HMM
# starts, with the strength readings, the consensus row still to run and no sharing yet
order = [n for n in called if n in ('tadcompare_boundary_classes', 'boundary_insulation_change', 'dihmm_domains',
                                    'boundary_consensus_retention')]
assert order == ['tadcompare_boundary_classes', 'boundary_insulation_change', 'dihmm_domains',
                 'boundary_consensus_retention'], order
early = partial['report']
assert '-0.125' in early and '80 boundaries' in early and 'sharing (' not in early and 'still to run' in early, early


def run_with(**changed):
    called.clear()
    kws.clear()
    partial.clear()
    f = root / f'q-{len(list(root.glob("q-*")))}'
    f.mkdir()
    o = bc.run(hic, Dataset(), {**params, **changed}, f)
    return o.declared['readings'], o.declared['forks'], o.declared['gates']


def keyed(R):
    return {r['key']: r for r in R}


# p, a test and a direction come from a primary row only: a descriptive row with p 0.029 gives the effect alone
MODE['test'] = 'confounded'
R2, F2, G2 = run_with(equal_depth='none')
h = keyed(R2)['strength:held_out_median_depth']
assert h['value'] == '-0.125' and '0.029' not in h['basis'] and h['conclusion'] == '', h
assert keyed(R2)['count:main']['conclusion'] == ''
MODE['test'] = 'primary'

# the reference given the other way round: the measure's A is now the reference, no flip
R2, _, _ = run_with(reference=COND, condition=REF, tadcompare='none')
assert keyed(R2)['sharing:insulation']['value'].startswith(f'{COND} 80, {REF} 85; shared 62'), keyed(R2)['sharing:insulation']

# the count's direction only where the three cutoffs agree: treat has more at double the cutoff
BYCUT[COND] = (650, 450, 320)
R2, _, _ = run_with(tadcompare='none')
c = keyed(R2)['count:main']
assert c['conclusion'] == '' and 'differs between the three cutoffs' in c['basis'], c
BYCUT[COND] = (650, 450, 280)

# baseline: its maps join the tracks and the per-boundary split only
R2, _, _ = run_with(baseline=BASE, tadcompare='none')
assert kws['boundary_insulation_change']['baseline_condition'] == BASE
assert 'b1' in [s.name for s in kws['boundary_insulation_change']['samples']]
assert 'b1' in [s.name for s in kws['insulation_track']['samples']]
for step in ('boundary_consensus_retention', 'boundary_count_change', 'dihmm_domains', 'boundary_per_boundary_change'):
    assert 'b1' not in [s.name for s in kws[step]['samples']], step
for bad, why in (({'baseline': REF}, 'is the reference'), ({'baseline': BASE, 'samples': ['c1', 'c2', 't1', 't2']},
                                                            'has no map')):
    try:
        run_with(**bad, tadcompare='none')
    except MeasureError as exc:
        assert why in str(exc), exc
    else:
        raise AssertionError(bad)
assert keyed(run_with(tadcompare='none')[0]) and 'baseline_condition' not in kws['boundary_insulation_change']

# callers=insulation drops DI-HMM only: a row says what was not run; no caller fork
R2, F2, _ = run_with(callers='insulation')
assert 'dihmm_domains' not in called and 'tadcompare_boundary_classes' in called, called
assert any(r['value'] == 'not run' and 'DI-HMM' in r['label'] for r in R2)
assert not any(f['by'].endswith('by caller') for f in F2)
# tadcompare=none: no change classes are computed, a row says what they would answer
R2, F2, _ = run_with(callers='insulation', tadcompare='none')
assert 'tadcompare_boundary_classes' not in called
assert [r['value'] for r in R2 if r['section'].startswith('change_type')] == ['not run']

# pooled+units: the registered pairs across, one pair within each condition; pairs across as alike as pairs within
# fire the gate, and with every registered pair leaning to matrix 1 the side is said
R2, F2, G2 = run_with(tadcompare='pooled+units')
assert called.count('tadcompare_boundary_classes') == 5, called
pairs = bc._unit_pairs([Sample(*s) for s in SAMPLES if s[1] != BASE], REF, COND)
assert [(k, a.name, b.name) for k, a, b in pairs] == [('pair', 'c1', 't1'), ('pair', 'c2', 't2'), ('within', 'c1', 'c2'),
                                                       ('within', 't1', 't2')], pairs
assert len(G2) == 1 and G2[0]['measure'] == 'tadcompare_boundary_classes', G2
d = keyed(R2)['change:direction']
assert d['conclusion'] == f'stronger in {REF}' and 'up to 10 points from 50%' in d['basis'], d

# the window the page reports is the one the tracks were made at (their window_bp on the bin grid), not the asked one
f = root / 'q-window'
f.mkdir()
o = bc.run(hic, Dataset(), {**params, 'window': 480000, 'tadcompare': 'none'}, f)
assert o.declared['subject'].endswith('window 500000') and kws['insulation_track']['window'] == 480000, o.declared

# a design with no p for any boundary leaves n_q_at_or_below_alpha empty: the reading says none was tested
saved = dict(PB[0])
PB[0].update(n_with_p=0, n_q_at_or_below_alpha='', p_floor=1)
R2, _, _ = run_with(equal_depth='none', tadcompare='none')
assert [r for r in R2 if r['section'].startswith('lost_or_recovered')][-1]['value'] == 'none tested (0 with a p)'
PB[0].clear(); PB[0].update(saved)

# where the held-out positions come from is the depth step's count, not the number of reference units: one reference
# map, read at its own calls (self-selected), and two reference maps registered as one unit, each read at the other's
# calls (not self-selected); with no count from the depth step the page says it is not given
kept = list(SAMPLES)
SAMPLES[:] = [x for x in kept if x[0] != 'c2']
OWN.update(c1=80)
R2, F2, _ = run_with(tadcompare='none')
positions_said(R2, F2, True)
SAMPLES[:] = [('c2', REF, 'u1', '') if x[0] == 'c2' else x for x in kept]
OWN.clear()
R2, F2, _ = run_with(tadcompare='none')
positions_said(R2, F2, False)
SAMPLES[:] = kept
assert bc.read_at_own_calls([{'condition': REF, 'held_out_n_selected_on_read': ''}], REF) is None
print('ok')
