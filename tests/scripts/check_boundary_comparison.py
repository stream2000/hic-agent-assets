"""boundary_comparison binds its member measures without changing their numbers, and gives these records (the core
tests the page they make; no wording or layout here): one section per part (sharing, change_type, insulation_strength,
per_boundary_change, count); the consensus counts oriented reference -> condition (also when the measure wrote the pair
the other way round), at equal depth when its columns exist; each reading's conclusion (which condition has more
specific boundaries where the chromosome-block interval of the specific share leaves out one half; up or down where
compare's test sets the effect apart); the two readings of one thing (two callers, two depths, two boundary sets, the
dips or the whole track) declared as forks, which the page opens only where their conclusions differ; a reading of the
other sign says so in its basis. The steps run in an order that leaves a partial report before DI-HMM. The measures are
stubbed with fixed tables: they have their own checks and goldens."""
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
        self.depth_line = self.weights_line = ''          # as MeasureResult: the depth and weights facts of the call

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
             only_A_share=0.375, only_A_share_block_low=0.3, only_A_share_block_high=0.45, only_A_share_blocks=20,
             only_A_share_equal_depth=0.375, only_A_share_block_low_equal_depth=0.3,
             only_A_share_block_high_equal_depth=0.45, only_A_share_blocks_equal_depth=20),
        dict(caller='dihmm_domains', condition_a=COND, condition_b=REF, n_A=60, n_B=70, matched_A_in_B=20, share_A_in_B=0.33,
             share_B_in_A=0.29, only_A=35, only_B=45, n_A_equal_depth=55, n_B_equal_depth=60, matched_A_in_B_equal_depth=18,
             only_A_equal_depth=40, only_B_equal_depth=30, only_A_share_equal_depth=0.571,
             only_A_share_block_low_equal_depth=0.53, only_A_share_block_high_equal_depth=0.62,
             only_A_share_blocks_equal_depth=20)]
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
        rows = CONS if 'calls' in kw else [r for r in CONS if r['caller'] == 'insulation']   # DI-HMM rows need its calls
        return Result(name, rows, {'group': Job('group', {'by_radius': root / 'by_radius.tsv'})})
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


hic = SimpleNamespace(measure=measure, compare=compare, MeasureError=MeasureError, QueryResult=query_result)
params = {'reference': REF, 'condition': COND, 'others': 'all', 'samples': 'all', 'resolution': 'auto',
          'window': 500000, 'chroms': 'autosomes', 'callers': 'insulation+dihmm', 'tadcompare': 'pooled', 'split_at': '1/3,2/3',
          'equal_depth': 'auto', 'strata': 'auto'}
folder = root / 'q'
folder.mkdir()
out = bc.run(hic, Dataset(), params, folder)
R, F, G = out.declared['readings'], out.declared['forks'], out.declared['gates']
by_key = {r['key']: r for r in R}
said = {r['key']: r['conclusion'] for r in R if r['conclusion']}
fork_keys = [f['key'] for f in F]
opened = {f['key'] for f in F if hicpage.opens(f, by_key)}

# the layer: nearest 40 kb among 25/50/100 kb is 50 kb
assert '50 kb' in out.declared['subject'], out.declared['subject']
assert [s.split(' (')[0] for s in dict.fromkeys(r['section'] for r in R)] == [
    'sharing', 'change_type', 'insulation_strength', 'per_boundary_change', 'count'], [r['section'] for r in R]
assert G == [], G
# sharing: the insulation row at equal depth, oriented reference -> condition (the measure wrote condition first)
assert by_key['sharing:insulation']['value'] == (f'{REF} 85, {COND} 80; shared 60 (70.6% of {REF}, 77.5% of {COND}); '
                                                 f'{REF}-only 20, {COND}-only 12'), by_key['sharing:insulation']
assert by_key['sharing:insulation full']['value'].startswith(f'{REF} 100, {COND} 90; shared 70')
# the specific boundaries split by the other condition's dip, in the specific count's unit, each side oriented
lost = by_key['sharing:insulation lost']
assert lost['value'] == (f"of 20 {REF}-only, {COND}'s dip there under 1/3 of {REF}'s at 10, 1/3 to 2/3 at 6, at least "
                         f"2/3 at 3 (1 not readable); of 12 {COND}-only, {REF}'s dip there under 1/3 of {COND}'s at 3, "
                         f"1/3 to 2/3 at 4, at least 2/3 at 5"), lost
assert '76.9%' in lost['basis'] and f'{REF}: matched 8.0%' in lost['basis'] and '40.0%' in lost['basis'], lost
# conclusions: insulation ctrl-only more at both depths (the share flipped to the reference's), DI-HMM treat-only more;
# the strength and count comparisons (p 0.5) set no direction
assert said == {'sharing:insulation': f'{REF}-only more', 'sharing:insulation full': f'{REF}-only more',
                'sharing:dihmm_domains': f'{COND}-only more', 'sharing:insulation lost': f'{REF}-only more'}, said
assert '62.5%' in by_key['sharing:insulation']['basis'], by_key['sharing:insulation']
# the forks declared, and the one the page opens: the callers differ, the depths agree
BY_CALLER = 'fork:which condition has more specific boundaries, by caller'
assert fork_keys == ['fork:which condition has more specific boundaries, by depth', BY_CALLER,
                     'fork:which condition has more specific boundaries, by what counts as specific',
                     'fork:depth at fixed boundaries, by boundary set and depth', 'fork:insulation variance, by depth',
                     f'fork:insulation strength, by {bc.FLIP_CHOICE}', 'fork:boundary count, by depth'], fork_keys
assert opened == {BY_CALLER}, opened
assert all(f['status'] == 'open' and f['choose_by'] for f in F), F
assert by_key['sharing:dihmm_domains']['value'].endswith(f'{REF}-only 30, {COND}-only 40')
# insulation_strength: the held-out comparison as compare gave it; the full-depth pooled-set row (turned in the stub)
# says the other sign in its basis, the others do not
held = by_key['strength:held_out_median_depth_equal_depth']
assert (held['value'], held['basis']) == ('-0.125', 'p 0.5'), held
assert 'opposite sign' in by_key['strength:median_depth']['basis']
assert not any('opposite sign' in by_key[k]['basis'] for k in ('strength:held_out_median_depth',
                                                               'strength:median_depth_equal_depth'))
assert {'strength:variance', 'strength:variance full', 'count:main', 'count:full'} <= set(by_key)
per = {r['label']: r for r in R if r['section'].startswith('per_boundary_change')}
assert per['median effect over the 500 fixed boundaries']['value'] == '-0.05 at full depth', per
assert per['single boundaries at q <= 0.05']['value'] == '40 at full depth, 3 at equal depth', per
assert set(called) >= {'insulation_track', 'dihmm_domains', 'boundary_consensus_retention', 'reference_boundaries',
                       'boundary_insulation_change', 'boundary_per_boundary_change', 'insulation_variance',
                       'boundary_count_change', 'tadcompare_boundary_classes'}, called
values = list(csv.DictReader(open(folder / 'values.tsv'), delimiter='\t'))
assert {r['sample']: float(r['held_out_median_depth']) for r in values}['t1'] == 0.9 - 0.1

# order: TADCompare and the insulation readings before DI-HMM and the consensus; a partial REPORT is left before DI-HMM
# starts, with the strength readings and no sharing yet
order = [n for n in called if n in ('tadcompare_boundary_classes', 'boundary_insulation_change', 'dihmm_domains',
                                    'boundary_consensus_retention')]
assert order == ['tadcompare_boundary_classes', 'boundary_insulation_change', 'dihmm_domains',
                 'boundary_consensus_retention'], order
early = partial['report']
assert '-0.125' in early and '80 boundaries' in early and 'sharing (' not in early, early


def run_with(**changed):
    called.clear()
    partial.clear()
    f = root / ('q-' + '-'.join(f'{k}{v}' for k, v in changed.items()).replace('+', ''))
    f.mkdir()
    o = bc.run(hic, Dataset(), {**params, **changed}, f)
    return o.declared['readings'], o.declared['forks']


# callers=insulation drops DI-HMM only: TADCompare still runs; no caller reading, no caller fork
R, F = run_with(callers='insulation')
assert 'dihmm_domains' not in called and 'tadcompare_boundary_classes' in called, called
assert 'sharing:dihmm_domains' not in {r['key'] for r in R} and not any(f['by'].endswith('by caller') for f in F)
assert any(r['section'].startswith('change_type') for r in R)
# tadcompare=none: no change classes are computed, no change_type section
R, F = run_with(callers='insulation', tadcompare='none')
assert 'tadcompare_boundary_classes' not in called and not any(r['section'].startswith('change_type') for r in R)
assert any(r['section'].startswith('insulation_strength') for r in R) and any(r['section'].startswith('count') for r in R)

# a design with no p for any boundary leaves n_q_at_or_below_alpha empty: the reading says none was tested
saved = dict(PB[0])
PB[0].update(n_with_p=0, n_q_at_or_below_alpha='', n_q_at_or_below_alpha_equal_depth='', p_floor=1)
R, F = run_with(equal_depth='none')
assert next(r for r in R if r['label'] == 'single boundaries at q <= 0.05')['value'] == 'none tested (0 with a p)'
PB[0].clear(); PB[0].update(saved)
print('ok')
